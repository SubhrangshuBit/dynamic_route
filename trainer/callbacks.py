
import os
import resource
from omegaconf import OmegaConf
from transformers.trainer_callback import TrainerCallback
import torch
import torch.distributed as dist
import wandb
from accelerate import Accelerator
from accelerate.utils import gather_object
from itertools import chain
from collections import defaultdict
from utils.dist_utils import barrier_safe, is_main_process

class SimpleWandbCallback(TrainerCallback):
    def __init__(self, cfg: OmegaConf):
        self.use_wandb = cfg.logging.wandb.use_wandb
        self.cfg = cfg
        if self.use_wandb:
            import wandb
            self.wandb = wandb
        else:
            self.wandb = None

    def on_train_begin(self, args, state, control, **kwargs):
        if not self.use_wandb or not is_main_process():
            return
        if self.wandb.run is None:
            run_name = os.path.basename(args.output_dir.rstrip("/"))
            self.wandb.init(project=self.cfg.logging.wandb.project_name,
                    entity=self.cfg.logging.wandb.entity,
                    save_code=False,
                    name=self.cfg.logging.wandb.run_name,
                    settings=self.wandb.Settings(
                        start_method="thread",
                        x_disable_stats=True,
                        x_disable_meta=True,
                    ),
                )
        ic(self.wandb.config)
            
        ##### This was added in case the run was launched by a wandb sweep agent.
        ##### The purpose of the code below is to update our OmegaConf with the wandb sweep initialized hyperparameters.
        ##### TODO: figure out a way to update TrainingArguments with wandb sweep values.
        dotlist = []
        for param,val in self.wandb.config.items():
            ic(param,val)
            if "." in param:
                dotlist.append(f"{param}={val}")
            else:
                if os.path.exists(f"configs/{param}/{val}.yaml"):
                    override_cfg = OmegaConf.load(f"configs/{param}/{val}.yaml")
                    OmegaConf.update(self.cfg, param, override_cfg, force_add=True)
                else:
                    OmegaConf.update(self.cfg, param, val, force_add=True)
                
        self.cfg = OmegaConf.merge(self.cfg,OmegaConf.from_dotlist(dotlist))
        config = OmegaConf.to_container(
                self.cfg, resolve=True, throw_on_missing=True
            )
        self.wandb.config.update(config)
        ic(self.wandb.config)

        if not self.cfg.logging.wandb.sweep_id:
            self.wandb.run.name = self.cfg.logging.wandb.run_name
        else:
            self.cfg.train.logdir = os.path.join("checkpoints", wandb.run.name)
        # wandb.run.save()
        # if is_main_process():
        #     self.wandb.run.log_code(self.cfg.logging.wandb.log_code)
        print("[WandbCallback] wandb init done.")

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not self.use_wandb or logs is None:
            return
        if is_main_process():
            self.wandb.log(logs, step=state.global_step)


class MetaCollectCallback(TrainerCallback):
    def __init__(self):
        self.buffer = {"ids": [], "combo_key": [], "modalities": [], "uid": []}

    def on_prediction_step(self, args, state, control, **kwargs):
        # inputs contains our meta_* fields
        
        meta = kwargs.get("inputs", {})  # <— here
        ic(meta.keys())
        ids  = meta.get("meta_ids", [])
        ck   = meta.get("meta_combo_key", [])
        mods = meta.get("meta_modalities", [])
        uid  = meta.get("meta_uid", [])
        ic(ids, ck, mods, uid)
        self.buffer["ids"].extend(ids if isinstance(ids, list) else [ids])
        self.buffer["combo_key"].extend(ck if isinstance(ck, list) else [ck])
        self.buffer["modalities"].extend(mods if isinstance(mods, list) else [mods])
        self.buffer["uid"].extend(uid if isinstance(uid, list) else [uid])

class MetaCollectCallbackDDPSafe(TrainerCallback):
    """
    Collects per-sample:
      - modality bitmask (from inputs['modality_mask'])
      - dataset index (from inputs['sample_index'])
    Gathers across ranks to global order.
    Later, use indices to reconstruct ids/modalities/uids from the dataset.
    """
    def __init__(self, modalities_order, pad_val: int = -1, collect_qa: bool = True):
        super().__init__()
        self.modalities_order = list(modalities_order)
        self.pad_val = int(pad_val)
        self.collect_qa = bool(collect_qa)

        # local buffers: name -> list[tensor([B])]
        self._local = defaultdict(list)

        # global buffers: name -> tensor([N_total]) on CPU
        self._global = {}

    def reset(self):
        self._local = defaultdict(list)
        self._global = {}

    @staticmethod
    def _encode_bitmask(mask_bool_1d: torch.Tensor) -> torch.Tensor:
        m = mask_bool_1d.to(dtype=torch.int64)
        pow2 = (2 ** torch.arange(m.numel(), dtype=torch.int64, device=m.device))
        return (m * pow2).sum()  # scalar int64

    def _as_1d_int64(self, x, device=None) -> torch.Tensor:
        if x is None:
            return None
        if not torch.is_tensor(x):
            x = torch.as_tensor(x)
        x = x.view(-1).to(dtype=torch.int64)
        if device is not None:
            x = x.to(device)
        return x

    def _gather_1d_padded(self, t_local_1d: torch.Tensor) -> torch.Tensor:
        """
        Gather variable-length 1D tensors across ranks using padding + all_gather.
        Returns concatenated CPU tensor.
        """
        if not (dist.is_available() and dist.is_initialized()):
            return t_local_1d.detach().cpu()

        device = t_local_1d.device
        world = dist.get_world_size()

        length = torch.tensor([t_local_1d.numel()], device=device, dtype=torch.int64)
        lengths = [torch.zeros_like(length) for _ in range(world)]
        dist.all_gather(lengths, length)

        maxlen = int(max(l.item() for l in lengths))
        if t_local_1d.numel() < maxlen:
            pad = torch.full((maxlen - t_local_1d.numel(),), self.pad_val,
                             dtype=t_local_1d.dtype, device=device)
            t_pad = torch.cat([t_local_1d, pad], dim=0)
        else:
            t_pad = t_local_1d

        gathered = [torch.empty_like(t_pad) for _ in range(world)]
        dist.all_gather(gathered, t_pad)

        parts = []
        for g, l in zip(gathered, lengths):
            parts.append(g[:int(l.item())].detach().cpu())
        return torch.cat(parts, dim=0)
    

    def _gather_strlist_padded(self, xs):
        """
        Gather list[str|None] across ranks.
        Encoding strategy:
          - xs -> bytes per element (None -> b"")
          - gather lengths (int64)
          - pad bytes to global max length, gather uint8 matrix flattened, reshape, decode
        Returns: list[str|None] of length N_total (same order as tensor gathers)
        """
        if xs is None:
            xs = []
        xs = list(xs)

        # pick a device consistent with tensor collection; use GPU if available
        if torch.cuda.is_available():
            local_rank = int(os.getenv("LOCAL_RANK", "0"))
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")

        # encode
        b_list = []
        lengths = []
        for s in xs:
            if s is None:
                b = b""
            else:
                # force to str, robust to unexpected objects
                b = str(s).encode("utf-8", errors="replace")
            b_list.append(b)
            lengths.append(len(b))

        lens_local = torch.tensor(lengths, dtype=torch.int64, device=device)

        # If not distributed, just decode locally (preserve None for empty)
        if not (dist.is_available() and dist.is_initialized()):
            out = []
            for b in b_list:
                out.append(None if len(b) == 0 else b.decode("utf-8", errors="replace"))
            return out

        # gather lengths -> CPU
        lens_global = self._gather_1d_padded(lens_local)  # CPU int64
        maxlen = int(lens_global.max().item()) if lens_global.numel() > 0 else 0

        # pack bytes into [local_N, maxlen] uint8
        local_N = len(b_list)
        data = torch.zeros((local_N, maxlen), dtype=torch.uint8, device=device)
        for i, b in enumerate(b_list):
            if len(b) > 0:
                # write bytes into row
                data[i, :len(b)] = torch.tensor(list(b), dtype=torch.uint8, device=device)

        # flatten to 1D so we can reuse _gather_1d_padded (expects 1D)
        flat = data.reshape(-1).to(dtype=torch.int64)  # cast to int64 to be safe with pad_val
        flat_g = self._gather_1d_padded(flat)          # CPU int64, length = sum(local_N)*maxlen
        flat_g = flat_g.to(dtype=torch.uint8)

        global_N = int(lens_global.numel())
        data_g = flat_g.reshape(global_N, maxlen)  # CPU uint8

        # decode
        out = []
        for i in range(global_N):
            L = int(lens_global[i].item())
            if L <= 0:
                out.append(None)
            else:
                out.append(bytes(data_g[i, :L].tolist()).decode("utf-8", errors="replace"))
        return out


    def on_prediction_step(self, args, state, control, **kwargs):
        inputs = kwargs.get("inputs", {})
        if inputs is None:
            return

        mm = inputs.get("modality_mask", None)
        idx = inputs.get("sample_index", None)
        if mm is None or idx is None:
            return
        
        ic(inputs.keys(), self.collect_qa)

        if not torch.is_tensor(mm):
            mm = torch.as_tensor(mm)
        if not torch.is_tensor(idx):
            idx = torch.as_tensor(idx)

        # move to local GPU if needed (keeps operations fast)
        device = mm.device
        if device.type == "cpu" and torch.cuda.is_available():
            local_rank = int(os.getenv("LOCAL_RANK", "0"))
            device = torch.device(f"cuda:{local_rank}")
            mm = mm.to(device)
            idx = idx.to(device)

        # encode bitmask: [B, M] -> [B]
        bsz = mm.shape[0]
        t_masks = torch.stack([self._encode_bitmask(mm[b]) for b in range(bsz)], dim=0).to(torch.int64)
        t_idx = idx.view(-1).to(torch.int64)

        self._local["bitmask"].append(t_masks)
        self._local["index"].append(t_idx)

        if self.collect_qa:
            qa_idx = self._as_1d_int64(inputs.get("qa_idx", None), device=device)
            qa_type_id = self._as_1d_int64(inputs.get("qa_type_id", None), device=device)

            # IMPORTANT: if you want these always present, enforce in collator
            if qa_idx is not None:
                self._local["qa_idx"].append(qa_idx)
            if qa_type_id is not None:
                self._local["qa_type_id"].append(qa_type_id)

            for str_key in ("qa_question", "qa_type"):
                val = inputs.get(str_key, None)
                if val is None:
                    val = [None] * bsz
                elif isinstance(val, (str, bytes)):
                    val = [val] * bsz
                elif not isinstance(val, (list, tuple)):
                    val = [str(val)] * bsz
                self._local[str_key].append(list(val))

    def _finalize(self):
        if self._global:
            return

        # concatenate locals -> [N_local]
        def cat_or_empty(name):
            if self._local[name]:
                return torch.cat(self._local[name], dim=0)
            return torch.empty(0, dtype=torch.int64)
        
        def flatten_preserve_none(name):
            xs = self._local.get(name, [])
            out = []
            for x in xs:
                # each x is expected list[str|None] aligned with microbatch
                if isinstance(x, (list, tuple)):
                    out.extend(list(x))
                else:
                    out.append(x)  # could be None
            return out

        local_bitmask = cat_or_empty("bitmask")
        local_index   = cat_or_empty("index")

        # gather (tensor-only)
        self._global["bitmask"] = self._gather_1d_padded(local_bitmask)
        self._global["index"]   = self._gather_1d_padded(local_index)

        if self.collect_qa:
            local_qa_idx  = cat_or_empty("qa_idx")
            local_qa_tid  = cat_or_empty("qa_type_id")
            local_qa_question = flatten_preserve_none("qa_question")

            self._global["qa_idx"]     = self._gather_1d_padded(local_qa_idx)
            self._global["qa_type_id"] = self._gather_1d_padded(local_qa_tid)
            self._global["qa_question"] = self._gather_strlist_padded(local_qa_question)
            self._global["qa_type"]     = self._gather_strlist_padded(
                flatten_preserve_none("qa_type")
            )

        # clear locals (like you asked earlier)
        self._local.clear()

        # sanity checks (optional but HIGHLY recommended while debugging)
        n = len(self._global["index"])
        assert len(self._global["bitmask"]) == n
        if self.collect_qa:
            # these might be empty if you didn't pass them; enforce presence if desired
            if len(self._global["qa_idx"]) not in (0, n):
                raise RuntimeError(f"qa_idx length mismatch: {len(self._global['qa_idx'])} vs {n}")
            if len(self._global["qa_type_id"]) not in (0, n):
                raise RuntimeError(f"qa_type_id length mismatch: {len(self._global['qa_type_id'])} vs {n}")
            if len(self._global["qa_question"]) not in (0, n):
                raise RuntimeError(f"qa_question length mismatch: {len(self._global['qa_question'])} vs {n}")
            if len(self._global["qa_type"]) not in (0, n):
                raise RuntimeError(f"qa_type length mismatch: {len(self._global['qa_type'])} vs {n}")

    def on_predict(self, args, state, control, **kwargs):
        barrier_safe()
        self._finalize()
        barrier_safe()
    
    def on_predict_end(self, args, state, control, **kwargs):
        self._finalize()

    def on_evaluate(self, args, state, control, **kwargs):
        self._finalize()

    # ---- Public API ----
    def get_global_indices(self):
        return self._global.get("index", torch.empty(0, dtype=torch.int64)).tolist()

    def get_global_bitmasks(self):
        return self._global.get("bitmask", torch.empty(0, dtype=torch.int64)).tolist()

    def get_global_qa_idx(self):
        return self._global.get("qa_idx", torch.empty(0, dtype=torch.int64)).tolist()

    def get_global_qa_type_id(self):
        return self._global.get("qa_type_id", torch.empty(0, dtype=torch.int64)).tolist()

    def get_global_qa_questions(self):
        return list(self._global.get("qa_question", []))

    def get_global_qa_type(self):
        return list(self._global.get("qa_type", []))

    def decode_bitmasks(self, bitmasks=None, sep="+"):
        if bitmasks is None:
            bitmasks = self.get_global_bitmasks()
        combos, M = [], len(self.modalities_order)
        for bm in bitmasks:
            if bm is None or bm < 0:
                combos.append("none")
                continue
            mods = [self.modalities_order[i] for i in range(M) if ((bm >> i) & 1) == 1]
            combos.append(sep.join(mods) if mods else "none")
        return combos


class MemoryUsageCallback(TrainerCallback):
    """
    Prints CPU RSS (resident memory) every `every_n_steps`.
    Optionally prints CUDA allocated/reserved memory too.
    """
    def __init__(self, every_n_steps: int = 50, print_cuda: bool = True):
        self.every_n_steps = every_n_steps
        self.print_cuda = print_cuda

    @staticmethod
    def rss_gb() -> float:
        # On Linux, ru_maxrss is in KB.
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024

    @staticmethod
    def cuda_mem_gb():
        try:
            if torch.cuda.is_available():
                alloc = torch.cuda.memory_allocated() / 1e9
                resv  = torch.cuda.memory_reserved() / 1e9
                return alloc, resv
        except Exception:
            pass
        return None

    def on_step_end(self, args, state, control, **kwargs):
        # Use global_step (optimizer steps), not micro-steps
        if state.global_step and (state.global_step % self.every_n_steps == 0):
            msg = f"[RAM] step={state.global_step} rss~{self.rss_gb():.2f} GB"
            if self.print_cuda:
                cm = self.cuda_mem_gb()
                if cm is not None:
                    msg += f" | [CUDA] alloc={cm[0]:.2f} GB reserved={cm[1]:.2f} GB"
            print(msg)


def reset_callback(cb):
    # implement whichever your callback supports
    if hasattr(cb, "reset"):
        cb.reset()
    elif hasattr(cb, "buffer"):
        cb.buffer.clear()
    if hasattr(cb, "meta_buffer"):
        cb.meta_buffer.clear()