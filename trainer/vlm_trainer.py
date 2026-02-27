import json
import os, copy, gc
from collections import defaultdict, Counter
from pathlib import Path
from typing import Optional
import pandas as pd
from models.modeling_cls import VLMForCausalLM
import torch
from transformers import Trainer, TrainerState
from transformers.trainer_callback import TrainerControl
from transformers import StoppingCriteriaList
from utils.dist_utils import is_main_process
from utils.stopping import StopOnTokenSequenceAll
from utils.eval_utils import _pad_to_2d_long, _merge_weighted_means, _merge_qa_group_means
from eval.compute_metrics import build_results_dataframe_from_pred

NEW_COL_DEFAULTS = {
    "null_generation": False,
    "null_reason": "",
    "hallucination_applicable": True,  # placeholder
}

def _ensure_csv_schema(save_path: str, df: pd.DataFrame, defaults: dict) -> pd.DataFrame:
    """
    Ensures:
      - df has all columns present in existing CSV header
      - existing CSV has all columns in df (upgrade once if missing)
      - consistent column order
    """
    if not os.path.exists(save_path):
        # brand new file: just add missing defaults to df
        for c, v in defaults.items():
            if c not in df.columns:
                df[c] = v
        return df

    # read only header (cheap)
    existing_cols = list(pd.read_csv(save_path, nrows=0).columns)

    # 1) Add any new cols to df (so appending won’t drop them)
    for c, v in defaults.items():
        if c not in df.columns:
            df[c] = v

    # 2) If existing file is missing any of df's columns, upgrade the CSV ONCE
    missing_in_existing = [c for c in df.columns if c not in existing_cols]
    if missing_in_existing:
        old = pd.read_csv(save_path)
        for c in missing_in_existing:
            old[c] = defaults.get(c, "")
        # reorder: keep old order + append new cols
        new_cols = existing_cols + [c for c in missing_in_existing if c not in existing_cols]
        old = old[new_cols]
        tmp = save_path + ".tmp"
        old.to_csv(tmp, index=False)
        os.replace(tmp, save_path)
        existing_cols = new_cols  # update

    # 3) Now ensure df has all existing cols too (fill blanks)
    for c in existing_cols:
        if c not in df.columns:
            df[c] = defaults.get(c, "")

    # 4) Match column order exactly to existing file
    df = df[existing_cols]
    return df


class VLMTrainer(Trainer):
    def __init__(self, *args, skip_model_load_on_resume=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.skip_model_load_on_resume = skip_model_load_on_resume

    def save_model(self, output_dir: Optional[str] = None, _internal_call: bool = False):
        output_dir = output_dir or self.args.output_dir
        model = self.model
        if hasattr(model, "module"):  # DDP
            model = model.module
        
        strategy = "adapters" if self.model.pipeline.cfg.llm.use_lora else "merged"
        model.save_pretrained_clean(
            output_dir,
            strategy=strategy,
            base_model_id=getattr(self.model.pipeline.cfg.llm, "name", None)
        )

        # Keep Trainer bookkeeping (optional but useful)
        if self.state is not None:
            self.state.save_to_json(os.path.join(output_dir, "trainer_state.json"))

    def _check_can_train(self):
        ic('here')
        if self.args.do_train:
            return super()._check_can_train()
        return

    def _validate_training_setup(self):
        # Only run the heavy/guarded checks if we are actually training
        ic('here', self.args.do_train)
        if self.args.do_train:
            return super()._validate_training_setup()
    
    def _get_pipeline(self):
        m = self.model
        pipe = getattr(m, "pipeline", None)
        if pipe is None and hasattr(m, "module"): #ddp/dataparallel
            pipe = getattr(m.module, "pipeline", None)
        return pipe

    def _set_pipeline_mode(self, mode: str):
        pipe = self._get_pipeline()
        if pipe is None:
            return
        if mode == "train" and hasattr(pipe, "set_train_mode"):
            pipe.set_train_mode()
        elif mode == "eval" and hasattr(pipe, "set_eval_mode"):
            pipe.set_eval_mode()

    def _ensure_model_files_at_root(self, ckpt_dir: Path):
        base = ckpt_dir / "base"
        if not base.exists():
            return

        # If root already has config+weights, nothing to do
        root_has_config = (ckpt_dir / "config.json").exists()
        root_has_weights = any((ckpt_dir / f).exists() for f in [
            "model.safetensors",
            "model.safetensors.index.json",
            "pytorch_model.bin",
            "pytorch_model.bin.index.json",
        ])
        if root_has_config and root_has_weights:
            return

        # If base has them, surface via symlinks
        if (base / "config.json").exists():
            for f in base.iterdir():
                dst = ckpt_dir / f.name
                if dst.exists():
                    continue
                # symlink relative so it works if path is moved
                os.symlink(f"base/{f.name}", str(dst))

    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        ckpt_dir = resume_from_checkpoint
        if ckpt_dir is None:
            return
        if not os.path.isdir(ckpt_dir):
            raise ValueError(f"Checkpoint path not found: {ckpt_dir}")

        # 1) Optionally skip model weights load
        if not self.skip_model_load_on_resume:
            model = model if model is not None else self.model
            model_to_load = model.module if hasattr(model, "module") else model

            tmp = VLMForCausalLM.load_pretrained_clean(
                ckpt_dir,
                pipeline=model_to_load.pipeline,
                enforce_vocab_match=False,
            )
            model_to_load.load_state_dict(tmp.state_dict(), strict=False)
            del tmp
            torch.cuda.empty_cache()

        # 2) Load trainer state
        state_path = os.path.join(ckpt_dir, "trainer_state.json")
        if os.path.exists(state_path):
            self.state = TrainerState.load_from_json(state_path)

        # 3) Create optimizer/scheduler then load their state
        num_training_steps = (
            self.state.max_steps if getattr(self.state, "max_steps", 0) else self.args.max_steps
        )
        self.create_optimizer_and_scheduler(num_training_steps=num_training_steps)
        super()._load_optimizer_and_scheduler(ckpt_dir)

        # 4) RNG
        self._load_rng_state(ckpt_dir)

    def train(self, *args, **kwargs):
        # ensure training prompt behavior before the training loop starts
        resume = kwargs.get("resume_from_checkpoint", None)
        print(f"[VLMTrainer.train] resume_from_checkpoint={resume}")
        # self._ensure_model_files_at_root(Path(resume))
        return super().train(*args, **kwargs)

    def evaluate(self, *args, **kwargs):
        # evaluation (called either standalone or from within train())
        print(f"[EVAL] starting at global_step={self.state.global_step} epoch={self.state.epoch} "
          f"eval_strategy={getattr(self.args,'eval_strategy',None)} eval_steps={getattr(self.args,'eval_steps',None)}")
        self._set_pipeline_mode("eval")
        try:
            return super().evaluate(*args, **kwargs)
        finally:
            # if training continues after this evaluate, restore training prompt behavior
            self._set_pipeline_mode("train")

    def predict(self, *args, **kwargs):
        self.control = TrainerControl()
        return super().predict(*args, **kwargs)
    
    def _get_gen_kwargs(self):
        gen_kwargs = {}

        # 1) generation_config overrides
        if getattr(self.args, "generation_config", None) is not None:
            gen_kwargs.update(self.args.generation_config.to_dict())
        else:
            # If you used HF TrainingArguments fields:
            # - generation_max_length is ambiguous; interpret it as max_new_tokens
            if getattr(self.args, "generation_max_length", None) is not None:
                gen_kwargs["max_new_tokens"] = int(self.args.generation_max_length)

            if getattr(self.args, "generation_num_beams", None) is not None:
                gen_kwargs["num_beams"] = int(self.args.generation_num_beams)

        # 2) model.generation_config fallback
        if getattr(self.model, "generation_config", None) is not None:
            gen_kwargs = {**self.model.generation_config.to_dict(), **gen_kwargs}

        # 3) hard defaults (generate-only)
        tok = getattr(self, "processing_class", None) or getattr(self.model.pipeline, "tokenizer", None)
        if tok is not None:
            gen_kwargs.setdefault("eos_token_id", tok.eos_token_id)
            gen_kwargs.setdefault("pad_token_id", tok.pad_token_id or tok.eos_token_id)

        gen_kwargs.pop("max_length", None)  # IMPORTANT: avoid total-length cap surprises
        gen_kwargs.setdefault("max_new_tokens", 128)
        gen_kwargs.setdefault("do_sample", False)
        gen_kwargs.setdefault("num_beams", 1)

        bad_phrases = ["!!!!!!", "!!!!!", "!!!!", "???", "....", "!!!"]
        bad_words_ids = [tok.encode(p, add_special_tokens=False) for p in bad_phrases]
        gen_kwargs["bad_words_ids"] = bad_words_ids

        stop_ids = tok.encode("</REPORT>", add_special_tokens=False)
        stopping = StoppingCriteriaList([StopOnTokenSequenceAll(stop_ids=stop_ids)])
        gen_kwargs["stopping_criteria"] = stopping

        return gen_kwargs
    
    def _get_processor_kwargs(self):
        
        return {
            "padding": True,
            "truncation": True if self.args.do_train else False,
            # pick ONE place to define this:
            "max_length": int(self.model.pipeline.tokenizer.model_max_length),
            "do_resize": False,
        }

    
    def prediction_step(
        self, model, inputs, prediction_loss_only=False, ignore_keys=None,
    ):
        """
        Override the prediction step to handle the VLM model's specific requirements.
        """
        # Unwrap DataParallel / DistributedDataParallel
        model = model.module if hasattr(model, "module") else model

        gen_kwargs = self._get_gen_kwargs()
        processor_kwargs = self._get_processor_kwargs()
        device = getattr(self, "accelerator", None)
        device = device.device if device is not None else next(model.parameters()).device

        # meta_keys = ("meta_ids", "meta_combo_key", "meta_modalities", "meta_modalities", "meta_uid")
        meta_keys = ("sample_index", "ids", "modality_mask", "qa_type_id", "qa_type", "qa_idx", "qa_question")
        meta_inputs = {k: inputs[k] for k in meta_keys if k in inputs}
        for k,v in meta_inputs.items():
            if isinstance(v, torch.Tensor):
                meta_inputs[k] = v.detach().cpu().tolist()

        # Fire callback here with callback handler
        
        for cb in self.callback_handler.callbacks:
            if hasattr(cb, "on_prediction_step"):
                try:
                    cb.on_prediction_step(self.args, self.state, self.control, inputs=meta_inputs)
                except TypeError:
                    # older signature without kwargs
                    cb.on_prediction_step(self.args, self.state, self.control)

        # do not pass meta_* keys to model forward
        # for k in meta_keys:
            # inputs.pop(k, None)

        for k, v in list(inputs.items()):
            if isinstance(v, torch.Tensor):
                inputs[k] = v.to(device)

        # Separate labels (if any) before generation
        labels = inputs.pop("labels", None)
        ic(type(inputs["pixel_values"]))

        def _batch_debug_info():
            ids = meta_inputs.get("ids", "?")
            mods = meta_inputs.get("modality_mask")
            return f"ids={ids} modalities={mods}"

        # Optional loss (useful for eval(); predict() typically ignores it)
        loss = None
        if prediction_loss_only:
            print("[EVAL] computing loss only...")
            if labels is None:
                print("[EVAL] labels missing!")
                return None, None, None
            
            try:
                with torch.no_grad():
                    outputs = model(**{**inputs, "labels": labels})
                    ic(torch.isfinite(outputs.logits).all())
                    loss = outputs.loss.detach()
            except torch.cuda.OutOfMemoryError:
                print(f"[OOM in loss-only step] {_batch_debug_info()}")
                raise
            return loss, None, None

        # ---- GENERATION ----
        tok = getattr(self, "processing_class", None) or getattr(self, "tokenizer", None)
        # pad_id = tok.eos_token_id
        
        pad_id = model.pipeline.tokenizer.pad_token_id or model.pipeline.tokenizer.eos_token_id
        try:
            with torch.no_grad():
                ic(processor_kwargs, gen_kwargs)
                gen_out, prompt_width = model.generate_from_batch(inputs, processor_kwargs=processor_kwargs, **gen_kwargs)
                ic(type(gen_out))
                ic(len(gen_out), gen_out[0].shape)
        except torch.cuda.OutOfMemoryError:
            print(f"[OOM in generation step] {_batch_debug_info()}")
            raise

        with torch.no_grad():
            trimmed = gen_out[:, prompt_width:] if prompt_width is not None else gen_out

            trimmed = _pad_to_2d_long(trimmed, pad_id)

            if not isinstance(trimmed, torch.Tensor):
                trimmed = torch.as_tensor(trimmed)

            trimmed = trimmed.to(device).contiguous()

        # Return loss (float), predictions (LongTensor [B, T]), labels (as-is)
        ic(trimmed.size())
        if labels is not None and isinstance(labels, torch.Tensor):
            ic(labels.size())
            labels = labels.to(device).contiguous()
        return loss, trimmed, labels

    def predict_in_chunks(
        self,
        dataset,
        gen_cfg,
        *,
        meta_callback_fn,    # (MetaCollectCallback) -> None
        chunk_size: int = 1000,
        save_path: str,
        reset_fn=None,           # () -> None  (e.g., reset your MetaCollectCallback)
        resume: bool = True,
    ):
        ID2TYPE = {
            1: "Factual QA",
            2: "Yes/No QA",
            3: "Multiple Choice QA",
            4: "Classification",
            5: "True/False",
            6: "Extraction",
            7: "Opposite Statement (Contradiction)",
            8: "Fill-in-the-Blank",
            9: "Cloze (Masked Word)",
            10: "Sentence Completion",
            11: "Minimal Pair Discrimination",
            12: "Choice Verification",
        }
        N = len(dataset)
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        summary_path = save_path.replace(".csv", "_summary.json")
        metrics_path = save_path.replace(".csv", "_metrics.log")

        ic(save_path, os.path.exists(save_path))
        start = 0
        if resume and is_main_process() and os.path.exists(save_path):
            try:
                empty_df = pd.DataFrame(columns=[])
                empty_df = _ensure_csv_schema(save_path, empty_df, NEW_COL_DEFAULTS)
                start = len(pd.read_csv(save_path))
                ic(empty_df.columns)
                print(f"[resume] Found {start} rows in {save_path}. Resuming.")
            except Exception:
                start = 0

        if start >= N:
            if is_main_process():
                print(f"[skip] All {N} rows already present in {save_path}.")
            return save_path
        
        # chunk loop
        for chunk_start in range(start, N, chunk_size):
            chunk_end = min(chunk_start + chunk_size, N)
            idxs = list(range(chunk_start, chunk_end))
            subset = copy.copy(dataset)
            subset.data = dataset.data[chunk_start:chunk_end]

            # IMPORTANT: reset meta callback state so it aligns with this subset only
            if reset_fn is not None:
                reset_fn(meta_callback_fn)

            # predict on this chunk
            pred = self.predict(subset)


            # ---- attach your meta fields (id/combo/modalities/uid) ----
            # callback returns dataset indices, but for Subset these will be 0..len(subset)-1
            # so map them back to global indices using idxs[]
            local_idxs = meta_callback_fn.get_global_indices()
            bitm = meta_callback_fn.get_global_bitmasks()
            combos = meta_callback_fn.decode_bitmasks(bitm, sep="+")
            qa_type_ids = meta_callback_fn.get_global_qa_type_id()
            qa_types = meta_callback_fn.get_global_qa_type()
            qa_idx = meta_callback_fn.get_global_qa_idx()
            qa_questions = meta_callback_fn.get_global_qa_questions()
            ic(local_idxs, combos, qa_type_ids, qa_types, qa_idx, qa_questions)
            # Build per-row fields aligned to subset length
            M = len(subset)
            ids_f  = [None] * M
            cks_f  = [None] * M
            mods_f = [None] * M
            uids_f = [None] * M
            qa_type_id_f = [None] * M
            qa_idx_f = [None] * M
            qtypes_f = [None] * M
            qa_questions_f = [None] * M
            seen   = set()

            has_qa = (
                len(qa_type_ids) == len(local_idxs) and 
                len(qa_types) == len(local_idxs) and
                len(qa_idx) == len(local_idxs) and
                len(qa_questions) == len(local_idxs)
            )

            for k, (local_i, combo) in enumerate(zip(local_idxs, combos)):
                ic(local_i, combo)
                if local_i is None or local_i >= M or local_i in seen:
                    continue

                global_i = idxs[local_i]  # map subset index -> original dataset index
                item = dataset.data[global_i]  # use original dataset storage
                
                pid  = item.get("ID") or item.get("id")
                ic(global_i, pid)
                if "visit" in item:
                    mods_list = sorted(list(item["visit"].keys()))
                else:
                    mods_list = sorted(list(item["modality_map"].keys())) if "modality_map" in item else []

                uid  = f"{pid}::{'+'.join(mods_list) if mods_list else 'none'}"
                ic(uid)

                ids_f[local_i]  = pid
                cks_f[local_i]  = combo
                mods_f[local_i] = mods_list
                uids_f[local_i] = uid
                
                if has_qa:
                    qid = qa_type_ids[k]
                    qix = qa_idx[k]
                    qques = qa_questions[k]
                    qtype = qa_types[k]

                    qa_type_id_f[local_i] = int(qid) if qid is not None else None
                    qa_idx_f[local_i] = int(qix) if qix is not None else None
                    qtypes_f[local_i] = qtype or (ID2TYPE.get(int(qid), "UNKNOWN") if qid is not None else "UNKNOWN")
                    qa_questions_f[local_i] = qques

                seen.add(local_i)
            
            # bad = 0
            # for local_i, global_i in enumerate(idxs):
            #     i = qa_idx_f[local_i]
            #     qas = dataset.data[global_i].get("QAs", [])
            #     if i is None:
            #         continue
            #     if not (0 <= int(i) < len(qas)):
            #         bad += 1
            #         if bad < 10:
            #             print(f"[BAD qa_idx] global_i={global_i} local_i={local_i} qa_idx={i} len(QAs)={len(qas)} id={dataset.data[global_i].get('ID')}")
            # print("bad qa_idx count:", bad)

            # build df for this chunk
            df, summary = build_results_dataframe_from_pred(
                pred, self.model.pipeline.tokenizer, gen_cfg, dataset=subset, qtypes=qtypes_f, qidx=qa_idx_f, questions=qa_questions_f
            )
            ic(ids_f, cks_f, mods_f, uids_f)
            df["id"]         = ids_f
            df["combo_key"]  = cks_f
            df["modalities"] = mods_f
            df["uid"]        = uids_f

            # add global index for traceability
            df["global_index"] = idxs
            df["orig_json_index"] = [dataset.data[idxs[li]].get("_orig_json_idx", idxs[li]) for li in range(M)]
            if meta_callback_fn.collect_qa:
                df["qa_type_id"] = qa_type_id_f
                df["qa_idx"]     = qa_idx_f
                # df["qa_type"] = [ID2TYPE.get(int(x), "UNKNOWN") for x in qa_type_id_f]
                df["qa_type"] = qtypes_f

            ic(df)
            
            # ---- incremental write ----
            if is_main_process():
                df = _ensure_csv_schema(save_path, df, NEW_COL_DEFAULTS)
                write_header = not os.path.exists(save_path) or (chunk_start == 0 and start == 0)
                df.to_csv(save_path, mode="a", header=write_header, index=False)
                print(f"[saved] rows {chunk_start}:{chunk_end} -> {save_path}")

                # Save per-chunk metrics/logs
                
                with open(metrics_path, "a") as f:
                    f.write(f"chunk {chunk_start}:{chunk_end} metrics: {pred.metrics}\n")

                # Save aggregated means over chunks so far
                
                if os.path.exists(summary_path):
                    with open(summary_path, "r") as f:
                        run_summary = json.load(f)
                else:
                    run_summary = {
                    "total_rows": 0,
                    "chunks": [],
                    "corpus_metrics_weighted": {},
                    "qa_qtype_means_weighted": {},
                    "qa_family_means_weighted": {},
                    "qtype_counts_total": {},
                    "family_counts_total": {},
                }
                # TODO: update code to merge each of qtype and family means instead of qa_group_means
                chunk_n = int(summary.get("n_samples", len(df))) if isinstance(summary, dict) else len(df)
                prev_n = int(run_summary.get("total_rows", 0))

                cur_corpus = {}
                if isinstance(summary, dict):
                    cur_corpus = summary.get("corpus_metrics", {}) or {}

                # Merge flat corpus metrics (excluding qa_group_means) using your existing function
                cur_corpus_flat = {k: v for k, v in cur_corpus.items() if not k.startswith("qa_")}
                run_summary["corpus_metrics_weighted"] = _merge_weighted_means(
                    run_summary.get("corpus_metrics_weighted", {}),
                    prev_n,
                    cur_corpus_flat,
                    chunk_n,
                )

                # Weighted merge qa_group_means by qtype counts for this chunk
                cur_qtm = cur_corpus.get("qa_qtype_means", {}) or {}
                cur_qfm = cur_corpus.get("qa_family_means", {}) or {}

                # compute chunk qtype counts (weights)
                # NOTE: qtypes_f includes "UNKNOWN" if missing; you can drop UNKNOWN if you want
                chunk_qtype_counts = cur_corpus.get("qa_qtype_counts", {}) or {}
                chunk_qfam_counts = cur_corpus.get("qa_family_counts", {}) or {}

                run_qtm = run_summary.get("qa_qtype_means_weighted", {}) or {}
                run_qfm = run_summary.get("qa_family_means_weighted", {}) or {}
                qt_counts = run_summary.get("qtype_counts_total", {}) or {}
                qfam_counts = run_summary.get("family_counts_total", {}) or {}

                if cur_qtm and chunk_qtype_counts:
                    run_qtm, qt_counts = _merge_qa_group_means(
                        run_qtm, qt_counts, cur_qtm, chunk_qtype_counts
                    )

                    run_summary["qa_qtype_means_weighted"] = run_qtm
                    run_summary["qtype_counts_total"] = qt_counts

                if cur_qfm and chunk_qfam_counts:
                    run_qfm, qfam_counts = _merge_qa_group_means(
                        run_qfm, qfam_counts, cur_qfm, chunk_qfam_counts
                    )

                    run_summary["qa_qtype_means_weighted"] = run_qtm
                    run_summary["qtype_counts_total"] = qt_counts
                    run_summary["qa_family_means_weighted"] = run_qfm
                    run_summary["family_counts_total"] = qfam_counts

                # Update chunk bookkeeping + totals
                run_summary["chunks"].append({
                    "chunk_start": int(chunk_start),
                    "chunk_end": int(chunk_end),
                    "n_rows": int(chunk_n),
                    "qtype_counts": dict(chunk_qtype_counts),
                })
                run_summary["total_rows"] = prev_n + chunk_n

                with open(summary_path, "w") as f:
                    json.dump(run_summary, f, indent=2)

                print(f"[saved] summary updated -> {summary_path}")

            # Aggressive cleanup between chunks to avoid CUDA fragmentation/OOM in long runs
            del pred, df, summary, subset
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if is_main_process():
            print(f"Done. Final predictions at: {save_path}")

        return save_path

