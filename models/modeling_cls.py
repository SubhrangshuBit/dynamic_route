import os, json, re
from pathlib import Path
from typing import Optional, List, Dict, Any
import torch
import random
import torch.nn as nn
from torch.nn.utils import rnn as rnn_utils
from hydra.utils import instantiate
from transformers import AutoTokenizer, PretrainedConfig, PreTrainedModel, GenerationConfig
from transformers.modeling_outputs import CausalLMOutputWithCrossAttentions
import os, json
from transformers import (
    PreTrainedModel, AutoProcessor, AutoTokenizer, PretrainedConfig
)
from models.checkpoint_io import (
    save_checkpoint_adapters, save_checkpoint_merged, load_checkpoint_into_pipeline,
    load_hf_trainer_checkpoint_into_pipeline, _load_raw_state_dict
)
from models.llm_factory import is_moe_qwen3
from utils.dist_utils import is_main_process


def _collapse_vision_tokens(text: str) -> str:
    """Replace long runs of repeated vision-pad tokens with a compact summary."""
    def _collapse(match):
        tok = match.group(1)
        count = len(match.group(0)) // len(match.group(1))
        return f"[{tok} x{count}]"
    text = re.sub(r"(<\|image_pad\|>){2,}", _collapse, text)
    text = re.sub(r"(<\|video_pad\|>){2,}", _collapse, text)
    text = re.sub(r"(<\|placeholder\d*\|>){2,}", _collapse, text)
    return text


def _pretty_print_model_io(tokenizer, *, input_ids=None, output_ids=None,
                           labels=None, tag="MODEL I/O"):
    if not is_main_process():
        return

    sep = "=" * 88
    B = 0
    if input_ids is not None and input_ids.numel():
        B = input_ids.shape[0]
    elif output_ids is not None and output_ids.numel():
        B = output_ids.shape[0]

    for i in range(B):
        # Decode input prompt
        if input_ids is not None and input_ids.numel():
            prompt_text = tokenizer.decode(input_ids[i], skip_special_tokens=False)
            prompt_text = _collapse_vision_tokens(prompt_text)
        else:
            prompt_text = "(prompt not available)"

        # Decode generated response (strip trailing padding)
        response_text = None
        if output_ids is not None and output_ids.numel():
            response_ids = output_ids[i]
            pad_id = tokenizer.pad_token_id
            if pad_id is not None:
                mask = response_ids != pad_id
                if mask.any():
                    last_real = mask.nonzero(as_tuple=True)[0][-1].item()
                    response_ids = response_ids[: last_real + 1]
            response_text = tokenizer.decode(response_ids, skip_special_tokens=False)

        # Decode labels
        labels_text = None
        if labels is not None:
            m = (labels[i] != -100)
            labels_text = tokenizer.decode(labels[i][m][:200].tolist(), skip_special_tokens=False)

        n_input = input_ids[i].numel() if input_ids is not None and input_ids.numel() else 0
        n_output = len(response_ids) if response_text is not None else 0

        print(f"\n{sep}")
        print(f"  [{tag}] SAMPLE {i}  |  input tokens: {n_input}  |  output tokens: {n_output}")
        print(sep)
        print(f"  INPUT PROMPT [{n_input} tokens]:")
        print(sep)
        for line in prompt_text.splitlines():
            print(f"  {line}")
        if response_text is not None:
            print(sep)
            print(f"  MODEL RESPONSE [{n_output} tokens]:")
            print(sep)
            for line in response_text.splitlines():
                print(f"  {line}")
        if labels_text is not None:
            print(sep)
            print(f"  LABELS [{m.sum()}/{labels[i].numel()} supervised]:")
            print(sep)
            for line in labels_text.splitlines():
                print(f"  {line}")
        print(f"{sep}\n")

def _verify_weights(model: PreTrainedModel, ckpt_dir: str,
                    strict_state: bool = True) -> None:
    """
    Compare checkpoint tensors vs model.state_dict() keys and shapes.
    Raise if strict_state=True and mismatches are found.
    """
    ckpt_sd = _load_raw_state_dict(ckpt_dir)
    if not ckpt_sd:  # if we can't read raw sd, best-effort skip
        return

    model_sd = model.state_dict()
    ckpt_keys = set(ckpt_sd.keys())
    model_keys = set(model_sd.keys())

    unexpected = sorted(ckpt_keys - model_keys)
    missing = sorted(model_keys - ckpt_keys)

    shape_mismatch = []
    for k in ckpt_keys & model_keys:
        if tuple(ckpt_sd[k].shape) != tuple(model_sd[k].shape):
            shape_mismatch.append((k, tuple(ckpt_sd[k].shape), tuple(model_sd[k].shape)))

    if strict_state and (unexpected or missing or shape_mismatch):
        msg = [
            f"[from_pretrained] strict_state check FAILED for {ckpt_dir}",
            f"  unexpected (in ckpt not in model): {len(unexpected)}",
            f"  missing   (in model not in ckpt):  {len(missing)}",
            f"  shape mismatches:                 {len(shape_mismatch)}",
        ]
        # Show a few examples to aid debugging
        if unexpected:     msg.append(f"    e.g. unexpected: {unexpected[:5]}")
        if missing:        msg.append(f"    e.g. missing:    {missing[:5]}")
        if shape_mismatch: msg.append(f"    e.g. shape mismatches: {shape_mismatch[:3]}")
        raise RuntimeError("\n".join(msg))

    # Non-strict: print a concise warning if anything is off
    if (unexpected or missing or shape_mismatch):
        print(
            f"[from_pretrained] non-strict load; differences detected:\n"
            f"  unexpected: {len(unexpected)}  missing: {len(missing)}  "
            f"shape mismatches: {len(shape_mismatch)}"
        )

def _round_up(x, m):
    return ((x + m -1) // m) * m 

def _attach_or_load_processor(model: PreTrainedModel,
                              source_dir: str,
                              passed_processor=None,
                              strict_processor: bool = False,
                              enforce_vocab_match: bool = True) -> None:
    """
    Attach processor/tokenizer to model.pipeline.{processor|tokenizer}.
    Optionally enforce vocab/embedding size consistency.
    """
    # 1) If explicitly provided, use it.
    if passed_processor is not None:
        if getattr(getattr(model, "pipeline", None), "processor", None) is None:
            model.pipeline.processor = passed_processor
        # Even if caller passed a processor, we can still run vocab check below
    else:
        # 2) Try to load AutoProcessor from the same folder
        try:
            proc = AutoProcessor.from_pretrained(source_dir)
            if getattr(getattr(model, "pipeline", None), "processor", None) is None:
                model.pipeline.processor = proc
        except Exception as e:
            # 3) Fallback: tokenizer-only
            print(f"Failed to load processor from {source_dir}: {e}")
            try:
                tok = AutoTokenizer.from_pretrained(source_dir)
                if hasattr(model.pipeline, "tokenizer"):
                    model.pipeline.tokenizer = tok
                else:
                    setattr(model, "tokenizer", tok)
            except Exception:
                if strict_processor:
                    raise RuntimeError(
                        f"Could not load processor or tokenizer from {source_dir}"
                    )

    # If strict_processor=True, ensure we actually have something attached
    if strict_processor:
        proc_ok = getattr(getattr(model, "pipeline", None), "processor", None) is not None
        tok_ok = (
            getattr(getattr(model, "pipeline", None), "tokenizer", None) is not None
            or getattr(model, "tokenizer", None) is not None
        )
        if not (proc_ok or tok_ok):
            raise RuntimeError("No processor/tokenizer attached after load (strict_processor=True).")

    # Optional: enforce that embedding size matches tokenizer vocab
    if enforce_vocab_match:
        # Get tokenizer (from processor or directly)
        tokenizer = None
        proc = getattr(getattr(model, "pipeline", None), "processor", None)
        if proc is not None and hasattr(proc, "tokenizer"):
            tokenizer = proc.tokenizer
        if tokenizer is None:
            tokenizer = getattr(getattr(model, "pipeline", None), "tokenizer", None)
        if tokenizer is None:
            tokenizer = getattr(model, "tokenizer", None)

        if tokenizer is not None:
            try:
                tok_len = len(tokenizer)
                allow_multiples = (64,128,256,512)
                # Try to get input embedding matrix size
                emb = model.pipeline.llm.get_input_embeddings()
                if emb is not None and hasattr(emb, "num_embeddings"):
                    num_emb = int(emb.num_embeddings)
                    ok = {tok_len}
                    for m in allow_multiples:
                        ok.add(_round_up(tok_len, m))
                    
                    if num_emb not in ok:
                        raise RuntimeError(
                            f"Embedding rows {num_emb} not compatible with tokenizer size {tok_len} "
                            f"(allowed padded sizes: {sorted(ok)})"
                        )
            except Exception as e:
                # If model has no standard embeddings (rare), skip check
                # or re-raise if you prefer strict behavior
                raise


class VLMConfig(PretrainedConfig):
    model_type = "vlm"
    
class VLMForCausalLM(PreTrainedModel):
    config_class = VLMConfig
    _supports_tp = False
    def __init__(self, config: VLMConfig, pipeline=None, **kwargs):
        super().__init__(config, **kwargs)
        self._tp_plan = [] 
        self.pipeline = pipeline
        
        if self.pipeline is not None:
            self._post_init_with_pipeline()
        
    def _post_init_with_pipeline(self):        
        if self.pipeline.tokenizer.pad_token_id is None:
            self.pipeline.tokenizer.pad_token = self.pipeline.tokenizer.eos_token

        ic(self.pipeline.tokenizer.model_max_length)

        self.pipeline.tokenizer.padding_side = self.pipeline.cfg.llm.params.tokenizer.padding_side
        if self.pipeline.processor is not None and hasattr(self.pipeline.processor, "tokenizer"):
            self.pipeline.processor.tokenizer.padding_side = self.pipeline.cfg.llm.params.tokenizer.padding_side
        
        # if is_main_process():
        #     for name, module in self.pipeline.named_modules():
        #         if 'merger' in name:
        #             print(module, type(module))
        # exit()
    
    def gradient_checkpointing_enable(self, *args, **kwargs):
        self.pipeline.llm.gradient_checkpointing_enable()

    def gradient_checkpointing_disable(self, *args, **kwargs):
        self.pipeline.llm.gradient_checkpointing_disable()

    # ---- SAVE: write model weights/config as usual, then also save processor/tokenizer ----
    def save_pretrained(self, save_directory, **kwargs):
        # 1) HF standard: writes config + sharded weights/safetensors
        self.config.model_type = "vlm"
        if getattr(self, "pipeline", None) is not None:
            # unwrap PEFT to base LLM if needed
            llm = getattr(self.pipeline.llm, "base_model", self.pipeline.llm)
            if hasattr(llm, "config"):
                self.config.text_config = llm.config.to_dict()
            vis = getattr(self.pipeline, "vision_model", None)
            if hasattr(vis, "config"):
                self.config.vision_config = vis.config.to_dict()

        # optional: make Auto* work with your local classes
        self.config.auto_map = {
            "AutoConfig":           "models.modeling_cls.VLMConfig",
            "AutoModelForCausalLM": "models.modeling_cls.VLMForCausalLM",
        }
        
        super().save_pretrained(save_directory, **kwargs)

        # 2) Save generation config if present (for reproducible decoding)
        gen_conf = getattr(self, "generation_config", None)
        if gen_conf is not None:
            gen_conf.save_pretrained(save_directory)

        # 3) Save processor/tokenizer if present in pipeline
        proc = getattr(getattr(self, "pipeline", None), "processor", None)
        if proc is not None:
            try:
                # AutoProcessor handles both image processor and tokenizer if bundled
                proc.save_pretrained(save_directory)
            except Exception:
                # Fallback: try tokenizer-only if your processor isn’t an HF Processor
                tok = getattr(proc, "tokenizer", None)
                if tok is not None:
                    tok.save_pretrained(save_directory)


    # ---- LOAD: restore model weights/config, then attach processor/tokenizer from same folder ----
    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path,
                        pipeline=None,
                        processor=None,
                        strict_state: bool = True,
                        strict_processor: bool = False,
                        enforce_vocab_match: bool = True,
                        **kwargs):
        """
        strict_state:       raise if missing/unexpected/shape mismatches vs checkpoint.
        strict_processor:   raise if processor/tokenizer can't be attached from ckpt (and none passed).
        enforce_vocab_match:raise if tokenizer.vocab_size != model input embedding size.

        kwargs are forwarded to HF PreTrainedModel.from_pretrained (e.g., torch_dtype, device_map, etc.).
        """
        # 1) Load model weights via HF
        ic(kwargs)
        print(pretrained_model_name_or_path)
        ic(type(super()))
        model = super().from_pretrained(pretrained_model_name_or_path, **kwargs)

        if pipeline is None:
            raise ValueError("VLMForCausalLM.from_pretrained requires pipeline=...")

        model.pipeline = pipeline
        model._post_init_with_pipeline()

        # 2) Attach processor / tokenizer
        _attach_or_load_processor(
                                model,
                                pretrained_model_name_or_path,
                                passed_processor=processor,
                                strict_processor=strict_processor,
                                enforce_vocab_match=enforce_vocab_match
                                )

        # 3) Verify weights against ckpt (keys+shape)
        _verify_weights(model, pretrained_model_name_or_path, strict_state=strict_state)

        return model

    def save_pretrained_clean(
        self, save_directory: str, *,
        strategy: str = "adapters",        # "adapters" | "merged"
        base_model_id: str = None,
        notes: str | None = None,
    ):
        if strategy == "adapters":
            if not base_model_id:
                base_model_id = getattr(self.pipeline.cfg.llm, "name", None)
            if not base_model_id:
                raise ValueError("base_model_id required for 'adapters' saving.")
            return save_checkpoint_adapters(
                self, save_directory, base_model_id,
                processor=getattr(self.pipeline, "processor", None),
                llm_dtype=str(getattr(self.pipeline.llm, "dtype", "bfloat16")).replace("torch.",""),
                load_in_4bit=getattr(self.pipeline.cfg.llm, "load_in_4bit", False),
                load_in_8bit=getattr(self.pipeline.cfg.llm, "load_in_8bit", False),
                attn_implementation=getattr(self.pipeline.cfg.llm, "attn_implementation", None),
                notes=notes,
            )
        if strategy == "merged":
            return save_checkpoint_merged(
                self, save_directory,
                processor=getattr(self.pipeline, "processor", None),
                cast_to=torch.bfloat16, notes=notes,
            )
        raise ValueError(f"Unknown strategy: {strategy}")

    @classmethod
    def load_pretrained_clean(
        cls,
        ckpt_dir: str,
        pipeline,
        processor=None,
        strict_state: bool = True,
        strict_processor: bool = False,
        enforce_vocab_match: bool = True,
        **kwargs
    ):
        """
        Backward compatible loader:
          - If ckpt_dir contains manifest.json => load as "clean" checkpoint (adapters/merged).
          - Else => assume HF Trainer checkpoint folder (checkpoint-*) and load via cls.from_pretrained.
        """
        ckpt_dir = str(ckpt_dir)
        mani_path = Path(ckpt_dir) / "manifest.json"

        # Case A: manifest exists => load clean checkpoint
        if mani_path.exists():        
            load_checkpoint_into_pipeline(
                pipeline,
                ckpt_dir,
                device_map=kwargs.get("device_map", None),
            )
            ic(type(pipeline.llm))
            model = cls(config=cls.config_class(), pipeline=pipeline, **kwargs)
            return model
        # Case B: HF Trainer checkpoint (checkpoint-*)
        # Load the LLM directly from the checkpoint folder into the pipeline.
        base_model_id = getattr(pipeline.cfg.llm, "name", None)
        if not base_model_id:
            raise ValueError("pipeline.cfg.llm.name must be set to load HF Trainer checkpoints cleanly.")

        load_hf_trainer_checkpoint_into_pipeline(
            pipeline,
            ckpt_dir,
            base_model_id=base_model_id,
            device_map=kwargs.get("device_map", None),
            llm_dtype=str(getattr(pipeline.cfg.llm, "dtype", "bfloat16")).replace("torch.",""),
            attn_implementation=getattr(pipeline.cfg.llm, "attn_implementation", None),
        )

        model = cls(config=cls.config_class(), pipeline=pipeline, **kwargs)
        # Attach or load processor and optionally enforce vocab
        _attach_or_load_processor(
            model,
            ckpt_dir,
            passed_processor=processor,
            strict_processor=strict_processor,
            enforce_vocab_match=enforce_vocab_match,
        )

        gen_path = ckpt_dir / "generation_config.json"
        if mani_path.exists and gen_path.exists():
            model.generation_config = GenerationConfig.from_pretrained(str(ckpt_dir))

        return model

    def forward(self, 
                input_ids: torch.LongTensor = None,
                attention_mask: torch.LongTensor = None,
                labels: torch.LongTensor = None, 
                pixel_values: torch.Tensor = None,
                modality_mask: torch.Tensor = None, 
                context=None, 
                qas: Optional[List[Dict[str, Any]]] = None,
                prompt: str = None,
                target=None,
                use_cache: bool = False,
                **kwargs):
        ic(kwargs)
        
        inputs_embeds, attn_mask, final_labels, extra_kwargs = self.pipeline.prepare_forward(
            pixel_values=pixel_values,
            modality_mask=modality_mask,
            attention_mask=attention_mask,
            input_ids=input_ids,
            labels=labels,
            context=context,
            qas=qas,
            prompt=prompt,
            target=target,
            **kwargs,
        )

        if pixel_values is not None and 'pixel_values' not in extra_kwargs:
            kwargs.setdefault("pixel_values", pixel_values)

        ic(type(pixel_values), len(pixel_values) if pixel_values is not None else None)
        ic(pixel_values[0].keys())


        ic(extra_kwargs.keys(), kwargs.keys())
        if is_moe_qwen3(self.pipeline.llm):
            with torch.autocast(device_type="cuda", enabled=False):
                outputs = self.pipeline.llm(
                    input_ids=None,
                    inputs_embeds=inputs_embeds,
                    attention_mask=attn_mask,
                    labels=final_labels,
                    use_cache=use_cache,
                    **extra_kwargs,
                )
        else:
            outputs = self.pipeline.llm(
                input_ids=None,
                inputs_embeds=inputs_embeds,
                attention_mask=attn_mask,
                labels=final_labels,
                use_cache=use_cache,
                **extra_kwargs,
            )

        ic(outputs.keys())
        
        if not hasattr(self, "_debug_once"):
            self._debug_once = True
            print("Any grad? ", any(p.requires_grad for p in self.pipeline.llm.parameters()))
            print("loss.requires_grad: ", (outputs.loss is not None) and outputs.loss.requires_grad)

        
        
        if not hasattr(self, "_fwd_io_printed"):
            self._fwd_io_printed = True
            _pretty_print_model_io(
                self.pipeline.tokenizer,
                input_ids=input_ids, labels=final_labels, tag="TRAIN FWD",
            )

        del inputs_embeds, attn_mask, final_labels, extra_kwargs

        return CausalLMOutputWithCrossAttentions(
            loss=getattr(outputs, "loss", None),
            logits=getattr(outputs, "logits", None),
            # past_key_values=getattr(outputs, "past_key_values", None),
            # hidden_states=getattr(outputs, "hidden_states", None),
            # attentions=getattr(outputs, "attentions", None),
        )

    def generate(self, *args, **kwargs):
        return super().generate(*args, **kwargs)
    
    @torch.no_grad()
    def generate_from_batch(self, batch, processor_kwargs=None, **gen_kwargs):
        """
        Expects a batch from your collator:
        - pixel_values: [B,M,1,D,H,W]
        - modality_mask: [B,M]
        - (optional) input_ids / attention_mask / labels if collator built the text
        - (optional) prompt strings & targets not required if collator already built input_ids

        Returns:
        sequences: torch.LongTensor [B, T_gen or T_full] from LLM.generate(...)
        also returns attention_mask and prompt lengths for trimming
        """
        device = self.pipeline.llm.device
        processor_kwargs = processor_kwargs or {}
        attn_mask, extra = self.pipeline.prepare_generation(batch, **processor_kwargs)
        extra = extra or {}

        # ---- NULL / NO-MODALITIES SHORT-CIRCUIT ----
        if extra.get("null_generation", False):
            tok = self.pipeline.tokenizer

            # robust batch size
            if "modality_mask" in batch and torch.is_tensor(batch["modality_mask"]):
                bsz = int(batch["modality_mask"].shape[0])
            elif "pixel_values" in batch and torch.is_tensor(batch["pixel_values"]):
                bsz = int(batch["pixel_values"].shape[0])
            elif "input_ids" in batch and torch.is_tensor(batch["input_ids"]):
                bsz = int(batch["input_ids"].shape[0])
            elif "ids" in batch and batch["ids"] is not None:
                bsz = len(batch["ids"])
            else:
                bsz = 1

            reason = extra.get("null_reason", "NO_MODALITIES")
            text = f"<REPORT> {str(reason).upper()} </REPORT>"
            out_ids = tok.encode(text, add_special_tokens=False)

            # put on same device as model
            out = torch.tensor(out_ids, device=device, dtype=torch.long).unsqueeze(0).repeat(bsz, 1)
            prompt_width = 0
            return out, prompt_width
            
        input_ids = extra.pop("input_ids", None)
        attention_mask = extra.pop("attention_mask", None)
        if attention_mask is None and attn_mask is not None:
            attention_mask = attn_mask

        # move to device
        if torch.is_tensor(input_ids) and input_ids.device != device:
            input_ids = input_ids.to(device)
        if torch.is_tensor(attention_mask) and attention_mask.device != device:
            attention_mask = attention_mask.to(device)

        # move any tensor kwargs in extra to device (safe)
        for k, v in list(extra.items()):
            if torch.is_tensor(v) and v.device != device:
                extra[k] = v.to(device)

        # prompt_lens = attention_mask.long().sum(dim=-1)
        if attention_mask is not None and torch.is_tensor(attention_mask):
            prompt_lens = attention_mask.sum(dim=-1)
        elif input_ids is not None and torch.is_tensor(input_ids):
            pad_id = getattr(self.pipeline.tokenizer, "pad_token_id", None)
            if pad_id is None:
                pad_id = getattr(self.pipeline.tokenizer, "eos_token_id", 0)
            prompt_lens = (input_ids != pad_id).sum(dim=-1)
        else:
            prompt_lens = None # unknown => skip trimming
        
        # TODO: kwargs CLEAN UP
        ic(gen_kwargs, extra.keys())
        
        if is_moe_qwen3(self.pipeline.llm):
            with torch.autocast(device_type="cuda", enabled=False):
                sequences = self.pipeline.llm.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    **extra,
                    **gen_kwargs,
                )
        else:
            sequences = self.pipeline.llm.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                **extra,
                **gen_kwargs,
            )

        
        prompt_width = input_ids.shape[1] if input_ids is not None else None
        gen_only = sequences[:, prompt_width:] if prompt_width else sequences
        _pretty_print_model_io(
            self.pipeline.tokenizer,
            input_ids=input_ids, output_ids=gen_only, tag="GENERATE",
        )

        # ic(sequences.size(1))

        # if hasattr(self.pipeline, "processor"):
        #     outputs = self.pipeline.processor.batch_decode(
        #         sequences, skip_special_tokens=True, clean_up_tokenization_spaces=False,
        #     )
        # else:
        #     outputs = self.pipeline.tokenizer.batch_decode(
        #         sequences, skip_special_tokens=True, clean_up_tokenization_spaces=False,
        #     )
        # ic(sequences.size(), outputs)
        
        return sequences, prompt_width

