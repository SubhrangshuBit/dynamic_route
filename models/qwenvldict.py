from collections import defaultdict
import os
import re
from typing import Any, Optional, Dict, List, Tuple
import math
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from models.qwenvlnative import QwenVLNativePipeline, volume_to_frames

class QwenVLDictPipeline(QwenVLNativePipeline):

    def _ensure_dhw(self, vol: torch.Tensor) -> torch.Tensor:
        """
        Ensure tensor is [1, D, H, W]. Accepts [1,H,W,D] or [1,D,H,W] or [D,H,W].
        Uses cfg.img_size heuristic to detect H/W vs D when needed.
        """
        if not torch.is_tensor(vol):
            raise TypeError(f"Volume must be torch.Tensor, got {type(vol)}")

        if vol.dim() == 4:
            # [1,H,W,D] or [1,D,H,W]
            _, a, b, c = vol.shape
            if a == self.cfg.img_size and b == self.cfg.img_size:
                # [1,H,W,D] -> [1,D,H,W]
                return vol.permute(0, 3, 1, 2).contiguous()
            return vol.contiguous()  # assume already [1,D,H,W]

        if vol.dim() == 3:
            # [D,H,W] or [H,W,D]
            d0, d1, d2 = vol.shape
            if d1 == self.cfg.img_size and d2 == self.cfg.img_size:
                # [D,H,W] -> [1,D,H,W]
                return vol.unsqueeze(0).contiguous()
            if d0 == self.cfg.img_size and d1 == self.cfg.img_size:
                # [H,W,D] -> [1,D,H,W]
                return vol.permute(2, 0, 1).unsqueeze(0).contiguous()
            # fallback: treat first dim as D
            return vol.unsqueeze(0).contiguous()

        # Unexpected; try to coerce
        return vol.view(1, -1, self.cfg.img_size, self.cfg.img_size)

    def _expand_sample_dict(self, sample_dict: Dict[str, Any]) -> Dict[str, List[torch.Tensor]]:
        """
        Normalize per-sample dict into: modality -> list[volume_tensor]
        Supports both grouped-lists and flattened-key styles.
        """
        # If any value is a list, assume grouped-lists form
        if any(isinstance(v, list) for v in sample_dict.values()):
            grouped: Dict[str, List[torch.Tensor]] = {m: [] for m in self.cfg.img_modal}
            for m in self.cfg.img_modal:
                for v in sample_dict.get(m, []):
                    if isinstance(v, torch.Tensor):
                        grouped[m].append(v)
            return grouped

        # Otherwise assume flattened keys "MOD_idx"
        grouped = {m: [] for m in self.cfg.img_modal}
        for k, v in sample_dict.items():
            if not isinstance(v, torch.Tensor):
                continue
            base = k
            if "_" in k:
                base = k.rsplit("_", 1)[0]
            if base in grouped:
                grouped[base].append(v)
        return grouped


    def build_messages(
        self,
        base_prompt: str,
        pixel_values: Any,
        modality_mask: torch.Tensor,  # still provided (B, M); not strictly required here
        context: Any = None,
        qas: Any = None, # just to avoid errors when calling build_messages from super()
    ):
        """
        Build Qwen VL chat messages where each *volume* becomes an image list or a video.
        """
        messages = []
        B = len(pixel_values)
        for b in range(B):
            content = []
            
            # 1. Add context first (if any)
            if context:
                ctx_b = context[b] if b < len(context) else None
                if ctx_b is not None:
                    if isinstance(ctx_b, dict):
                        ctx = ", ".join([f"{k}: {v}" for k, v in ctx_b.items()])
                    else:
                        ctx = str(ctx_b).replace("Clinical context:\n","")
                    content.append({"type": "text", "text": f"Clinical context (for reference only; do not restate):\n{ctx}\n\n"})

            # 2. Build list of all visual elements (NO modality labels as separate elements)
            visual_elements = []
            sample_dict = pixel_values[b]
            grouped = self._expand_sample_dict(sample_dict)
            
            all_frames = []
            mod_frame_counts = defaultdict(list)
            for mod in self.cfg.img_modal:
                vols = grouped.get(mod, [])
                for i, vol in enumerate(vols):
                    v = self._ensure_dhw(vol)
                    frames = volume_to_frames(v, max_frames=self.cfg.max_frames, axis=self.cfg.axis)
                    mod_frame_counts[mod].append(len(frames))

                    if not frames or len(frames) == 0:
                        continue
                    
                    if self.cfg.as_video:
                        all_frames.extend(frames)
                    else:
                        # For images, add each frame as separate image element
                        for img in frames:
                            visual_elements.append({"type": "image", "image": img})

            if self.cfg.as_video and all_frames:
                visual_elements.append({"type": "video", "video": all_frames})
            # 3. Build modality summary string
            modality_info = []
            for mod in self.cfg.img_modal:
                vols = grouped.get(mod, [])
                if vols:
                    modality_info.append(f"{mod}: {len(mod_frame_counts[mod])} {'volumes' if len(mod_frame_counts[mod]) > 1 else 'volume'} ({sum(mod_frame_counts[mod])} {'frames' if sum(mod_frame_counts[mod]) > 1 else 'frame'})")
            
            # 4. Create final prompt with modality info
            modality_str = f"\n\n[Modalities - {', '.join(modality_info)}]" if modality_info else ""
            final_text = f"{base_prompt}{modality_str}"
            
            # 5. Insert visual elements as a CONTIGUOUS block, then final text
            # This is the critical fix: all visual elements must be adjacent
            if visual_elements:
                # Insert before the final text prompt
                content.extend(visual_elements)
            
            content.append({"type": "text", "text": final_text})

            # 6. Build message
            messages.append([
                {
                "role": "system",
                "content": [{"type": "text", "text": self.cfg.system_prompt}] if self.cfg.use_system_prompt and self.cfg.system_prompt else [],
            },
            {
                "role": "user", 
                "content": content
            }])

        # ic(messages)
        
        return messages
    

class QwenVLDictQAPipeline(QwenVLDictPipeline):
    def _normalize_qtype_key(self, qtype: str) -> str:
        # Match your YAML keys, e.g. "Cloze (Masked Word)" -> "Cloze_Masked_Word"
        if not qtype:
            return ""
        k = qtype.strip()
        k = re.sub(r"[()/\-]", " ", k)
        k = re.sub(r"\s+", "_", k).strip("_")
        return k

    def _safe_get(self, d, *keys, default=None):
        for k in keys:
            if isinstance(d, dict) and k in d:
                return d[k]
        return default
    
    def build_messages(
        self,
        base_prompt: str,
        pixel_values: Any,
        modality_mask: torch.Tensor,
        context: Any = None,
        qas: Any = None,
    ):
        """
        Build Qwen VL chat messages where each *volume* becomes an image list or a video.

        If qas is provided, we build a QA-style user prompt using:
        - cfg.default_fixed_prompt
        - cfg.qa_prompts[Question Type]
        - Report Sentence (as context text)
        - Question
        """
        messages = []
        B = len(pixel_values)

        # Allow qas to be a single dict or a list; if list, we pick first per sample unless you later loop.
        # If you want to train on all qas per case, you should explode the dataset upstream.
        def get_qa_for_b(qas_obj, b):
            if qas_obj is None:
                return None
            # if caller passed list of qas for whole batch (length B)
            if isinstance(qas_obj, list) and len(qas_obj) == B and isinstance(qas_obj[b], (list, dict)):
                qb = qas_obj[b]
            else:
                qb = qas_obj

            # qb can be list[qa] or qa dict
            if isinstance(qb, list):
                return qb[0] if len(qb) else None
            if isinstance(qb, dict):
                return qb
            return None

        for b in range(B):
            content = []

            # ---------- 1) Optional clinical context ----------
            if context:
                ctx_b = context[b] if b < len(context) else None
                if ctx_b is not None:
                    if isinstance(ctx_b, dict):
                        ctx = ", ".join([f"{k}: {v}" for k, v in ctx_b.items()])
                    else:
                        ctx = str(ctx_b).replace("Clinical context:\n", "")
                    content.append({
                        "type": "text",
                        "text": f"Clinical context (for reference only; do not restate):\n{ctx}\n\n"
                    })

            # ---------- 2) Visual elements (keep contiguous) ----------
            visual_elements = []
            sample_dict = pixel_values[b]
            grouped = self._expand_sample_dict(sample_dict)

            all_frames = []
            mod_frame_counts = defaultdict(list)

            for mod in self.cfg.img_modal:
                vols = grouped.get(mod, [])
                for i, vol in enumerate(vols):
                    v = self._ensure_dhw(vol)
                    frames = volume_to_frames(v, max_frames=self.cfg.max_frames, axis=self.cfg.axis)
                    mod_frame_counts[mod].append(len(frames))
                    if not frames:
                        continue

                    if self.cfg.as_video:
                        all_frames.extend(frames)
                    else:
                        for img in frames:
                            visual_elements.append({"type": "image", "image": img})

            if self.cfg.as_video and all_frames:
                visual_elements.append({"type": "video", "video": all_frames})

            # ---------- 3) Modality summary string ----------
            modality_info = []
            for mod in self.cfg.img_modal:
                vols = grouped.get(mod, [])
                if vols:
                    n_vol = len(mod_frame_counts[mod])
                    n_fr = sum(mod_frame_counts[mod])
                    modality_info.append(
                        f"{mod}: {n_vol} {'volumes' if n_vol > 1 else 'volume'} ({n_fr} {'frames' if n_fr > 1 else 'frame'})"
                    )
            modality_str = f"[Available imaging sequences: {', '.join(modality_info)}]" if modality_info else ""

            # ---------- 4) Build final user text ----------
            qa = get_qa_for_b(qas, b)

            if qa is not None:
                qtype = self._safe_get(qa, "Question Type", "Question_Type", default="")
                qkey = self._normalize_qtype_key(qtype)
                ic(qtype, qkey, type(self.cfg.qa_prompts), self.cfg.qa_prompts)
                # Pull rule text; fall back to default_fixed_prompt if missing
                qa_rule = None
                if self.cfg.qa_prompts is not None:
                    qa_rule = self.cfg.qa_prompts.get(qkey, None)
                question = self._safe_get(qa, "Question", default="").strip()
                ic(qa_rule, question)
                assert question != "", f"Missing question text for sample {b} with qas={qa}"
                
                final_text = (
                    f"{self.cfg.default_fixed_prompt}\n\n"
                    + ((f"{qa_rule}\n") if qa_rule else "")
                    + f"{question}\n\n"
                    + f"{modality_str}"
                )
            else:
                # fallback for RRG or generic usage
                final_text = f"{base_prompt}\n\n{modality_str}"

            # ---------- 5) Insert visuals contiguously then final text ----------
            if visual_elements:
                content.extend(visual_elements)
            content.append({"type": "text", "text": final_text})

            # ---------- 6) System + user messages ----------
            sys_text = self.cfg.system_prompt if (self.cfg.use_system_prompt and self.cfg.system_prompt) else ""

            messages.append([
                {"role": "system", "content": [{"type": "text", "text": sys_text}] if sys_text else []},
                {"role": "user", "content": content},
            ])

        ic(modality_str)
        ic(final_text)
        return messages