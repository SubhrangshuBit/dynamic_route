import os
from typing import Any, Optional, Dict, List, Tuple
import math
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, AutoTokenizer
from models.base import BasePipeline
from qwen_vl_utils import process_vision_info
import re

import imageio
from pathlib import Path

def save_frames_as_video(
    frames,
    output_path,
    fps=5,
):
    """
    frames: List[np.ndarray (H,W,3)] or List[torch.Tensor (3,H,W)]
    """
    output_path = Path(output_path)

    writer = imageio.get_writer(
        output_path,
        fps=fps,
        codec="libx264",
        quality=8,
        pixelformat="yuv420p",  # IMPORTANT for compatibility
    )

    for frame in frames:
        if torch.is_tensor(frame):
            frame = frame.permute(1, 2, 0).cpu().numpy()

        # if frame.ndim == 2:
        #     frame = np.stack([frame]*3, axis=-1)

        # if frame.dtype != np.uint8:
        #     frame = (frame * 255).clip(0, 255).astype(np.uint8)

        writer.append_data(frame)

    writer.close()
    print(f"Saved video to {output_path}")

PATCH = 14          # Qwen3-VL ViT patch size
MERGE_LENGTH = 4    # default visual token merge factor

def _image_token_counts_for_conv(conv, as_video=False):
    """
    From a single conversation (list[{"role","content": [...] }]), return a list K per visual element,
    where K is the number of image tokens to emit for that element after merging.
    """
    ks = []
    msgs = conv if isinstance(conv, list) else [conv]
    for msg in msgs:
        content = msg.get("content", [])
        if not isinstance(content, list):
            continue
        for ele in content:
            t = ele.get("type", "")
            is_img = ("image" in ele) or ("image_url" in ele) or (t in ("image", "image_url"))
            is_vid = ("video" in ele) or (t == "video")
            if not (is_img or is_vid):
                continue

            H = int(ele.get("resized_height", 0))
            W = int(ele.get("resized_width", 0))
            if H == 0 or W == 0:
                # fallback: be conservative; keeps behavior consistent with your earlier 224x224 pinning
                continue

            # token count per element:
            #   tokens_per_image = (H/14) * (W/14) / MERGE_LENGTH
            h_p = H // PATCH
            w_p = W // PATCH
            k = (h_p * w_p) // MERGE_LENGTH
            ks.append(max(1, k))
    return ks

def _expand_placeholders(text, counts):
    """
    Replace each "<|placeholder|>" in 'text' with that many copies, in order.
    Example: counts=[64,64,64] -> first three placeholders get expanded to 64 each.
    """
    it = iter(counts)
    def repl(_m):
        try:
            k = next(it)
        except StopIteration:
            k = 1
        return " ".join(["<|placeholder|>"] * k)
    # Replace sequentially, once per placeholder
    return re.sub(r"<\|placeholder\|>", repl, text)

def _minmax_to_uint8(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32, copy=False)
    vmin, vmax = float(np.min(x)), float(np.max(x))
    if vmax <= vmin:
        # discard
        return None
    x = (x - vmin) / (vmax - vmin)
    x = (x * 255.0).clip(0, 255).astype(np.uint8)
    return x

def volume_to_frames(
    vol: torch.Tensor,              # [1, D, H, W] or [D, H, W] (on CPU or GPU)
    max_frames: int = 16,
    axis: int = 0                   # slice along D (0), H (1), or W (2) after squeezing channel
) -> List[Image.Image]:
    """
    Turn a 3D volume into up to `max_frames` 2D frames (as PIL Images).
    """
    if vol.dim() == 4:
        # assume vol shape [1, D, H, W]
        vol = vol.squeeze(0)
    # move to cpu
    vol = vol.detach().float().cpu()
    
    vol_u8 = _minmax_to_uint8(vol.numpy())
    if vol_u8 is None:
        return []
    if vol_u8.ndim != 3:
        return []
    D, H, W = vol.shape
    # pick axis
    dims = [D, H, W]
    n_slices = dims[axis]
    if n_slices <= 0:
        return []
    
    # first identify non-empty slices along the chosen axis.
    if axis == 0:
        slice_max = vol_u8.max(axis=(1,2)) # [D]
    elif axis == 1:
        slice_max = vol_u8.max(axis=(0,2)) # [H]
    else:
        slice_max = vol_u8.max(axis=(0,1)) # [W]

    valid_idxs = np.flatnonzero(slice_max > 0)
    if valid_idxs.size == 0:
        return []
    # choose indices evenly across the chosen axis
    k = min(max_frames, int(valid_idxs.size)) if max_frames > 0 else int(valid_idxs.size)
    pick_pos = np.linspace(0, valid_idxs.size - 1, num=k, dtype=int)
    idxs = valid_idxs[pick_pos]

    frames = []
    for i in idxs:
        if axis == 0:
            sl = vol_u8[i, :, :]
        elif axis == 1:
            sl = vol_u8[:, i, :]
        else:
            sl = vol_u8[:, :, i]
        # safe guard
        if sl.max() == 0:
            continue
        frames.append(Image.fromarray(sl))
    return frames

def volume_to_grid(
    vol: torch.Tensor,              # [1, D, H, W] or [D, H, W]
    num_slices: int = 16,
    cols: int = 4,
    axis: int = 0
) -> Image.Image:
    """
    Create a single montage grid (PIL Image) from `num_slices` slices.
    """
    if vol.dim() == 4:
        vol = vol.squeeze(0)
    vol = vol.detach().float().cpu()
    D, H, W = vol.shape
    dims = [D, H, W]
    n_slices = dims[axis]
    k = min(num_slices, n_slices)
    idxs = np.linspace(0, n_slices - 1, num=k, dtype=int)

    rows = int(math.ceil(k / cols))
    tile_h, tile_w = H, W
    grid = np.zeros((rows * tile_h, cols * tile_w), dtype=np.uint8)

    for n, i in enumerate(idxs):
        if axis == 0:
            sl = vol[i, :, :].numpy()
        elif axis == 1:
            sl = vol[:, i, :].numpy()
        else:
            sl = vol[:, :, i].numpy()
        sl = _minmax_to_uint8(sl)
        r = n // cols
        c = n % cols
        grid[r * tile_h:(r + 1) * tile_h, c * tile_w:(c + 1) * tile_w] = sl

    return Image.fromarray(grid)


FACTOR = 28  # matching qwen_vl_utils.vision_process.IMAGE_FACTOR

def _guess_hw(obj):
    """Return (H,W) or None from many common containers."""
    # torch tensors
    if isinstance(obj, torch.Tensor):
        # (C,H,W), (T,C,H,W), or already (H,W)...
        if obj.ndim >= 2:
            H = int(obj.shape[-2])
            W = int(obj.shape[-1])
            return H, W
        return None
    # PIL
    if isinstance(obj, Image.Image):
        W, H = obj.size
        return int(H), int(W)
    # numpy
    if isinstance(obj, np.ndarray):
        if obj.ndim >= 2:
            H, W = obj.shape[-3:-1] if obj.ndim >= 3 else obj.shape[-2:]
            return int(H), int(W)
        return None
    # dict: look for obvious fields
    if isinstance(obj, dict):
        # direct hints first
        rh, rw = obj.get("resized_height"), obj.get("resized_width")
        if isinstance(rh, int) and isinstance(rw, int):
            return rh, rw
        # embedded image
        if "image" in obj and isinstance(obj["image"], Image.Image):
            W, H = obj["image"].size
            return int(H), int(W)
        # list of frames / images
        if "video" in obj and isinstance(obj["video"], (list, tuple)) and obj["video"]:
            return _guess_hw(obj["video"][0])
        # generic
        if "height" in obj and "width" in obj:
            return int(obj["height"]), int(obj["width"])
        return None
    # list/tuple: try first element
    if isinstance(obj, (list, tuple)) and obj:
        return _guess_hw(obj[0])
    return None

def _attach_resize_hints(messages_batch, pixel_values=None, *, as_video=False):
    """
    Adds per-element hints so process_vision_info keeps your sizes and frame count.
    Works when pixel_values are tensors, dicts, PILs, or lists.
    """
    # Build a per-sample (H,W) list if possible (optional; we’ll also infer per-element below)
    hw_by_sample = []
    if pixel_values is not None:
        if torch.is_tensor(pixel_values):
            # pixel_values is (B, C, H, W) or similar
            B = pixel_values.shape[0]
            for i in range(B):
                hw_by_sample.append(_guess_hw(pixel_values[i]))
        elif isinstance(pixel_values, (list, tuple)):
            for pv in pixel_values:
                hw_by_sample.append(_guess_hw(pv))
        else:
            # single item
            hw_by_sample.append(_guess_hw(pixel_values))

    # iterate conversations
    for i, conv in enumerate(messages_batch):
        sample_hw = hw_by_sample[i] if i < len(hw_by_sample) else None
        # conv can be a list of messages or a dict (single message)
        msgs = conv if isinstance(conv, list) else [conv]
        for msg in msgs:
            content = msg.get("content", [])
            if not isinstance(content, list):
                continue
            for ele in content:
                t = ele.get("type", "")
                is_img = ("image" in ele) or ("image_url" in ele) or (t in ("image", "image_url"))
                is_vid = ("video" in ele) or (t == "video")
                if not (is_img or is_vid):
                    continue

                # Prefer element-specific size; fallback to sample size
                hw = _guess_hw(ele) or sample_hw
                if hw is None:
                    # If we truly can't infer, skip hinting this element
                    continue
                H, W = hw

                # Ensure multiples of 28; if yours are already multiples, this is a no-op
                if H % FACTOR or W % FACTOR:
                    H = (H // FACTOR) * FACTOR
                    W = (W // FACTOR) * FACTOR

                # Pin size and pixel budget so smart_resize is a no-op
                ele["resized_height"] = int(H)
                ele["resized_width"]  = int(W)
                ele["min_pixels"]     = int(H * W)
                ele["max_pixels"]     = int(H * W)

                # For videos, also pin frame count to avoid fps-based subsampling
                if as_video and is_vid:
                    # If you know your exact frame count N for this sample, set it here:
                    if "nframes" not in ele:
                        # try to infer from list of frames, else pick a sensible value
                        if isinstance(ele.get("video"), (list, tuple)):
                            ele["nframes"] = len(ele["video"])
                        else:
                            ele["nframes"] = ele.get("nframes", 16)

    return messages_batch

class QwenVLNativePipeline(BasePipeline):

    def _init_light(self):
        # if 'qwen3' in self.cfg.llm.name.lower():
        #     self.processor = Qwen3VLProcessor.from_pretrained(
        #         self.cfg.llm.name, trust_remote_code=True
        #     )
        # else:
        self.processor = AutoProcessor.from_pretrained(
            self.cfg.llm.name, trust_remote_code=True, # **self.cfg.llm.params.tokenizer,
        )
        
        self.tokenizer = AutoTokenizer.from_pretrained(self.cfg.llm.name,
                                                        **self.cfg.llm.params.tokenizer,
                                                        trust_remote_code=True)

        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.processor.tokenizer = self.tokenizer

        ic(id(self.tokenizer) == id(self.processor.tokenizer))
        ic(self.tokenizer.model_max_length)
        ic(self.processor.tokenizer.model_max_length)
        ic(self.tokenizer.padding_side, self.processor.tokenizer.padding_side)
        ic(self.tokenizer.pad_token_id, self.processor.tokenizer.pad_token_id)


    # ---- You won't use BasePipeline.encode_vision or inject_visual_embeds anymore ----
    def encode_vision(self, *args, **kwargs):
        raise NotImplementedError("QwenNativeVLPipeline uses AutoProcessor; no manual vision encoding needed.")

    def inject_visual_embeds(self, *args, **kwargs):
        raise NotImplementedError("QwenNativeVLPipeline uses AutoProcessor; no manual token injection needed.")
    
    def build_messages(self, base_prompt, pixel_values, modality_mask, context=None, qas=None):
        messages = []

        B, M = pixel_values.shape[:2]
        vol_cpu = pixel_values.detach().cpu()  # [B, M, 1, D, H, W]
        mask_cpu = modality_mask.to(torch.bool).detach().cpu()
        for b in range(B): 
            content = []
            if context:
                if isinstance(context, dict):
                    ctx = ", ".join([f"{k}: {v}" for k, v in context[b].items()])
                else:
                    ctx = context[b]
                content.append({"type": "text", "text": f"Clinical context: {ctx}"})
            ic(b, content)
            present_modalities, images_list, videos_list = self._build_sample_visuals(vol_cpu[b], mask_cpu[b])
            ic(present_modalities, len(images_list), len(videos_list))
            for enum, present_mod in enumerate(present_modalities):
                ic(enum, present_mod)
                content.append({"type": "text", "text": f"Modality {enum+1}: {present_mod}"})
                    
                if self.cfg.as_video:
                    ic(type(videos_list[enum]), type(videos_list[enum][0]))
                    content.append({"type": "video", "video": videos_list[enum]})
                else:    
                    ic(len(images_list[enum]), type(images_list[enum][0]))
                    for img in images_list[enum]:
                        content.append({"type": "image", "image": img, "resized_height": self.cfg.visionmodel.img_size, "resized_width": self.cfg.visionmodel.img_size})
                
            content.append({"type": "text", "text": base_prompt})
            
            msg = [
                {
                    "role": "user",
                    "content": content
                }
            ]
            messages.append(msg)
        
        return messages

    def _build_sample_visuals(
        self,
        vol_sample: torch.Tensor,      # [M, 1, D, H, W]
        mask_sample: torch.Tensor,     # [M] bool
    ) -> Tuple[List[str], List[Any], List[Any]]:
        """
        Returns:
            modality_list: list[str] (present modalities in order)
            images_list:  if as_video=False, list[ PIL.Image ] (per modality)
            videos_list:  if as_video=True,  list[ list[PIL.Image] ] (per modality)
        Exactly one of images_list or videos_list is populated; the other is [].
        """
        images_list = []
        videos_list = []
        present_modalities = []

        M = vol_sample.shape[0]
        for m in range(M):
            if not bool(mask_sample[m]):
                continue
            present_modalities.append(self.cfg.img_modal[m])

            v = vol_sample[m]  # [1, D, H, W]
            if self.cfg.as_video:
                frames = volume_to_frames(v, max_frames=self.cfg.max_frames, axis=self.cfg.axis)
                # if len(frames) == 0:
                #     # fallback to a single grid if no frames somehow
                #     frames = [volume_to_grid(v, num_slices=self.cfg.grid_slices, cols=self.cfg.grid_cols, axis=self.cfg.axis)]
                videos_list.append(frames)
            else:
                img = volume_to_frames(v, max_frames=self.cfg.max_frames, axis=self.cfg.axis)
                images_list.append(img)

        return present_modalities, images_list, videos_list


    # Utility for Trainer/collator → model
    def prepare_forward(self, 
        *,
        pixel_values: Any,
        modality_mask: torch.Tensor,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.LongTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        context: Optional[List[Dict[str, Any]]] = None,
        qas: Optional[List[Dict[str, Any]]] = None,
        prompt: Optional[str] = None,
        target: Optional[List[str]] = None,
        max_length: Optional[int] = None,
        return_input_ids: bool = False,
        **processor_kwargs) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Dict[str, Any]]:
        """
        Returns a dict ready for self.llm(**inputs).
        """
        device = self.llm.device
        B = pixel_values.shape[0] if torch.is_tensor(pixel_values) else len(pixel_values)
        base_prompt = self.pick_prompt()

        messages = self.build_messages(base_prompt, pixel_values, modality_mask, context=context, qas=qas)
        # ic(messages[0])

        # Normalize to a batch of conversations
        if isinstance(messages, dict) or (len(messages) > 0 and isinstance(messages[0], dict)):
            # messages is a single conversation -> wrap into a batch of size 1
            messages_batch = [messages]
        else:
            # already a batch: list of conversations
            messages_batch = messages

        # 1. Attach resize hints to messages
        messages_batch = _attach_resize_hints(messages_batch, pixel_values, as_video=self.cfg.as_video)

        # 2. Process vision info for each message in the batch
        images_per_sample = []
        videos_per_sample = []
        all_video_kwargs = []

        for msg in messages_batch:
            if 'qwen2.5' in self.cfg.llm.name.lower():
                # Qwen2.5-VL path
                imgs, vids, vid_kwargs = process_vision_info(msg, return_video_kwargs=True)
                # Note: Qwen2.5 returns videos as list, not list of tuples
                if vids:
                    videos_per_sample.extend(vids)
            else:
                # Qwen3-VL path: returns videos as List[Tuple[video, metadata]]
                # ic(msg)
                imgs, vids_meta, vid_kwargs = process_vision_info(
                    msg, 
                    # image_patch_size=16, 
                    return_video_kwargs=True, 
                    # return_video_metadata=True
                )
                sample_videos = None
                
                # Flatten and separate videos from metadata
                if vids_meta:
                    merged_frames = []
                    for item in vids_meta:
                        video = item[0] if isinstance(item, (tuple, list)) else item
                        merged_frames.extend(video)
                    sample_videos = merged_frames
                videos_per_sample.append(sample_videos)
            
            # Flatten images (might be list of lists)
            if imgs:
                if isinstance(imgs[0], list):
                    images_per_sample.extend([img for sublist in imgs for img in sublist])
                else:
                    images_per_sample.extend(imgs)
            
            if vid_kwargs:
                all_video_kwargs.append(vid_kwargs)

        # 3. Select inputs based on as_video flag
        if self.cfg.as_video:
            final_images = None
            final_videos = videos_per_sample
            
        else:
            final_images = images_per_sample
            final_videos = None

        # 4. Merge video_kwargs across batch samples
        merged_video_kwargs = {}
        if all_video_kwargs:
            for key in all_video_kwargs[0].keys():
                merged_video_kwargs[key] = [d.get(key) for d in all_video_kwargs]
            for d in all_video_kwargs:
                if "num_frames" in d and d["num_frames"] is not None:
                    d["num_frames"] = int(d["num_frames"])
                if "max_frames" in d and d["max_frames"] is not None:
                    d["max_frames"] = int(d["max_frames"])

        ic("VIDEO KWARGS:", merged_video_kwargs)
        for k, v in merged_video_kwargs.items():
            ic(k, [type(x) for x in v])

        # KEEP TRUE
        add_generation_prompt=True #(False if target is not None else True)
        # 5. Apply chat template
        prompt_text_list = [
            self.processor.apply_chat_template(
                conv, tokenize=False, add_generation_prompt=add_generation_prompt, add_vision_id=True
            )
            for conv in messages_batch
        ]

        # If training (target provided), append target text after the assistant generation prompt
        if target is not None:
            # target can be List[str] or str
            if isinstance(target, str):
                target_list = [target] * len(prompt_text_list)
            else:
                target_list = target
                assert len(target_list) == len(prompt_text_list)

            # IMPORTANT: ensure your target ends with your stop token if that's your convention
            # e.g. "</REPORT>"
            full_text_list = [p + t + "</REPORT>" for p, t in zip(prompt_text_list, target_list)]
        else:
            full_text_list = prompt_text_list

        def message_has_video(conv):
            return any(
                c.get("type") == "video"
                for turn in conv
                for c in (turn.get("content") or [])
                if isinstance(c, dict)
            )

        for i, conv in enumerate(messages_batch):
            ic(message_has_video(conv))
            if final_videos is not None:
                ic(len(final_videos[i]) if final_videos[i] is not None else 0)


        # 6. CRITICAL: Set do_resize=False since process_vision_info already resized
        processor_kwargs.update({"do_resize": False})

        ic(B)
        ic("len(text_list)", len(full_text_list))
        ic("len(final_videos)", None if final_videos is None else len(final_videos))
        ic([None if v is None else (len(v), len(v[0]) if v else None) for v in (final_videos or [])])

        
        ic(self.processor.tokenizer.model_max_length)
        
        empty = (
            final_videos is None
            or (isinstance(final_videos, (list, tuple)) and len(final_videos) == 0)
            or (isinstance(final_videos, (list, tuple)) and len(final_videos) > 0 and isinstance(final_videos[0], (list, tuple)) and len(final_videos[0]) == 0)
        )
        if empty:
            # best for eval: skip sample cleanly
            print(f"Empty videos passed to processor.")


        # 7. Call processor with flattened inputs
        enc = self.processor(
            text=full_text_list,
            images=final_images,
            videos=final_videos,
            # video_metadata=final_metadata,
            return_tensors="pt",
            **processor_kwargs,
            # **merged_video_kwargs,  # Pass video-specific kwargs
        )

        enc = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in enc.items()}

        input_ids = enc["input_ids"]                       # [B, T]
        attn = enc["attention_mask"].long()                # [B, T]
        lens = attn.sum(dim=1)                            # [B] true (unpadded) lengths

        T = input_ids.size(1)
        # print("T (padded length):", T)
        # print("lens:", lens.tolist())

        # If you are using truncation with max_length, this is the #1 red flag:
        if max_length is not None:
            hit = (lens >= max_length).nonzero(as_tuple=False).flatten().tolist()
            if hit:
                raise RuntimeError(f"[TRUNCATION LIKELY] samples hitting max_length={max_length}: {hit}")

        # if final_images is not None:
        #     for i, imgs in enumerate(final_images):
        #         assert imgs is None or isinstance(imgs, list), f"Bad images at {i}"

        # if final_videos is not None:
        #     for i, vids in enumerate(final_videos):
        #         assert vids is None or isinstance(vids, list), f"Bad videos at {i}"

        # 8. Debug token counts (after encoding)
        image_token_id = self.tokenizer.convert_tokens_to_ids("<|im_start|>")
        vision_start_id = self.tokenizer.convert_tokens_to_ids("<|vision_start|>")
        visual_elements_count = len(final_videos) if self.cfg.as_video else len(final_images)
        expected_tokens = visual_elements_count * 64

        input_ids_tensor = enc['input_ids']
        if isinstance(input_ids_tensor, list):
            input_ids_tensor = torch.tensor(input_ids_tensor, device=device)

        ic(visual_elements_count)
        ic(expected_tokens)
        ic(torch.eq(input_ids_tensor, image_token_id).sum().item())
        ic(torch.eq(input_ids_tensor, vision_start_id).sum().item())
        if enc.get('pixel_values', None) is not None:
            ic(enc['pixel_values'].shape)
        if enc.get('image_grid_thw', None) is not None:
            ic(enc['image_grid_thw'].shape)

        ic(enc.keys())

        # VERY IMPORTANT: keep pixel_values; wrapper will forward it via **kwargs
        pixel_values_b = enc.get("pixel_values", None)
        if pixel_values_b is not None:
            # move to device later via **kwargs (VLMForCausalLM.forward) — or here:
            enc["pixel_values"] = pixel_values_b.to(device)
            ic(enc["pixel_values"].shape, enc["image_grid_thw"].shape)

        #### labels
        final_labels = None

        if target is not None:
            # Encode prompt-only with same processor settings (text only; no vision needed for lengths)
            prompt_enc = self.processor(
                text=prompt_text_list,
                images=final_images,
                videos=final_videos,
                return_tensors="pt",
                **processor_kwargs,
            )
            prompt_ids = prompt_enc["input_ids"].to(device)
            prompt_attn = prompt_enc["attention_mask"].to(device).long()
            prompt_lens = prompt_attn.sum(dim=1)  # [B]

            labels_tensor = enc["input_ids"].clone()
            labels_tensor[labels_tensor == self.tokenizer.pad_token_id] = -100

            # Mask everything up to prompt length
            for b in range(labels_tensor.size(0)):
                pl = int(prompt_lens[b].item())
                labels_tensor[b, :pl] = -100

            final_labels = labels_tensor

        # Compute inputs_embeds from enc["input_ids"]
        if return_input_ids:
            extra_kwargs = dict(enc)
            inputs_embeds = None
            attn_mask = enc['attention_mask']

        else:
            inputs_embeds = self.llm.get_input_embeddings()(enc["input_ids"]).to(self.llm.dtype)
            ic(inputs_embeds.shape)
            attn_mask = enc["attention_mask"]
            # Strip fields that we already extracted; keep the rest for **kwargs to llm(...)
            keep_keys = set(enc.keys()) - {"input_ids", "attention_mask"}
            extra_kwargs = {k: enc[k] for k in keep_keys}

        del enc
        return inputs_embeds, attn_mask, final_labels, extra_kwargs


    def _prepare_null_generation(self, batch, reason: str):
        # minimal attention mask to satisfy callers; shape depends on your model
        # safest: mirror input_ids length if it exists
        device = next(self.model.parameters()).device if hasattr(self, "model") else None
        input_ids = batch.get("input_ids", None)
        if input_ids is not None:
            attn_mask = torch.ones_like(input_ids, dtype=torch.long, device=input_ids.device)
        else:
            # fallback: 1 token
            attn_mask = torch.ones((len(batch.get("ids", [0])), 1), dtype=torch.long, device=device)

        extra = {
            "null_generation": True,
            "null_reason": reason,
            "ids": batch.get("ids"),
            "modality_mask": batch.get("modality_mask"),
        }
        return attn_mask, extra


    @torch.no_grad()
    def prepare_generation(
        self,
        batch,
        max_length: Optional[int] = None,
        **processor_kwargs,
    ):
        """
        Prepare inputs for generate(). Return:
          inputs_embeds, attention_mask, and a dict of extra kwargs (including pixel_values)
        so the wrapper can call `llm.generate(inputs_embeds=..., attention_mask=..., **extra)`.
        """
        ic(max_length, processor_kwargs)

        # ---- early guard: after ablation, some samples have no modalities ----
        mm = batch.get("modality_mask", None)
        if mm is not None:
            # mm: [B, M] bool
            if hasattr(mm, "sum") and int(mm.sum().item()) == 0:
                # All samples in this batch have no modalities
                return self._prepare_null_generation(batch, reason="no_modalities")

            # If B=1 this is enough. 
            # TODO: if B>1, we should check per-sample modality presence and handle mixed batches (some with, some without) more gracefully. For now we stick with per_device_eval_batch_size=1.
            if mm.ndim == 2 and mm.shape[0] == 1 and int(mm[0].sum().item()) == 0:
                return self._prepare_null_generation(batch, reason="no_modalities")
        
        ic(batch.keys())
        try:
            
            inputs_embeds, attn_mask, _, extra = self.prepare_forward(
                pixel_values=batch["pixel_values"],
                modality_mask=batch["modality_mask"],
                attention_mask=batch.get("attention_mask"),
                input_ids=batch.get("input_ids"),
                labels=None,
                context=batch.get("context"),
                qas=batch.get("qas", None),
                prompt=batch.get("prompt"),
                target=None,
                max_length=max_length,
                return_input_ids=True,
                **processor_kwargs,
            )
        except Exception as e:
            raise RuntimeError(f"Sample id: {batch.get('ids')}, {batch.get('modality_mask')}. {e}")
        return attn_mask, extra