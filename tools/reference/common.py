"""Helpers shared by the PyTorch reference scripts.

They run the official Hugging Face model code without `infer()`, which
hard-codes CUDA, so the reference can run on CPU or Apple's MPS backend.
"""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

IMAGE_TOKEN_ID = 128815
NUM_IMAGE_TOKENS = 1057
SIZE = 2048
PROMPT_SUFFIX = " SVG:"


def flatten_alpha(image):
    """Composite transparent pixels onto white, as the README does."""
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


def padded_image(path):
    """The README's 2048 × 2048 grey-padded RGB canvas (frame 0 for animations)."""
    with Image.open(path) as image:
        return ImageOps.pad(
            flatten_alpha(ImageOps.exif_transpose(image)), (SIZE, SIZE),
            method=Image.Resampling.BICUBIC, color=(127, 127, 127),
        )


def preprocess(path):
    """Model input: `[1, 3, 2048, 2048]` float32 in [-1, 1]."""
    array = np.asarray(padded_image(path), dtype=np.float32) / 255.0
    array = (array - 0.5) / 0.5
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).contiguous()


def chunked_sam_attention(module_cls):
    """Replace SAM Attention.forward with a numerically equivalent chunked version."""

    def forward(self, x):
        B, H, W, _ = x.shape
        qkv = self.qkv(x).reshape(B, H * W, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.reshape(3, B * self.num_heads, H * W, -1).unbind(0)
        rel_h, rel_w = module_cls.add_decomposed_rel_pos(
            q, self.rel_pos_h, self.rel_pos_w, (H, W), (H, W))
        q = q.view(B, self.num_heads, H * W, -1)
        k = k.view(B, self.num_heads, H * W, -1)
        v = v.view(B, self.num_heads, H * W, -1)
        rel_h = rel_h.view(B, self.num_heads, H * W, H, 1)
        rel_w = rel_w.view(B, self.num_heads, H * W, 1, W)
        outs = []
        step = 1024
        for s in range(0, H * W, step):
            e = min(s + step, H * W)
            bias = (rel_h[:, :, s:e] + rel_w[:, :, s:e]).view(B, self.num_heads, e - s, H * W)
            outs.append(F.scaled_dot_product_attention(q[:, :, s:e], k, v, attn_mask=bias))
        out = torch.cat(outs, dim=2)
        out = out.view(B, self.num_heads, H, W, -1).permute(0, 2, 3, 1, 4).reshape(B, H, W, -1)
        return self.proj(out)

    return forward


def load_model(model_dir, dtype=torch.float32):
    """Load the official model and tokenizer; returns `(model, tokenizer, encoder_module)`."""
    from transformers import AutoModel, AutoTokenizer
    from safetensors import safe_open
    from safetensors.torch import load_file

    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    options = {"low_cpu_mem_usage": True}
    weights = list(Path(model_dir).glob("model*.safetensors"))
    if len(weights) == 1:
        with safe_open(weights[0], framework="pt", device="cpu") as shard:
            metadata = shard.metadata()
        if metadata is None:
            options = {"low_cpu_mem_usage": False, "state_dict": load_file(weights[0])}
    model = AutoModel.from_pretrained(
        model_dir, trust_remote_code=True, use_safetensors=True,
        torch_dtype=dtype, attn_implementation="eager", **options,
    ).eval().to(dtype)
    attn_cls = type(model.model.sam_model.blocks[0].attn)
    encoder_module = sys.modules[attn_cls.__module__]
    attn_cls.forward = chunked_sam_attention(encoder_module)
    return model, tokenizer, encoder_module


def encode_image(model, pixels):
    """Vision features merged into the 1057 image-token embeddings, plus intermediates."""
    inner = model.model
    sam = inner.sam_model(pixels)
    clip = inner.vision_model(pixels, sam)
    features = torch.cat((clip[:, 1:], sam.flatten(2).permute(0, 2, 1)), dim=-1)
    projected = inner.projector(features)
    n = projected.shape[-1]
    grid = projected.view(32, 32, n)
    grid = torch.cat([grid, inner.image_newline[None, None, :].expand(32, 1, n)], dim=1)
    merged = torch.cat([grid.view(-1, n), inner.view_seperator[None, :]], dim=0)
    return {"sam": sam, "clip": clip, "projected": projected, "merged": merged}


def prompt_ids(tokenizer):
    """`[BOS] + [<image>] * 1057 + " SVG:"` in the `plain` template, and the suffix ids."""
    suffix = tokenizer.encode(PROMPT_SUFFIX, add_special_tokens=False)
    return [0] + [IMAGE_TOKEN_ID] * NUM_IMAGE_TOKENS + suffix, suffix


def prompt_embeddings(model, tokenizer, merged):
    ids, _ = prompt_ids(tokenizer)
    embed = model.model.get_input_embeddings()
    device = merged.device
    embeds = embed(torch.tensor([ids], device=device))
    embeds[0, 1:1 + NUM_IMAGE_TOKENS] = merged.to(embeds.dtype)
    return embeds


def decoder_step(model, inputs_embeds, past):
    """One forward pass of the language model; returns `(last-position logits float32, cache)`."""
    inner = model.model
    base_forward = type(inner).__mro__[1].forward
    out = base_forward(inner, inputs_embeds=inputs_embeds, past_key_values=past, use_cache=True,
                       return_dict=True)
    logits = model.lm_head(out.last_hidden_state[:, -1:]).float()[0, -1]
    return logits, out.past_key_values
