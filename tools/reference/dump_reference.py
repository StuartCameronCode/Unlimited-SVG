"""Dump PyTorch reference values used by the Swift parity tests.

Runs the official Hugging Face model code on CPU in float32. It calls the
submodules directly instead of `infer()`, because `infer()` hard-codes CUDA.

Usage:
    python tools/reference/dump_reference.py --model DIR --out DIR [--image PATH ...]

Writes, per image, `<stem>.json` (shapes, stats, small slices, token ids) into
`swift/Tests/Fixtures/` and `<stem>.safetensors` (full tensors) into `--out`.
It also writes `interpolation.json` with synthetic interpolation cases.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageOps
from safetensors.torch import save_file

REPO = Path(__file__).resolve().parents[2]
FIXTURES = REPO / "swift" / "Tests" / "UnlimitedSVGKitTests" / "Fixtures"
IMAGE_TOKEN_ID = 128815
NUM_IMAGE_TOKENS = 1057
SIZE = 2048


def flatten_alpha(image):
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


def preprocess(path):
    with Image.open(path) as image:
        padded = ImageOps.pad(
            flatten_alpha(ImageOps.exif_transpose(image)), (SIZE, SIZE),
            method=Image.Resampling.BICUBIC, color=(127, 127, 127),
        )
    array = np.asarray(padded, dtype=np.float32) / 255.0
    array = (array - 0.5) / 0.5
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).contiguous()


def make_diagram(path):
    image = Image.new("RGB", (640, 400), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((40, 40, 260, 160), outline="black", width=4, fill=(230, 240, 255))
    draw.ellipse((360, 60, 560, 220), outline=(200, 30, 30), width=6)
    draw.line((260, 100, 360, 140), fill="black", width=4)
    draw.polygon([(120, 260), (240, 360), (40, 360)], fill=(40, 160, 80))
    draw.rectangle((330, 280, 600, 360), fill=(250, 200, 60))
    image.save(path, optimize=True)


def stats(tensor):
    t = tensor.detach().float()
    return {
        "shape": list(t.shape),
        "mean": t.mean().item(),
        "std": t.std().item(),
        "absmean": t.abs().mean().item(),
    }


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


def load_model(model_dir):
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
        torch_dtype=torch.float32, attn_implementation="eager", **options,
    ).eval().float()
    attn_cls = type(model.model.sam_model.blocks[0].attn)
    encoder_module = sys.modules[attn_cls.__module__]
    attn_cls.forward = chunked_sam_attention(encoder_module)
    return model, tokenizer, encoder_module


def interpolation_cases(encoder_module):
    torch.manual_seed(0)
    grid = torch.randn(1, 5, 5, 3)
    bicubic = encoder_module.get_abs_pos_sam(grid, 9)
    line = torch.randn(7, 4)
    linear = F.interpolate(
        line.reshape(1, 7, -1).permute(0, 2, 1), size=13, mode="linear",
    ).reshape(-1, 13).permute(1, 0)
    return {
        "bicubic": {"input": grid[0].tolist(), "size": 9, "output": bicubic[0].tolist()},
        "linear": {"input": line.tolist(), "size": 13, "output": linear.tolist()},
    }


def run_image(model, tokenizer, encoder_module, image_path, out_dir, steps):
    inner = model.model
    pixels = preprocess(image_path)
    result = {"image": image_path.name}
    coords = [[0, 0], [1024, 1024], [700, 1500], [2047, 2047], [300, 1900]]
    result["pixels"] = {
        "coords": coords,
        "values": [pixels[0, :, y, x].tolist() for y, x in coords],
    }

    with torch.no_grad():
        sam_pos = encoder_module.get_abs_pos_sam(inner.sam_model.pos_embed, 128)
        clip_emb = inner.vision_model.embeddings
        clip_pos = encoder_module.get_abs_pos(
            clip_emb.position_embedding(clip_emb.position_ids), 1025)
        rel = inner.sam_model.blocks[2].attn.rel_pos_h
        rel_resized = F.interpolate(
            rel.reshape(1, rel.shape[0], -1).permute(0, 2, 1), size=255, mode="linear",
        ).reshape(-1, 255).permute(1, 0)
        result["tables"] = {
            "sam_pos_embed": {**stats(sam_pos), "slice": sam_pos[0, :3, :3, :4].tolist()},
            "clip_pos_embed": {**stats(clip_pos), "slice": clip_pos[0, :4, :4].tolist()},
            "rel_pos_h_block2": {**stats(rel_resized), "slice": rel_resized[:4, :4].tolist()},
        }

        sam = inner.sam_model(pixels)
        clip = inner.vision_model(pixels, sam)
        features = torch.cat((clip[:, 1:], sam.flatten(2).permute(0, 2, 1)), dim=-1)
        projected = inner.projector(features)
        n = projected.shape[-1]
        grid = projected.view(32, 32, n)
        grid = torch.cat([grid, inner.image_newline[None, None, :].expand(32, 1, n)], dim=1)
        merged = torch.cat([grid.view(-1, n), inner.view_seperator[None, :]], dim=0)

        result["sam"] = {**stats(sam), "slice": sam[0, :4, :2, :2].tolist()}
        result["clip"] = {**stats(clip), "slice": clip[0, :3, :4].tolist()}
        result["projected"] = {**stats(projected), "slice": projected[0, :3, :4].tolist()}
        result["merged"] = stats(merged)

        suffix = tokenizer.encode(" SVG:", add_special_tokens=False)
        input_ids = [0] + [IMAGE_TOKEN_ID] * NUM_IMAGE_TOKENS + suffix
        result["suffix_ids"] = suffix
        result["input_length"] = len(input_ids)

        embed = inner.get_input_embeddings()
        base_forward = type(inner).__mro__[1].forward
        ids = torch.tensor([input_ids])
        embeds = embed(ids)
        embeds[0, 1:1 + NUM_IMAGE_TOKENS] = merged

        generated = []
        first_logits = None
        current = embeds
        past = None
        for step in range(steps):
            out = base_forward(inner, inputs_embeds=current, past_key_values=past, use_cache=True,
                               return_dict=True)
            past = out.past_key_values
            logits = model.lm_head(out.last_hidden_state[:, -1:]).float()[0, -1]
            if first_logits is None:
                first_logits = logits.clone()
            token = int(torch.argmax(logits))
            generated.append(token)
            if token == 1:
                break
            current = embed(torch.tensor([[token]]))

        top = torch.topk(first_logits, 10)
        result["prefill"] = {
            "top_ids": top.indices.tolist(),
            "top_values": top.values.tolist(),
            **stats(first_logits),
        }
        result["greedy_ids"] = generated
        result["greedy_text"] = tokenizer.decode(generated)

    stem = image_path.stem
    (FIXTURES / f"{stem}.json").write_text(json.dumps(result, indent=1))
    save_file({
        "pixels": pixels.contiguous(),
        "sam": sam.contiguous(),
        "clip": clip.contiguous(),
        "projected": projected.contiguous(),
        "merged": merged.contiguous(),
        "prefill_logits": first_logits.contiguous(),
        "sam_pos_embed": sam_pos.contiguous(),
        "clip_pos_embed": clip_pos.contiguous(),
    }, str(out_dir / f"{stem}.safetensors"))
    print(f"{stem}: tokens={generated[:16]} text={result['greedy_text'][:120]!r}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--image", action="append", type=Path)
    parser.add_argument("--steps", type=int, default=64)
    args = parser.parse_args()

    torch.set_grad_enabled(False)
    FIXTURES.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    diagram = FIXTURES / "diagram.png"
    if not diagram.exists():
        make_diagram(diagram)
    images = args.image or [diagram, REPO / "assets" / "logo.png"]

    model, tokenizer, encoder_module = load_model(str(args.model))
    (FIXTURES / "interpolation.json").write_text(
        json.dumps(interpolation_cases(encoder_module), indent=1))
    for image in images:
        run_image(model, tokenizer, encoder_module, image, args.out, args.steps)


if __name__ == "__main__":
    main()
