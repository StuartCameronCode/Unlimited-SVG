"""Dump PyTorch reference values used by the Swift parity tests.

Runs the official Hugging Face model code on CPU in float32. It calls the
submodules directly instead of `infer()`, because `infer()` hard-codes CUDA.

Usage:
    python tools/reference/dump_reference.py --model DIR --out DIR [--image PATH ...]

Writes, per image, `<stem>.json` (shapes, stats, small slices, token ids) into
`swift/Tests/UnlimitedSVGKitTests/Fixtures/` (or `--fixtures-dir`) and `<stem>.safetensors` (full tensors) into `--out`.
It also writes `interpolation.json` with synthetic interpolation cases.
"""

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    NUM_IMAGE_TOKENS, decoder_step, encode_image, load_model, preprocess, prompt_ids,
)

REPO = Path(__file__).resolve().parents[2]
FIXTURES = REPO / "swift" / "Tests" / "UnlimitedSVGKitTests" / "Fixtures"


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


def run_image(model, tokenizer, encoder_module, image_path, out_dir, steps, fixtures):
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

        encoded = encode_image(model, pixels)
        sam, clip = encoded["sam"], encoded["clip"]
        projected, merged = encoded["projected"], encoded["merged"]

        result["sam"] = {**stats(sam), "slice": sam[0, :4, :2, :2].tolist()}
        result["clip"] = {**stats(clip), "slice": clip[0, :3, :4].tolist()}
        result["projected"] = {**stats(projected), "slice": projected[0, :3, :4].tolist()}
        result["merged"] = stats(merged)

        input_ids, suffix = prompt_ids(tokenizer)
        result["suffix_ids"] = suffix
        result["input_length"] = len(input_ids)

        embed = inner.get_input_embeddings()
        embeds = embed(torch.tensor([input_ids]))
        embeds[0, 1:1 + NUM_IMAGE_TOKENS] = merged

        generated = []
        first_logits = None
        current = embeds
        past = None
        for step in range(steps):
            logits, past = decoder_step(model, current, past)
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
    (fixtures / f"{stem}.json").write_text(json.dumps(result, indent=1))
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
    parser.add_argument("--fixtures-dir", type=Path, default=FIXTURES,
                        help="Where to write <stem>.json and interpolation.json "
                             "(default: the Swift test fixtures).")
    args = parser.parse_args()

    torch.set_grad_enabled(False)
    fixtures = args.fixtures_dir
    fixtures.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    diagram = FIXTURES / "diagram.png"
    if not diagram.exists():
        make_diagram(diagram)
    images = args.image or [diagram, REPO / "assets" / "logo.png"]

    model, tokenizer, encoder_module = load_model(str(args.model))
    (fixtures / "interpolation.json").write_text(
        json.dumps(interpolation_cases(encoder_module), indent=1))
    for image in images:
        run_image(model, tokenizer, encoder_module, image, args.out, args.steps, fixtures)


if __name__ == "__main__":
    main()
