"""Convert one image to SVG with the official PyTorch model code, without CUDA.

The README's `infer()` hard-codes CUDA. This runs the same preprocessing,
prompt and greedy (or sampled) decoding on CPU or Apple's MPS backend, so the
MLX Swift port can be compared with the original model token for token.

Usage:
    python tools/reference/run_reference.py IMAGE --model DIR --out DIR
        [--device cpu|mps] [--dtype float32|bfloat16]
        [--temperature T] [--seed N] [--max-tokens 30000]

Writes into `--out`:
    raw.txt      the decoded output
    output.svg   the first well-formed `<svg>…</svg>` (only if there is one)
    tokens.json  token ids, stop reason, timings and settings (same shape as
                 the Swift CLI's `--tokens` file)

Partial `raw.txt` and `tokens.json` are written every 500 tokens and on Ctrl-C.
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from xml.etree import ElementTree

# MPS has no antialiased bicubic upsampling (used once, for the position tables): run it on CPU.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import decoder_step, encode_image, load_model, preprocess, prompt_embeddings  # noqa: E402

EOS = 1
DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}


def extract_svg(raw):
    match = re.search(r"<svg\b.*?</svg>", raw, re.DOTALL)
    if match is None:
        return None
    try:
        ElementTree.fromstring(match.group())
    except ElementTree.ParseError:
        return None
    return match.group()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps"])
    parser.add_argument("--dtype", default="float32", choices=sorted(DTYPES))
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--max-tokens", type=int, default=30000)
    parser.add_argument("--no-stop-at-svg-end", action="store_true",
                        help="Keep going after </svg> until EOS or the token limit.")
    args = parser.parse_args()

    torch.set_grad_enabled(False)
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    dtype = DTYPES[args.dtype]
    generator = None
    if args.temperature > 0:
        if args.seed is None:
            args.seed = 0  # recorded in tokens.json, so the run can be repeated
        generator = torch.Generator(device="cpu")
        generator.manual_seed(args.seed)

    load_start = time.time()
    model, tokenizer, _ = load_model(str(args.model), dtype=dtype)
    model = model.to(device)
    print(f"loaded in {time.time() - load_start:.1f}s on {args.device} ({args.dtype})", flush=True)

    encode_start = time.time()
    pixels = preprocess(args.image).to(device=device, dtype=dtype)
    merged = encode_image(model, pixels)["merged"]
    embeds = prompt_embeddings(model, tokenizer, merged)
    if args.device == "mps":
        torch.mps.synchronize()
    encode_seconds = time.time() - encode_start
    print(f"encoded in {encode_seconds:.1f}s", flush=True)

    embed = model.model.get_input_embeddings()
    tokens = []
    reason = "maxTokens"
    generate_start = time.time()

    def write(final):
        raw = tokenizer.decode(tokens, skip_special_tokens=False)
        (args.out / "raw.txt").write_text(raw, encoding="utf-8")
        info = {
            "engine": "pytorch",
            "device": args.device,
            "precision": args.dtype,
            "temperature": args.temperature,
            "seed": args.seed,
            "maxTokens": args.max_tokens,
            "stopReason": reason if final else "partial",
            "tokenCount": len(tokens),
            "encodeSeconds": encode_seconds,
            "generateSeconds": time.time() - generate_start,
            "tokens": tokens,
        }
        (args.out / "tokens.json").write_text(json.dumps(info), encoding="utf-8")
        return raw

    current = embeds
    past = None
    tail = ""
    try:
        for index in range(args.max_tokens):
            logits, past = decoder_step(model, current, past)
            if args.temperature > 0:
                probs = torch.softmax(logits.cpu() / args.temperature, dim=-1)
                token = int(torch.multinomial(probs, 1, generator=generator))
            else:
                token = int(torch.argmax(logits))
            if token == EOS:
                reason = "endOfSequence"
                break
            tokens.append(token)
            if not args.no_stop_at_svg_end:
                tail = (tail + tokenizer.decode([token]))[-16:]
                if "</svg>" in tail:
                    reason = "svgClosed"
                    break
            current = embed(torch.tensor([[token]], device=device))
            if index % 500 == 499:
                rate = len(tokens) / (time.time() - generate_start)
                print(f"{len(tokens)} tokens, {rate:.1f} tok/s", flush=True)
                write(final=False)
    except KeyboardInterrupt:
        reason = "cancelled"
    raw = write(final=True)
    svg = extract_svg(raw)
    svg_path = args.out / "output.svg"
    if svg is not None:
        svg_path.write_text(svg, encoding="utf-8")
    elif svg_path.exists():
        svg_path.unlink()
    seconds = time.time() - generate_start
    print(f"done: {len(tokens)} tokens in {seconds:.0f}s ({reason}), "
          f"svg={'yes' if svg else 'no'}", flush=True)


if __name__ == "__main__":
    main()
