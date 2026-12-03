"""Compare SVG conversions of one image from several runs.

Each run folder holds what `tools/reference/run_reference.py` or the Swift CLI
(`--raw raw.txt --tokens tokens.json -o output.svg`) writes. Runs without
`tokens.json` (e.g. from a web demo) are compared on their renders only.

Usage:
    python tools/compare/compare_runs.py IMAGE RUN_DIR... --out DIR
        [--reference NAME] [--tokenizer tokenizer.json] [--size 1024]

Writes into `--out`:
    report.md         token parity and fidelity table
    comparison.html   the original and every render side by side (self-contained)
    renders/NAME.png  each SVG rendered with rsvg-convert, cropped to the image

Needs numpy, Pillow and `rsvg-convert` (Homebrew `librsvg`). `tokenizers` is
optional: with `--tokenizer`, divergence points are shown as text.
"""

import argparse
import base64
import html
import io
import json
import re
import subprocess
import tempfile
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from PIL import Image, ImageOps

CANVAS = 2048


def original_rgb(path):
    """Frame 0, upright, alpha on white: what the model is shown before padding."""
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image)
        if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
            rgba = image.convert("RGBA")
            white = Image.new("RGB", rgba.size, (255, 255, 255))
            white.paste(rgba, mask=rgba.getchannel("A"))
            return white
        return image.convert("RGB")


def pad_box(width, height, size):
    """Where `ImageOps.pad` puts the image inside a `size` square: (x, y, w, h)."""
    ratio = width / height
    if ratio > 1:
        w, h = size, round(height / width * size)
    elif ratio < 1:
        w, h = round(width / height * size), size
    else:
        w, h = size, size
    return round((size - w) / 2), round((size - h) / 2), w, h


def render_svg(svg_path, size):
    """Render to a `size` square (the model draws on the padded square canvas)."""
    with tempfile.TemporaryDirectory() as directory:
        png = Path(directory) / "render.png"
        subprocess.run(
            ["rsvg-convert", "-w", str(size), "-h", str(size), "-b", "#7f7f7f",
             "-o", str(png), str(svg_path)],
            check=True, capture_output=True,
        )
        with Image.open(png) as image:
            return image.convert("RGB")


def crop_to_image(render, original_size):
    x, y, w, h = pad_box(*original_size, render.width)
    return render.crop((x, y, x + w, y + h)).resize(original_size, Image.Resampling.LANCZOS)


def box_mean(a, k):
    """Mean over k × k windows (valid region), via an integral image."""
    s = np.pad(a, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    return (s[k:, k:] - s[:-k, k:] - s[k:, :-k] + s[:-k, :-k]) / (k * k)


def ssim(a, b, k=7):
    """Mean SSIM on greyscale (0–255) with a uniform k × k window."""
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    ma, mb = box_mean(a, k), box_mean(b, k)
    va = box_mean(a * a, k) - ma * ma
    vb = box_mean(b * b, k) - mb * mb
    cov = box_mean(a * b, k) - ma * mb
    s = ((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2))
    return float(s.mean())


def fidelity(render, original):
    a = np.asarray(render, dtype=np.float64)
    b = np.asarray(original, dtype=np.float64)
    grey = lambda x: x @ np.array([0.299, 0.587, 0.114])  # noqa: E731
    return {
        "mae": float(np.abs(a - b).mean()),
        "ssim": ssim(grey(a), grey(b)),
    }


def svg_stats(svg_text):
    root = ElementTree.fromstring(svg_text)
    tags = Counter(element.tag.split("}")[-1] for element in root.iter())
    return {
        "bytes": len(svg_text.encode()),
        "elements": sum(tags.values()),
        "tags": dict(tags.most_common()),
    }


def load_run(directory):
    run = {"name": directory.name, "dir": directory}
    tokens = directory / "tokens.json"
    if tokens.exists():
        run["info"] = json.loads(tokens.read_text())
    raw = directory / "raw.txt"
    run["raw"] = raw.read_text(encoding="utf-8") if raw.exists() else ""
    svg = directory / "output.svg"
    if not svg.exists() and run["raw"]:
        match = re.search(r"<svg\b.*?</svg>", run["raw"], re.DOTALL)
        if match:
            svg = Path(tempfile.mkdtemp()) / "output.svg"
            svg.write_text(match.group(), encoding="utf-8")
    run["svg"] = svg if svg.exists() else None
    return run


def divergence(tokens, reference):
    """Index of the first differing token, or None if one is a prefix of the other."""
    for index, (a, b) in enumerate(zip(tokens, reference)):
        if a != b:
            return index
    return None if len(tokens) == len(reference) else min(len(tokens), len(reference))


def png_data_url(image, max_width=700):
    if image.width > max_width:
        image = image.resize((max_width, round(image.height * max_width / image.width)),
                             Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--reference", help="Run folder name to diff tokens against "
                                            "(default: the first run with tokens.json).")
    parser.add_argument("--tokenizer", type=Path, help="tokenizer.json, to show divergence text.")
    parser.add_argument("--size", type=int, default=1024, help="Render size of the square canvas.")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "renders").mkdir(exist_ok=True)
    original = original_rgb(args.image)
    runs = [load_run(directory) for directory in args.runs]

    decode = None
    if args.tokenizer:
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(args.tokenizer))
        decode = lambda ids: tokenizer.decode(ids, skip_special_tokens=False)  # noqa: E731

    with_tokens = [run for run in runs if "info" in run]
    if args.reference:
        reference = next((run for run in with_tokens if run["name"] == args.reference), None)
        if reference is None:
            parser.error(f"--reference {args.reference}: no run of that name with tokens.json")
    else:
        reference = with_tokens[0] if with_tokens else None

    for run in runs:
        if run["svg"] is not None:
            svg_text = run["svg"].read_text(encoding="utf-8")
            try:
                run["stats"] = svg_stats(svg_text)
                render = render_svg(run["svg"], args.size)
                run["render"] = crop_to_image(render, original.size)
                run["render"].save(args.out / "renders" / f"{run['name']}.png")
                run["fidelity"] = fidelity(run["render"], original)
            except (ElementTree.ParseError, subprocess.CalledProcessError) as error:
                run["error"] = str(error)[:200]
        if reference is not None and "info" in run and run is not reference:
            tokens, ref_tokens = run["info"]["tokens"], reference["info"]["tokens"]
            index = divergence(tokens, ref_tokens)
            run["divergence"] = index
            if index is not None and decode is not None:
                lo = max(0, index - 40)
                run["divergence_context"] = {
                    "before": decode(ref_tokens[lo:index]),
                    "reference": decode(ref_tokens[index:index + 40]),
                    "this": decode(tokens[index:index + 40]),
                }

    lines = [f"# SVG comparison: `{args.image.name}`", ""]
    lines.append(f"Original: {original.width} × {original.height}. Renders use rsvg-convert at "
                 f"{args.size} px on the padded square canvas, cropped back to the image.")
    if reference is not None:
        lines.append(f"Token reference: **{reference['name']}**.")
    lines += ["", "| Run | Engine | Precision | T | Tokens | Stop | tok/s | First divergence | "
                  "SVG elements | SVG KB | MAE ↓ | SSIM ↑ |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for run in runs:
        info = run.get("info", {})
        rate = (info["tokenCount"] / info["generateSeconds"]
                if info.get("generateSeconds") else None)
        if run is reference:
            div = "reference"
        elif "divergence" in run:
            div = "identical" if run["divergence"] is None else str(run["divergence"])
        else:
            div = "—"
        stats = run.get("stats", {})
        fid = run.get("fidelity", {})
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            run["name"], info.get("engine", "—"), info.get("precision", "—"),
            info.get("temperature", "—"), info.get("tokenCount", "—"),
            info.get("stopReason", "—"), f"{rate:.1f}" if rate else "—", div,
            stats.get("elements", "—"),
            f"{stats['bytes'] / 1024:.1f}" if stats else "—",
            f"{fid['mae']:.1f}" if fid else "—", f"{fid['ssim']:.3f}" if fid else "—"))
    for run in runs:
        if "error" in run:
            lines += ["", f"- {run['name']}: render failed: {run['error']}"]
        if run["svg"] is None:
            lines += ["", f"- {run['name']}: no complete SVG"]
    for run in runs:
        context = run.get("divergence_context")
        if context:
            lines += ["", f"### {run['name']}: diverges at token {run['divergence']}", "",
                      "```text", f"…{context['before']}", f"reference → {context['reference']}",
                      f"this run  → {context['this']}", "```"]
    for run in runs:
        if "stats" in run:
            tags = ", ".join(f"{k} {v}" for k, v in list(run["stats"]["tags"].items())[:10])
            lines += ["", f"- **{run['name']}** elements: {tags}"]
    (args.out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    cards = [("Original (frame 0)", png_data_url(original), "")]
    for run in runs:
        if "render" in run:
            fid = run["fidelity"]
            info = run.get("info", {})
            caption = (f"MAE {fid['mae']:.1f} · SSIM {fid['ssim']:.3f} · "
                       f"{run['stats']['elements']} elements")
            if info:
                caption += f" · {info['tokenCount']} tokens"
            cards.append((run["name"], png_data_url(run["render"]), caption))
    figures = "\n".join(
        f'<figure><img src="{src}" alt="{html.escape(title)}"><figcaption><b>{html.escape(title)}'
        f"</b><br>{html.escape(caption)}</figcaption></figure>"
        for title, src, caption in cards)
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>SVG comparison: {html.escape(args.image.name)}</title>
<style>
body {{ font: 14px -apple-system, system-ui, sans-serif; margin: 24px; background: #f4f4f4; color: #222; }}
main {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(420px, 1fr)); gap: 16px; }}
figure {{ margin: 0; background: #fff; padding: 10px; border-radius: 8px; box-shadow: 0 1px 3px #0002; }}
img {{ width: 100%; display: block; image-rendering: auto; }}
figcaption {{ margin-top: 8px; line-height: 1.4; }}
</style></head><body>
<h1>SVG comparison: {html.escape(args.image.name)}</h1>
<main>
{figures}
</main></body></html>
"""
    (args.out / "comparison.html").write_text(page, encoding="utf-8")
    print((args.out / "report.md").read_text())


if __name__ == "__main__":
    main()
