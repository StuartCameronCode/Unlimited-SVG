# Unlimited-SVG for Apple Silicon (MLX Swift)

A native Swift port of [`baidu/Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG) on
[MLX Swift](https://github.com/ml-explore/mlx-swift), with a command-line tool and a macOS app.

| Folder | What it is |
| --- | --- |
| `Sources/UnlimitedSVGKit` | The model (SAM + CLIP DeepEncoder, projector, DeepSeek-V2 MoE decoder), preprocessing, generation |
| `Sources/unlimited-svg` | `unlimited-svg` CLI |
| `App/` | "Unlimited SVG" macOS app and its Finder service (XcodeGen `project.yml`, generated `.xcodeproj` committed) |
| `scripts/` | `build-app.sh`, `install-app.sh`, `make-dmg.sh` |
| `Tests/` | Unit tests and PyTorch parity tests |

Requirements: an Apple Silicon Mac, macOS 14 or later, and Xcode 16 or later. The default precision needs
about 10 GB of memory; `--precision bfloat16` needs about 7.5 GB but gives worse SVGs (see below).

## Model weights

The code loads the official checkpoint (about 6.7 GB) and converts it while loading. It looks in this order:

1. `$UNLIMITED_SVG_MODEL_DIR`
2. the folder chosen in the app's Settings
3. `~/Library/Application Support/Unlimited SVG/Models/models/baidu/Unlimited-SVG` (where the app and `--download` save it)
4. `~/.cache/unlimited-svg/Unlimited-SVG`
5. the Hugging Face cache (`~/.cache/huggingface/hub/models--baidu--Unlimited-SVG`)

## Building

MLX compiles Metal shaders, so build with `xcodebuild`, not `swift build`:

```bash
cd swift
xcodebuild build -scheme unlimited-svg -destination 'platform=macOS' \
  -derivedDataPath .build/xcode -skipMacroValidation
.build/xcode/Build/Products/Debug/unlimited-svg image.png --download
```

### CLI

```text
unlimited-svg <image>... [-o out.svg | -o folder/] [--model DIR] [--download]
              [--temperature T] [--seed N] [--max-tokens N]
              [--precision float32Vision|float32|bfloat16|decoder8bit|decoder4bit]
              [--raw raw.txt] [--tokens tokens.json] [--quiet]
```

By default each SVG is written beside its image as `<name>.svg` (`<name> 2.svg` and so on if it exists). The
SVG streams to stderr while it's generated.

`--tokens` writes the generated token ids, stop reason and timings as JSON, in the same shape as the PyTorch
reference runner's `tokens.json` (see [Comparing with the PyTorch model](#comparing-with-the-pytorch-model)).

Temperature follows the main README: keep `0` (the default) for diagrams, logos, charts and CAD; try `0.5–0.8`
for photos.

### App

```bash
swift/scripts/install-app.sh   # builds Release, installs to ~/Applications, registers the service
```

- Drop any image (PNG, JPEG, HEIC, TIFF, GIF, BMP, WebP, …) onto the window, paste one (⌘V) or open one (⌘O).
  The original is on the left; the SVG draws itself on the right as it's generated.
- Save (⌘S), copy (⇧⌘C) or show the source. Settings (the gear in the toolbar, or ⌘,) has the temperature
  slider (0 is Precise; Creative uses the last value above 0, 0.6 by default), token limit, precision and
  model folder.
- **Try Again** (↻ in the toolbar, ⌘R) draws a Creative result again with a new random seed and keeps every
  attempt; the status bar shows "Attempt 2 of 2 · seed 482913" and the Queue menu lists them all. Pass the
  seed to the CLI's `--seed` to reproduce one. It's off for a finished Precise result, which is always the
  same, and converts a failed or cancelled one again.
- The toolbar has the precision (Balanced, Full precision, …) and the style. Each image keeps its SVG for every
  precision and temperature you try: switching shows the one already made, or converts the image if there isn't
  one yet, so you can flip between Balanced and Full precision to compare them. One model is loaded at a time,
  so a precision you haven't used yet takes a few seconds to load.
- **Finder:** select images, right-click ▸ **Services ▸ Convert to SVG** (it can also appear at the top
  level of the menu, and in System Settings ▸ Keyboard ▸ Keyboard Shortcuts ▸ Services). The app opens,
  converts each image and saves `<name>.svg` beside it, never overwriting, and sends a notification.
  The service is only registered while the app is in `/Applications` or `~/Applications`. If it doesn't
  appear, run `/System/Library/CoreServices/pbs -update` or log out and back in.
- The app isn't sandboxed (it writes beside your files) and is signed to run locally.

To share a test build, `scripts/make-dmg.sh` creates `build/Unlimited-SVG-<version>.dmg`. It contains the app,
an Applications shortcut to drag it onto, and a read-me. The app is ad-hoc signed and not notarised, so on
another Mac, open it the first time with Control-click ▸ Open. If macOS says it's damaged, run
`xattr -dr com.apple.quarantine "/Applications/Unlimited SVG.app"`.

To change the project, edit `App/project.yml` and run `xcodegen generate` in `App/`.

## Tests

```bash
cd swift
xcodebuild test -scheme UnlimitedSVG-Package -destination 'platform=macOS' \
  -derivedDataPath .build/xcode -skipMacroValidation
xcodebuild test -project App/UnlimitedSVG.xcodeproj -scheme UnlimitedSVG -destination 'platform=macOS' \
  -derivedDataPath .build/app -skipMacroValidation
```

Parity tests (`ParityTests`) run when the checkpoint is found (`UNLIMITED_SVG_MODEL_DIR` or
`~/.cache/unlimited-svg/Unlimited-SVG`) and are skipped otherwise. They compare against
`Tests/UnlimitedSVGKitTests/Fixtures/*.json`. Full-tensor comparisons also run when
`UNLIMITED_SVG_GOLDEN_DIR` (or `~/.cache/unlimited-svg/golden`) holds the reference `.safetensors`.

To regenerate the fixtures with the official PyTorch code on CPU:

```bash
uv venv ~/.cache/unlimited-svg/ref-venv --python 3.12
uv pip install --python ~/.cache/unlimited-svg/ref-venv/bin/python torch==2.6.0 torchvision==0.21.0 \
  transformers==4.46.3 tokenizers==0.20.3 safetensors pillow einops addict easydict accelerate matplotlib
~/.cache/unlimited-svg/ref-venv/bin/python tools/reference/dump_reference.py \
  --model ~/.cache/unlimited-svg/Unlimited-SVG --out ~/.cache/unlimited-svg/golden
```

## How the port matches the reference

- **Preprocessing** reproduces the README's Pillow pipeline exactly: EXIF orientation, alpha composited on
  white with Pillow's rounding, `ImageOps.pad` to 2048 × 2048 with grey 127, and Pillow's fixed-point
  BICUBIC resize. Pixels match Pillow bit for bit on the test images.
- **Position tables** for SAM (64 → 128 grid), CLIP (16 → 32) and SAM's global relative positions
  (127 → 255) are resized at load time with PyTorch's antialiased bicubic and linear interpolation.
- **SAM's global attention** runs over 16,384 tokens. The relative-position bias is built in
  1,024-row chunks, so the full 12 × 16384² bias is never materialised.
- In float32, the SAM, CLIP and projector outputs are within about 1e-5 relative error of PyTorch, the
  prefill top-10 and first 64 greedy tokens match exactly, and a complete 1,823-token logo SVG is
  byte-identical to the PyTorch output. So is a 5,427-token SVG of a 498 × 280 animated cartoon GIF
  (frame 0), checked with the tools below.

### Precision

The vision encoder is sensitive to precision. In bfloat16, its features drift enough that long outputs
diverge: on `assets/logo.png`, an all-bfloat16 run changes a colour within the first 100 tokens, then
degrades into 11,285 tokens of overdrawn paths that lose the "ERNIE" wordmark. The default,
`float32Vision`, keeps the vision encoder in float32 and the decoder in bfloat16. It reproduces the
reference drawing (1,836 tokens against the reference's 1,823) at bfloat16 decoding speed.

The bfloat16 decoder still changes the drawing on busier images. On a 498 × 280 cartoon (a dog at a table
in a burning room), `float32Vision` departs from the reference at token 55 (the first gradient colour)
and ends with stray dashed strokes and a missing window frame (SSIM against the original 0.37, against
0.44 for the reference). All-bfloat16 loops until the 30,000-token limit without closing the SVG. The
official model run in bfloat16 on CUDA also changes that first colour, so an early difference in bfloat16
is expected; when a drawing looks wrong, try `float32` ("Full precision" in the app's toolbar).

| `--precision` | Vision | Decoder | Logo result | Speed (M4 Pro) | Peak memory |
| --- | --- | --- | --- | --- | --- |
| `float32Vision` (default) | float32 | bfloat16 | matches reference | ~155 tok/s | ~10 GB |
| `float32` | float32 | float32 | identical to reference | ~78 tok/s | ~15 GB |
| `bfloat16` | bfloat16 | bfloat16 | degraded | ~130 tok/s | ~7.5 GB |
| `decoder8bit`, `decoder4bit` | float32 | quantised | not measured | — | less |

Encoding an image takes about 2 s in a Release build.

### Comparing with the PyTorch model

`tools/reference/run_reference.py` converts an image with the official PyTorch code on CPU or MPS (the
README's `infer()` needs CUDA), and `tools/compare/compare_runs.py` compares runs: where their tokens first
differ, each SVG rendered with `rsvg-convert` (Homebrew `librsvg`), and how close each render is to the
original (mean absolute error and SSIM), in `report.md` and a side-by-side `comparison.html`.

```bash
PY=~/.cache/unlimited-svg/ref-venv/bin/python   # the venv from "Tests" below
MODEL=~/.cache/unlimited-svg/Unlimited-SVG
$PY tools/reference/run_reference.py image.png --model $MODEL --out runs/pytorch-fp32   # ~10 tok/s on CPU
# the CLI built as in "Building", with -configuration Release
swift/.build/xcode/Build/Products/Release/unlimited-svg image.png --precision float32 -q \
  -o runs/swift-fp32/output.svg --raw runs/swift-fp32/raw.txt --tokens runs/swift-fp32/tokens.json
$PY tools/compare/compare_runs.py image.png runs/pytorch-fp32 runs/swift-fp32 --out comparison \
  --tokenizer $MODEL/tokenizer.json
```

`run_reference.py --device mps --dtype bfloat16` is the closest local stand-in for the README's CUDA
bfloat16 run.

### Known model limitation

Small details inside other shapes can be dropped. On `assets/logo.png`, the white "du" inside the blue paw
never appears: the official PyTorch model outputs the paw as one solid outline, both greedily and when
sampled, and this port reproduces that exactly. It is how the model behaves, not a conversion error.
