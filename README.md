# genbench

Controlled benchmarks for local image generation on consumer GPUs, run through ComfyUI.

genbench changes one thing at a time (a model file, a loader flag, a VRAM budget), runs
the same workflow, prompt and seeds, and records per-phase timing and memory for every
run. Every number in a table can be traced back to a raw event log.

First target: an RTX 3050 6 GB laptop GPU with 15 GB of RAM, running FLUX.2 klein 4B.

## Results

**[Swapping FLUX.2 klein's text encoder from BF16 to fp8](write-ups/klein-fp8-text-encoder/README.md)**
(RTX 3050 6 GB, 1024x1024, 4 steps, median total time per image):

| Run | Runs per encoder | BF16 encoder | fp8 encoder | Change |
|---|---|---|---|---|
| Cold | 3 | 31.4 s | 24.8 s | 21% less |
| New prompt | 9 | 22.1 s | 18.7 s | 15% less |
| Warm (same prompt, new seed) | 9 | 12.7 s | 13.0 s | no real change |

Source: `benchmarks/2026-12-15.jsonl`, lines 67-129. To try it, drag
[this workflow](workflows/ui/klein_fp8_text_encoder.json) into ComfyUI.

## What it measures

For each run:

- **Time per phase**, from ComfyUI's own websocket events: model load, text encode,
  sampling (with per-step intervals), VAE decode, save. The clock starts at ComfyUI's
  `execution_start`, so queue time is excluded and reported separately.
- **Memory**, sampled every 100 ms: GPU memory (device-wide, from `nvidia-smi`), ComfyUI's
  RAM, system RAM, swap. Peaks are reported overall and per phase.
- **Validity**: each row carries an `invalid` list. A run that waited in a queue, came
  back from cache, or was meant to be cold but had models loaded is flagged, not silently
  kept. New-prompt rows (named `*-newprompt`) are always flagged "not a warm measurement",
  because they re-encode the text on purpose. That flag is expected, and
  `genbench.report` keeps those rows and lists them as "new prompt".

Run types:

| kind | what it means |
|---|---|
| cold | all models unloaded first (`/free`); weight files may still be in the OS page cache |
| warm | models loaded, same prompt, new seed: text encoding is cached and skipped |
| new prompt | models loaded, different prompt: the text encoder runs again |

## Setup

1. ComfyUI in `~/ComfyUI` with its own venv, plus
   [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) for the GGUF models.
2. Copy the custom node used by the unload variant:
   `cp comfy_nodes/load_encode_unload.py ~/ComfyUI/custom_nodes/`
3. Install genbench: `uv sync` (add `--extra quality` for LPIPS scoring; CPU-only torch).
4. Check the model files; the command prints a download line for anything missing:

   ```bash
   uv run python -m genbench.reproduce --check
   ```

The full reproduce run needs about 29 GB of model files, because it also runs a FLUX.1
schnell reference that the write-up does not cover.

ComfyUI must be **stopped** before any sweep: genbench starts its own server with the
flags under test, and stops it afterwards.

## Usage

```bash
# one variant: 1 cold run, then 3 warm runs (ComfyUI already running)
uv run python -m genbench.run workflows/klein_fp8.json --name klein-fp8 --cold
uv run python -m genbench.run workflows/klein_fp8.json --name klein-fp8 --repeat 3

# the same batch at several launch settings (restarts ComfyUI per level)
uv run python -m genbench.sweep workflows/klein_fp8.json --name klein-fp8 --levels 0 2 nodyn-lowvram

# variants interleaved round by round, so heat and swap drift don't favour one
uv run python -m genbench.compare AKUKUAUAK

# quality: same prompts and seeds per variant, LPIPS against the reference
uv run python -m genbench.quality run
uv run --extra quality python -m genbench.quality score

# results table (Markdown; --csv for a spreadsheet)
uv run python -m genbench.report --since 2026-12-15T18:27 --csv results.csv

# everything in write-up #1, in order (~1.5-2 h on the 3050)
uv run --extra quality python -m genbench.reproduce
```

Sweep levels: a number is `--reserve-vram <GB>` (0 = no flag), `nodyn` is
`--disable-dynamic-vram`, `nodyn-lowvram` adds `--lowvram`, which without dynamic VRAM
also runs the text encoder on the CPU. ComfyUI warns that `--disable-dynamic-vram` will be
removed, so those levels may need the ComfyUI commit recorded in the rows.

## Files

| path | contents |
|---|---|
| `genbench/comfy.py` | submit a workflow, record every websocket event with a timestamp |
| `genbench/monitor.py` | GPU memory, ComfyUI RAM, system RAM and swap every 100 ms |
| `genbench/run.py` | one batch; turns events and samples into a JSONL row |
| `genbench/sweep.py`, `compare.py`, `quality.py` | experiment drivers |
| `genbench/report.py` | JSONL rows to a results table |
| `genbench/recompute.py` | rebuild rows from raw dumps after a change to `run.py` |
| `genbench/reproduce.py` | model file list (sources, sizes, SHA-256) and the full run order |
| `comfy_nodes/` | ComfyUI node: load the text encoder, encode, free it |
| `workflows/` | ComfyUI workflows in API format |
| `write-ups/` | results written up, with images |
| `benchmarks/<date>.jsonl` | one summary row per run |
| `benchmarks/raw/` | every event and memory sample per run |
| `benchmarks/logs/` | ComfyUI's console output per server start |
| `benchmarks/quality/` | LPIPS scores and comparison grids |

## Reading the numbers

- **GPU memory peak** is device-wide, desktop included (~110-130 MiB). With dynamic VRAM
  ComfyUI fills whatever is free, so a peak at the card's ceiling (flagged
  `vram_peak_at_ceiling`) means "used all it was given", not "needs this much".
- **Warm baselines** include the weights ComfyUI kept loaded from the previous run.
- **Cold is model-cold, not disk-cold**: weight files usually stay in the OS page cache,
  so a first run after a reboot can be slower.
- **Text encode time** for the unload variant includes loading the encoder (it loads
  inside the same node); for the other variants loading is a separate, short phase.
- **LPIPS** measures difference from the reference image, not quality: 0 is identical,
  and a different image can be just as good. Look at the grid too.

## Limits

One machine, one GPU, one resolution (1024²) so far. Timings drift with heat and swap,
which is why `compare.py` interleaves variants and reports ranges, not single numbers.

## License

MIT, see [LICENSE](LICENSE). Model weights are not included and keep their own licences.
