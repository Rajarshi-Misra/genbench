"""Reproduce write-up #1 with one command.

    uv run python -m genbench.reproduce --check            # model files present? (fast)
    uv run python -m genbench.reproduce --check --hashes   # also SHA-256 (reads ~30 GB)
    uv run --extra quality python -m genbench.reproduce    # everything, ~1.5-2 h on a 3050

Needs ComfyUI in ~/ComfyUI (with ComfyUI-GGUF, and comfy_nodes/load_encode_unload.py copied
into custom_nodes/), stopped: every step starts and stops its own server.
Steps, in order (each writes rows to benchmarks/<date>.jsonl):
  1. klein-fp8 VRAM-budget sweep: dynamic VRAM at 0/1/2/3 GB reserve, old loader, old loader
     with --lowvram (1 cold + 3 warm each)
  2. schnell Q4_K_S reference: dynamic 0 and 2 GB reserve, old loader with --lowvram
  3. text encoder: BF16 / fp8 / fp8 + unload, 3 interleaved rounds each (genbench.compare)
  4. quality: 4 prompts x 2 seeds, BF16 vs fp8 encoder, LPIPS + grid (genbench.quality)
  5. report: the results table (genbench.report)
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import subprocess
import sys
from pathlib import Path

MODELS_DIR = Path.home() / "ComfyUI" / "models"
HF = "https://huggingface.co"
# (path under models/, download URL, size in bytes, sha256 as published by the host)
MODELS = [
    ("diffusion_models/flux-2-klein-4b-fp8.safetensors",
     f"{HF}/black-forest-labs/FLUX.2-klein-4b-fp8/resolve/main/flux-2-klein-4b-fp8.safetensors",
     4070624520, "97ed34fe0567e436200f2faee3939b88f2b5d99f8af2a4dc16532c4245c0ccb6"),
    ("text_encoders/qwen_3_4b.safetensors",
     f"{HF}/Comfy-Org/Flux-2-Klein-4B/resolve/main/split_files/text_encoders/qwen_3_4b.safetensors",
     8044982048, "6c671498573ac2f7a5501502ccce8d2b08ea6ca2f661c458e708f36b36edfc5a"),
    ("text_encoders/qwen_3_4b_fp8_mixed.safetensors",
     f"{HF}/Comfy-Org/Z-Image-Turbo/resolve/main/split_files/text_encoders/"
     "qwen_3_4b_fp8_mixed.safetensors",
     5631994051, "72450b19758172c5a7273cf7de729d1c17e7f434a104a00167624cba94f68f15"),
    ("vae/flux2-vae.safetensors",
     f"{HF}/Comfy-Org/flux2-dev/resolve/main/split_files/vae/flux2-vae.safetensors",
     336213556, None),
    ("unet/flux1-schnell-Q4_K_S.gguf",
     f"{HF}/city96/FLUX.1-schnell-gguf/resolve/main/flux1-schnell-Q4_K_S.gguf",
     6783943712, "4fd16477b3a5296d0cf722c4b92a9fd7f30d09ac7495826e4465d8de9c9fd973"),
    ("clip/clip_l.safetensors",
     f"{HF}/comfyanonymous/flux_text_encoders/resolve/main/clip_l.safetensors",
     246144152, "660c6f5b1abae9dc498ac2d21e1347d2abdb0cf6c0c0c8576cd796491d9a6cdd"),
    ("clip/t5-v1_1-xxl-encoder-Q5_K_M.gguf",
     f"{HF}/city96/t5-v1_1-xxl-encoder-gguf/resolve/main/t5-v1_1-xxl-encoder-Q5_K_M.gguf",
     3386856640, "b51cbb10b1a7aac6dd1c3b62f0ed908bfd06e0b42d2f3577d43e061361f51dae"),
    ("vae/ae.safetensors",
     f"{HF}/Comfy-Org/Lumina_Image_2.0_Repackaged/resolve/main/split_files/vae/ae.safetensors",
     335304388, "afc8e28272cd15db3919bacdb6918ce9c1ed22e96cb12c4d5ed0fba823529e38"),
]

STEPS = [
    ["genbench.sweep", "workflows/klein_fp8.json", "--name", "klein-fp8",
     "--levels", "0", "1", "2", "3", "nodyn", "nodyn-lowvram"],
    ["genbench.sweep", "workflows/schnell_q4ks.json", "--name", "schnell-q4ks",
     "--levels", "0", "2", "nodyn-lowvram"],
    ["genbench.compare", "AKUKUAUAK"],
    ["genbench.quality", "run"],
    ["genbench.quality", "score"],
    ["genbench.report"],
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def check(hashes: bool) -> bool:
    ok = True
    for rel, url, size, digest in MODELS:
        p = MODELS_DIR / rel
        if not p.exists():
            print(f"MISSING  {rel}\n         wget -c -O {p} '{url}'")
            ok = False
        elif p.stat().st_size != size:
            print(f"SIZE     {rel}: {p.stat().st_size} bytes, expected {size}\n         {url}")
            ok = False
        elif hashes and digest and sha256(p) != digest:
            print(f"SHA256   {rel}: does not match {url}")
            ok = False
        else:
            note = "sha256 ok" if hashes and digest else "size ok"
            print(f"ok       {rel} ({note})")
    node = Path.home() / "ComfyUI" / "custom_nodes" / "load_encode_unload.py"
    if not node.exists():
        print(f"MISSING  {node}\n         cp comfy_nodes/load_encode_unload.py {node.parent}/")
        ok = False
    return ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="only check the model files")
    ap.add_argument("--hashes", action="store_true", help="with --check: verify SHA-256 too")
    a = ap.parse_args()
    if not check(a.hashes):
        raise SystemExit("fix the files above first")
    if a.check:
        return
    for step in STEPS:
        print(f"\n### {dt.datetime.now():%H:%M:%S} python -m {' '.join(step)}", flush=True)
        if subprocess.run([sys.executable, "-m", *step]).returncode != 0:
            raise SystemExit(f"step failed: {' '.join(step)}")


if __name__ == "__main__":
    main()
