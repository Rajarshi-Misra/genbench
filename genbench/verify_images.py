"""Pixel check: do runs that SHOULD give the same image actually give the same image?

    uv run python -m genbench.verify_images benchmarks/raw/20261206-132*.json

Runs are grouped by (workflow, seed, prompt). Inside a group the only thing that differs is the
setting under test (VRAM budget, loader, ...), so the images ought to match. Each image is
compared with the group's first one:

    identical      every byte of every pixel equal
    max_abs_diff   largest difference in any channel, 0-255
    mean_abs_diff  average difference per channel value
    pct_pixels     % of pixels where any channel differs
    psnr_db        peak signal-to-noise ratio; inf = identical, above ~40 dB = invisible to the eye

Images are read from benchmarks/images/<raw file stem>.png, where run.py copies them.
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from genbench.run import BENCH


def label(meta: dict) -> str:
    b = meta.get("vram_budget") or {}
    if not b:
        return "budget ?"
    if not b.get("dynamic_vram", True):
        return "dynamic VRAM off"
    return f"reserve {b.get('reserve_vram_gb') or 0:g} GB"


def compare(a: np.ndarray, b: np.ndarray) -> dict:
    if a.shape != b.shape:
        return {"identical": False, "error": f"shape {a.shape} vs {b.shape}"}
    d = np.abs(a.astype(np.int16) - b.astype(np.int16))
    mse = float((d.astype(np.float64) ** 2).mean())
    return {
        "identical": bool(d.max() == 0),
        "max_abs_diff": int(d.max()),
        "mean_abs_diff": round(float(d.mean()), 4),
        "pct_pixels": round(100 * float((d.max(axis=-1) > 0).mean()), 5),
        "psnr_db": math.inf if mse == 0 else round(10 * math.log10(255**2 / mse), 2),
    }


def main() -> None:
    groups: dict[tuple, list[tuple[str, Path]]] = defaultdict(list)
    for arg in sys.argv[1:]:
        raw = Path(arg)
        meta = json.loads(raw.read_text())["meta"]
        img = BENCH / "images" / f"{raw.stem}.png"
        if not img.exists():
            print(f"skip {raw.name}: no image at {img}")
            continue
        key = (meta["workflow"], meta["seed"], meta.get("prompt"))
        groups[key].append((f"{raw.stem}  ({label(meta)}, {'cold' if meta['cold'] else 'warm'})",
                            img))

    for (wf, seed, _), items in sorted(groups.items(), key=lambda kv: str(kv[0])):
        print(f"\n== {wf}, seed {seed}: {len(items)} image(s)")
        if len(items) < 2:
            print("   nothing to compare")
            continue
        ref_name, ref_path = items[0]
        ref = np.asarray(Image.open(ref_path).convert("RGB"))
        print(f"   reference: {ref_name}")
        for name, path in items[1:]:
            r = compare(ref, np.asarray(Image.open(path).convert("RGB")))
            print(f"   {name}: {json.dumps(r)}")


if __name__ == "__main__":
    main()
