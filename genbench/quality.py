"""Quality check: same prompts and seeds through each variant, scored against a reference.

    uv run python -m genbench.quality run              # generate (needs ComfyUI stopped)
    uv run --extra quality python -m genbench.quality score   # LPIPS + grid (CPU only)

`run` starts a fresh ComfyUI per variant and renders every prompt in PROMPTS at SEEDS
(1042, 1043: run.py's warm seed range). Rows are named <variant>-quality; they land in
benchmarks/<date>.jsonl like any run, and their timing is not meant to be read (the first
image of each prompt re-encodes, so run.py marks it invalid as a warm run).

`score` pairs images by (prompt, seed) using the raw dumps, computes LPIPS (AlexNet, the
library default) of each variant against REFERENCE, and writes:
    benchmarks/quality/<date>-lpips.csv   one row per image pair
    benchmarks/quality/<date>-grid.png    rows = prompt x seed, columns = variants
LPIPS: 0 = identical; lower = perceptually closer. It measures difference from the
reference, not quality: a different image can be just as good.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import statistics
from pathlib import Path

from genbench.run import BENCH

# letter -> (workflow, variant name). The reference must be first.
VARIANTS = {
    "A": ("workflows/klein_fp8.json", "klein-fp8"),
    "K": ("workflows/klein_fp8_te_fp8.json", "klein-fp8-te-fp8"),
}
REFERENCE = "klein-fp8"   # BF16 text encoder
PROMPTS = [
    None,   # the prompt saved in the workflow (the angry party hedgehog)
    "A bakery window with a sign that reads FRESH BREAD, three loaves on a shelf.",
    "An astronaut reading a newspaper on a park bench, two pigeons at their feet.",
    "Close-up portrait of an elderly fisherman with a grey beard, weathered skin and a wool "
    "cap, overcast harbour behind him, 85mm photo.",
]
N_SEEDS = 2   # run.py --repeat 2 -> seeds 1042, 1043


def run(letters: str) -> None:
    from genbench.monitor import find_comfy_process
    from genbench.sweep import run_batch, start_comfy

    if find_comfy_process() is not None:
        raise SystemExit("ComfyUI is running: stop it first (this script starts its own)")
    for v in letters:
        wf, name = VARIANTS[v]
        print(f"##### {v} {name}", flush=True)
        log = BENCH / "logs" / f"{dt.datetime.now():%Y%m%d-%H%M%S}-{name}-quality.log"
        proc = start_comfy("0", log)
        try:
            for p in PROMPTS:
                extra = ["--repeat", str(N_SEEDS)] + (["--prompt", p] if p else [])
                if run_batch(Path(wf), f"{name}-quality", extra) != 0:
                    raise SystemExit(f"{name}: batch failed, see {log}")
        finally:
            proc.terminate()
            proc.wait(timeout=30)


def collect(since: str) -> dict[tuple[str, str, int], Path]:
    """(variant, prompt, seed) -> image, from raw dumps named *-quality-* since `since`.
    A later image for the same key replaces an earlier one (the latest batch wins)."""
    out = {}
    for f in sorted((BENCH / "raw").glob("*-quality-*.json")):
        if f.name[:15] < since:
            continue
        r = json.loads(f.read_text())
        m = r["meta"]
        img = BENCH / "images" / (f.stem + ".png")
        if r["error"] or not img.exists():
            continue
        out[(m["name"].removesuffix("-quality"), m["prompt"] or "(workflow prompt)",
             m["seed"])] = img
    return out


def score(since: str) -> None:
    import lpips
    import numpy as np
    import torch
    from PIL import Image

    imgs = collect(since)
    names = [n for _, n in VARIANTS.values()]
    keys = sorted({(p, s) for (_, p, s) in imgs})
    missing = [(n, p, s) for (p, s) in keys for n in names if (n, p, s) not in imgs]
    if missing:
        raise SystemExit(f"missing images: {missing}")

    def tensor(path: Path) -> torch.Tensor:
        a = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 127.5 - 1
        return torch.from_numpy(a).permute(2, 0, 1)[None]

    # lpips ships its linear-layer weights in the pre-1.6 torch format, which torch >= 2.6
    # refuses under weights_only=True. The file comes inside the installed lpips package
    # (whose code we already run), so load it ourselves with weights_only=False.
    metric = lpips.LPIPS(net="alex", pretrained=False, verbose=False)
    weights = Path(lpips.__file__).parent / "weights" / "v0.1" / "alex.pth"
    metric.load_state_dict(torch.load(weights, map_location="cpu", weights_only=False),
                           strict=False)
    metric.eval()
    out_dir = BENCH / "quality"
    out_dir.mkdir(exist_ok=True)
    stamp = dt.date.today()
    rows = []
    with torch.no_grad():
        for p, s in keys:
            ref = tensor(imgs[(REFERENCE, p, s)])
            for n in names:
                if n == REFERENCE:
                    continue
                d = metric(ref, tensor(imgs[(n, p, s)])).item()
                rows.append({"variant": n, "reference": REFERENCE, "prompt": p, "seed": s,
                             "lpips": round(d, 4), "image": imgs[(n, p, s)].name,
                             "reference_image": imgs[(REFERENCE, p, s)].name})
    with (out_dir / f"{stamp}-lpips.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for n in names[1:]:
        v = [r["lpips"] for r in rows if r["variant"] == n]
        print(f"{n} vs {REFERENCE}: LPIPS median {statistics.median(v):.3f}, "
              f"range {min(v):.3f}-{max(v):.3f}, n={len(v)}")

    tile = 384
    grid = Image.new("RGB", (tile * len(names), tile * len(keys)), "white")
    for i, (p, s) in enumerate(keys):
        for j, n in enumerate(names):
            grid.paste(Image.open(imgs[(n, p, s)]).convert("RGB").resize((tile, tile)),
                       (j * tile, i * tile))
    grid.save(out_dir / f"{stamp}-grid.png")
    print(f"wrote {out_dir / f'{stamp}-lpips.csv'} and {out_dir / f'{stamp}-grid.png'} "
          f"(columns: {', '.join(names)})")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--variants", default="".join(VARIANTS))
    s = sub.add_parser("score")
    s.add_argument("--since", default=f"{dt.date.today():%Y%m%d}",
                   help="only raw dumps from this stamp on, e.g. 20261220 or 20261220-1400")
    a = ap.parse_args()
    run(a.variants) if a.cmd == "run" else score(a.since)


if __name__ == "__main__":
    main()
