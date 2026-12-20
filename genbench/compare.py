"""Interleaved comparison of workflow variants: one fresh ComfyUI per round, rounds in the
order given, so drift (heat, swap, page cache) is spread across variants instead of
favouring one.

    uv run python -m genbench.compare AKUKUAUAK      # the 15 Dec rerun: 3 rounds each

Each round: pre-read the variant's weight files (so every round starts disk-warm alike) ->
start ComfyUI with no VRAM flags -> 1 cold run -> 3 warm runs -> 1 run per prompt in PROMPTS
(named <variant>-newprompt; run.py marks those rows invalid as warm runs, which is expected:
re-encoding is what they measure). Needs ComfyUI stopped; leaves it stopped.
"""
from __future__ import annotations

import argparse
import datetime as dt
import subprocess
import sys
import time
from pathlib import Path

from genbench.monitor import find_comfy_process
from genbench.run import BENCH
from genbench.sweep import run_batch, start_comfy

MODELS = Path.home() / "ComfyUI" / "models"
UNET = MODELS / "diffusion_models" / "flux-2-klein-4b-fp8.safetensors"
# letter -> (workflow, variant name, text encoder file)
VARIANTS = {
    "A": ("workflows/klein_fp8.json", "klein-fp8", "qwen_3_4b"),
    "K": ("workflows/klein_fp8_te_fp8.json", "klein-fp8-te-fp8", "qwen_3_4b_fp8_mixed"),
    "U": ("workflows/klein_fp8_te_fp8_unload.json", "klein-fp8-te-fp8-unload",
          "qwen_3_4b_fp8_mixed"),
}
PROMPTS = [
    "A red vintage bicycle leaning against a blue wall, morning light, film photo.",
    "A bakery window with a sign that reads FRESH BREAD, three loaves on a shelf.",
    "An astronaut reading a newspaper on a park bench, two pigeons at their feet.",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("order", help=f"one letter per round, from {sorted(VARIANTS)}")
    ap.add_argument("--repeat", type=int, default=3, help="warm runs per round")
    a = ap.parse_args()
    if bad := set(a.order) - set(VARIANTS):
        raise SystemExit(f"unknown variant letters {sorted(bad)}")
    if find_comfy_process() is not None:
        raise SystemExit("ComfyUI is running: stop it first (this script starts its own)")

    for v in a.order:
        wf, name, te = VARIANTS[v]
        print(f"##### {v} {dt.datetime.now():%H:%M:%S}", flush=True)
        subprocess.run(["cat", UNET, MODELS / "text_encoders" / f"{te}.safetensors"],
                       stdout=subprocess.DEVNULL, check=True)
        log = BENCH / "logs" / f"{dt.datetime.now():%Y%m%d-%H%M%S}-{name}-level-0.log"
        proc = start_comfy("0", log)
        try:
            rc = [run_batch(Path(wf), name, ["--cold"]),
                  run_batch(Path(wf), name, ["--repeat", str(a.repeat)])]
            rc += [run_batch(Path(wf), f"{name}-newprompt", ["--prompt", p]) for p in PROMPTS]
            print("rc", rc, flush=True)
        finally:
            proc.terminate()
            proc.wait(timeout=30)
        if any(rc):
            sys.exit(f"round {v}: a batch failed, see {log}")
        time.sleep(20)   # let the GPU cool a little between rounds
    print("ALLDONE")


if __name__ == "__main__":
    main()
