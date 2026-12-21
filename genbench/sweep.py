"""VRAM-budget sweep: restart ComfyUI once per budget level and run the same batch at each.

    uv run python -m genbench.sweep workflows/klein_fp8.json --name klein-fp8
    uv run python -m genbench.sweep workflows/klein_fp8.json --name klein-fp8 --levels 0 2 --dry-run

For each level it: stops whatever ComfyUI is on the port -> starts a fresh one with that level's
flags -> waits until it answers -> runs `genbench.run --cold` once, then `--repeat N` warm.
The rows land in benchmarks/<date>.jsonl like any other run; each one carries its level in
meta.vram_budget, so they can be grouped afterwards.

Levels: a number = `--reserve-vram <GB>` (0 = no flag), `nodyn` = `--disable-dynamic-vram`,
`nodyn-lowvram` = `--disable-dynamic-vram --lowvram` (this also runs the text encoder on the CPU).
Every "cold" run here is model-cold but disk-warm: the weight files stay in the OS page cache.

It KILLS the ComfyUI already running on the port, and leaves the last level's server stopped.
ComfyUI's output for each level goes to benchmarks/logs/, which is where OOMs and fallbacks show.
"""
from __future__ import annotations

import argparse
import datetime as dt
import subprocess
import sys
import time
from pathlib import Path

from genbench.comfy import Comfy
from genbench.monitor import find_comfy_process
from genbench.run import BENCH, ROOT

COMFY_DIR = Path.home() / "ComfyUI"
PORT = 8188


def flags_for(level: str) -> list[str]:
    if level == "nodyn":
        return ["--disable-dynamic-vram"]
    if level == "nodyn-lowvram":   # without dynamic VRAM, --lowvram = text encoder on CPU
        return ["--disable-dynamic-vram", "--lowvram"]
    gb = float(level)
    return [] if gb == 0 else ["--reserve-vram", f"{gb:g}"]


def stop_comfy(timeout_s: float = 30) -> None:
    p = find_comfy_process(PORT)
    if p is None:
        return
    print(f"  stopping ComfyUI pid {p.pid}")
    p.terminate()
    try:
        p.wait(timeout=timeout_s)
    except Exception:          # psutil.TimeoutExpired: it ignored SIGTERM
        p.kill()
        p.wait(timeout=10)


def start_comfy(level: str, log_path: Path, timeout_s: float = 180) -> subprocess.Popen:
    cmd = [str(COMFY_DIR / "venv" / "bin" / "python"), "main.py", "--port", str(PORT),
           *flags_for(level)]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = log_path.open("w")
    proc = subprocess.Popen(cmd, cwd=COMFY_DIR, stdout=log, stderr=subprocess.STDOUT)
    print(f"  started: {' '.join(cmd[1:])}  (log: {log_path.relative_to(ROOT)})")
    comfy, t0 = Comfy(), time.perf_counter()
    while not comfy.is_up():
        if proc.poll() is not None:
            raise RuntimeError(f"ComfyUI exited with code {proc.returncode}; see {log_path}")
        if time.perf_counter() - t0 > timeout_s:
            proc.terminate()
            raise RuntimeError(f"ComfyUI did not answer within {timeout_s} s; see {log_path}")
        time.sleep(1)
    print(f"  up after {time.perf_counter() - t0:.0f} s")
    return proc


def run_batch(workflow: Path, name: str, extra: list[str]) -> int:
    cmd = [sys.executable, "-m", "genbench.run", str(workflow), "--name", name, *extra]
    print(f"  $ {' '.join(cmd[2:])}")
    return subprocess.run(cmd, cwd=ROOT).returncode


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("workflow", type=Path)
    ap.add_argument("--name", required=True, help="variant name, e.g. klein-fp8")
    ap.add_argument("--levels", nargs="+", default=["0", "1", "2", "3", "nodyn"])
    ap.add_argument("--repeat", type=int, default=3, help="warm repeats per level")
    ap.add_argument("--dry-run", action="store_true", help="print the plan, touch nothing")
    a = ap.parse_args()

    for lv in a.levels:
        flags_for(lv)          # fail now on a typo, not halfway through the sweep
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    print(f"sweep {a.name}: levels {a.levels}, 1 cold + {a.repeat} warm each")
    if a.dry_run:
        for lv in a.levels:
            print(f"  level {lv}: main.py --port {PORT} {' '.join(flags_for(lv))}")
        return

    failed = []
    for lv in a.levels:
        print(f"\n== level {lv}")
        stop_comfy()
        proc = start_comfy(lv, BENCH / "logs" / f"{stamp}-{a.name}-level-{lv}.log")
        try:
            # A non-zero exit (e.g. OOM at a tight budget) is a result, not a reason to stop.
            if run_batch(a.workflow, a.name, ["--cold"]) != 0:
                failed.append(f"{lv} cold")
            if run_batch(a.workflow, a.name, ["--repeat", str(a.repeat)]) != 0:
                failed.append(f"{lv} warm")
        finally:
            proc.terminate()
            proc.wait(timeout=30)

    print(f"\nsweep done. Failed batches: {failed or 'none'}. ComfyUI is stopped; restart it with "
          "~/ComfyUI/run.sh when you need it.")


if __name__ == "__main__":
    main()
