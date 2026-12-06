"""Rebuild a summary row from a raw dump, so measurement logic can change without re-running.

    uv run python -m genbench.recompute benchmarks/raw/20261201-161024-klein-fp8-0.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from genbench.comfy import Event, Result, load_workflow
from genbench.monitor import Sample
from genbench.run import ROOT, summarise


def load_raw(path: Path) -> tuple[Result, list[Sample], list[tuple[float, int]], dict]:
    d = json.loads(Path(path).read_text())
    events = [Event(**e) for e in d["events"]]
    start = next((e for e in events if e.type == "execution_start"), None)
    res = Result(prompt_id=start.data.get("prompt_id", "?") if start else "?",
                 t_submit=d["t_submit"], events=events,
                 images=[Path(p) for p in d["images"]], error=d["error"])
    samples = [Sample(**s) for s in d["samples"]]
    readings = [(r["t"], r["vram_mib"]) for r in d.get("vram_readings", [])]
    return res, samples, readings, d["meta"]


def main() -> None:
    for arg in sys.argv[1:]:
        res, samples, readings, meta = load_raw(Path(arg))
        wf = load_workflow(ROOT / "workflows" / meta["workflow"])
        print(f"== {arg}")
        print(json.dumps(summarise(res, samples, readings, meta, wf), indent=1))


if __name__ == "__main__":
    main()
