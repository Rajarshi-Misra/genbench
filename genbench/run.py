"""Run one benchmark variant and append a row to benchmarks/<date>.jsonl.

    uv run python -m genbench.run workflows/klein_fp8.json --name klein-fp8 --cold
    uv run python -m genbench.run workflows/klein_fp8.json --name klein-fp8 --repeat 3

Repeat i uses seed --seed + i (cold: 42, 43, ...; warm: 1042, 1043, ...), so warm repeats really re-run the sampler and the
VAE decode, and every variant gets the same seed list for side-by-side quality comparison.

Every run also saves the raw events + memory samples to benchmarks/raw/, so a row can be
recomputed later if the measurement logic in `summarise` changes.

PLUMBING (done): CLI, server checks, the run loop, raw dumps, the JSONL append.
MEASUREMENT LOGIC: designed by you (2 Dec review answers), written by Claude 6 Dec. Recompute
rows from old raw dumps with `python -m genbench.recompute benchmarks/raw/<file>.json`.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import platform
import shutil
import subprocess
from pathlib import Path

from genbench.comfy import Comfy, Event, Result, load_workflow, set_input
from genbench.monitor import Monitor, Sample, wait_vram_settled

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "benchmarks"


# --- measurement logic (design: his answers to the 2 Dec review, 6 Dec; syntax: Claude) ---------
# Every node keeps its own row (nothing is thrown away), and each class_type also maps to a phase
# so variants with different node ids / loader types line up in one table. Unknown class types
# land in "other" and are listed in the row, so the map can be extended instead of silently lying.
PHASE_OF = {
    "UNETLoader": "load", "UnetLoaderGGUF": "load", "CLIPLoader": "load", "DualCLIPLoader": "load",
    "CLIPLoaderGGUF": "load", "DualCLIPLoaderGGUF": "load", "VAELoader": "load", "CheckpointLoaderSimple": "load",
    "CLIPTextEncode": "text_encode", "LoadEncodeUnload": "text_encode",  # latter includes its load
    "SamplerCustomAdvanced": "sample", "KSampler": "sample", "KSamplerAdvanced": "sample",
    "VAEDecode": "decode", "VAEDecodeTiled": "decode",
    "SaveImage": "save",
}
SETUP = {"PrimitiveInt", "PrimitiveStringMultiline", "RandomNoise", "KSamplerSelect",
         "EmptyFlux2LatentImage", "CFGGuider", "ConditioningZeroOut", "Flux2Scheduler",
         "EmptySD3LatentImage", "BasicScheduler"}


def phase_of(class_type: str) -> str:
    return PHASE_OF.get(class_type) or ("setup" if class_type in SETUP else "other")


@dataclasses.dataclass
class Span:
    node: str
    class_type: str
    phase: str
    t0: float
    t1: float


def _first(res: Result, kind: str) -> Event | None:
    return next((e for e in res.events if e.type == kind), None)


def node_spans(res: Result, wf: dict) -> list[Span]:
    """One span per executed node: from its `executing` event to the next node's `executing`.
    The last node ends at `execution_success` (or the error event), NOT at `executing node=None`,
    which ComfyUI sends only after saving history (+0.35 s on 1 Dec)."""
    done = _first(res, "execution_success") or _first(res, "execution_error") \
        or _first(res, "execution_interrupted")
    starts = [e for e in res.events if e.type == "executing" and e.data.get("node") is not None]
    if done is None or not starts:
        return []
    ends = [e.t for e in starts[1:]] + [done.t]
    out = []
    for e, t1 in zip(starts, ends):
        node = e.data["node"]
        ct = wf.get(node, {}).get("class_type", "?")
        out.append(Span(node, ct, phase_of(ct), e.t, t1))
    return out


def phases(res: Result, wf: dict) -> dict:
    """Timing, in seconds. Clock starts at `execution_start` (decided 5 Dec), not at t_submit;
    queue_wait_s = the gap, and should be ~0 now that main() refuses to run on a busy ComfyUI."""
    start, done = _first(res, "execution_start"), _first(res, "execution_success")
    if start is None or done is None:
        return {"error": "no execution_start / execution_success event"}
    spans = node_spans(res, wf)

    per_phase: dict[str, float] = {}
    for sp in spans:
        per_phase[sp.phase] = round(per_phase.get(sp.phase, 0) + sp.t1 - sp.t0, 3)

    # Sampler intervals, raw and uninterpreted: [start -> progress 1, progress 1 -> 2, ...,
    # last progress -> sampler end]. Which interval is "step k" is an OPEN question (1 Dec trace:
    # 0.12, 3.49, 2.90, 3.08, 2.18 s); test with steps=1 before labelling them.
    sampler_intervals: list[float] = []
    sampler_steps, progress_seen = None, 0
    for sp in spans:
        if sp.phase != "sample":
            continue
        ticks = [e.t for e in res.events if e.type == "progress" and e.data.get("node") == sp.node]
        edges = [sp.t0] + ticks + [sp.t1]
        sampler_intervals = [round(b - a, 3) for a, b in zip(edges, edges[1:])]
        progress = [e for e in res.events if e.type == "progress" and e.data.get("node") == sp.node]
        sampler_steps = max((e.data.get("max", 0) for e in progress), default=None)
        progress_seen = len({e.data.get("value") for e in progress})

    cached_ev = _first(res, "execution_cached")
    cached = cached_ev.data.get("nodes", []) if cached_ev else []
    cached_types = sorted({wf.get(n, {}).get("class_type", "?") for n in cached})
    return {
        "queue_wait_s": round(start.t - res.t_submit, 3),
        "total_s": round(done.t - start.t, 3),
        "per_phase_s": per_phase,
        "per_node_s": [{"node": sp.node, "class_type": sp.class_type, "phase": sp.phase,
                        "s": round(sp.t1 - sp.t0, 3)} for sp in spans],
        "sampler_intervals_s": sampler_intervals,
        "sampler_steps": sampler_steps,
        "progress_events_seen": progress_seen,
        "cached_class_types": cached_types,
        "cached_phases": sorted({phase_of(ct) for ct in cached_types}),
        "unmapped_class_types": sorted({sp.class_type for sp in spans if sp.phase == "other"}),
    }


def memory(samples: list[Sample], vram_readings: list[tuple[float, int]], res: Result,
           wf: dict) -> dict:
    """Peaks over our own execution window and per phase, in MiB.

    Baseline = the last VRAM reading BEFORE execution_start (desktop + CUDA context + whatever
    ComfyUI still holds); peaks are also reported above it. Swap is tracked from the last sample
    before the run, so growth during the run is visible. Phases shorter than the ~100 ms reading
    interval get None, not a guess."""
    start, done = _first(res, "execution_start"), _first(res, "execution_success")
    if start is None or done is None:
        return {"error": "no execution_start / execution_success event"}
    t0, t1 = start.t, done.t
    # Raw dumps from before 6 Dec have no vram_readings; fall back to the samples' copy.
    vr = vram_readings or [(s.t, s.vram_mib) for s in samples if s.vram_mib is not None]

    before = [v for t, v in vr if t < t0]
    baseline = before[-1] if before else (vr[0][1] if vr else None)
    run_v = [v for t, v in vr if t0 <= t <= t1]
    run_s = [s for s in samples if t0 <= s.t <= t1]
    pre_s = [s for s in samples if s.t < t0]
    swap0 = pre_s[-1].swap_used_mib if pre_s else (run_s[0].swap_used_mib if run_s else None)

    def mx(xs):
        xs = [x for x in xs if x is not None]
        return round(max(xs), 1) if xs else None

    peak_v = mx(run_v)
    out = {
        "vram_baseline_mib": baseline,
        "vram_peak_mib": peak_v,
        "vram_peak_above_baseline_mib": (peak_v - baseline) if peak_v is not None
        and baseline is not None else None,
        "comfy_rss_peak_mib": mx(s.comfy_rss_mib for s in run_s),
        "sys_used_peak_mib": mx(s.sys_used_mib for s in run_s),
        "swap_at_start_mib": round(swap0, 1) if swap0 is not None else None,
        "swap_peak_mib": mx(s.swap_used_mib for s in run_s),
        "n_vram_readings_in_run": len(run_v),
        "per_phase": {},
    }
    for sp in node_spans(res, wf):
        v = mx(v for t, v in vr if sp.t0 <= t <= sp.t1)
        ss = [s for s in samples if sp.t0 <= s.t <= sp.t1]
        cur = out["per_phase"].setdefault(sp.phase, {"vram_peak_mib": None, "comfy_rss_peak_mib": None,
                                                     "swap_peak_mib": None})
        cur["vram_peak_mib"] = mx([cur["vram_peak_mib"], v])
        cur["comfy_rss_peak_mib"] = mx([cur["comfy_rss_peak_mib"]] + [s.comfy_rss_mib for s in ss])
        cur["swap_peak_mib"] = mx([cur["swap_peak_mib"]] + [s.swap_used_mib for s in ss])
    return out


def vram_budget(stats: dict) -> dict:
    """The VRAM setting a run was made under, so rows can be grouped by budget (speed vs VRAM).
    ComfyUI's vram_total is the card minus the driver's reserve (5804 of 6144 MiB here);
    --reserve-vram GB is taken off that on top; dynamic VRAM is on unless disabled."""
    argv = stats["system"].get("argv") or []
    dev = stats["devices"][0] if stats.get("devices") else {}
    reserve = None
    if "--reserve-vram" in argv:
        reserve = float(argv[argv.index("--reserve-vram") + 1])
    total = round(dev["vram_total"] / 2**20) if "vram_total" in dev else None
    return {"comfy_vram_total_mib": total, "reserve_vram_gb": reserve,
            "dynamic_vram": "--disable-dynamic-vram" not in argv}


CEILING_MARGIN_MIB = 64


def summarise(res: Result, samples: list[Sample], vram_readings: list[tuple[float, int]],
              meta: dict, wf: dict) -> dict:
    """One JSONL row. `invalid` lists every reason not to trust it; an empty list = usable."""
    ph = phases(res, wf)
    mem = memory(samples, vram_readings, res, wf)
    invalid: list[str] = []    # reasons NOT to trust the row's numbers
    warnings: list[str] = []   # the numbers hold, but read one column with care
    if "error" in ph:
        invalid.append(ph["error"])
    else:
        if ph["queue_wait_s"] > 1.0:
            invalid.append(f"queued {ph['queue_wait_s']} s behind other prompts")
        if "sample" in ph["cached_phases"]:
            invalid.append("sampler was cached: nothing was generated")
        if meta.get("cold") and {"load", "text_encode"} & set(ph["cached_phases"]):
            invalid.append("cold run, but loaders/text encoder were cached (free() not applied)")
        if ph["unmapped_class_types"]:
            invalid.append(f"unmapped class types {ph['unmapped_class_types']}: extend PHASE_OF")
        if not meta.get("cold") and "text_encode" in ph["per_phase_s"]:
            invalid.append("warm run re-ran the text encoder (its cached output was dropped): "
                           "not a warm measurement")
        # Not invalid: totals are still right, but adjacent steps are merged in the intervals.
        if ph["sampler_steps"] and ph["progress_events_seen"] < ph["sampler_steps"]:
            warnings.append(f"only {ph['progress_events_seen']} of {ph['sampler_steps']} progress "
                            "events arrived: sampler_intervals_s merges steps")
    # Peak VRAM is kept, but under dynamic VRAM ComfyUI fills whatever is free, so a peak at the
    # card's ceiling means "used everything it was given", not "needs this much".
    total = (meta.get("vram_budget") or {}).get("comfy_vram_total_mib")
    peak = mem.get("vram_peak_mib")
    if total and peak is not None:
        mem["vram_peak_at_ceiling"] = peak >= total - CEILING_MARGIN_MIB
    return {"meta": meta, "invalid": invalid, "warnings": warnings, "timing": ph, "memory": mem,
            "images": [str(p) for p in res.images]}


# --- version capture --------------------------------------------------------------------------
COMFY_DIR = Path.home() / "ComfyUI"
MODEL_EXT = (".safetensors", ".gguf", ".ckpt", ".pt", ".pth", ".bin")


def _git(path: Path) -> str | None:
    """Short commit of the repo at `path`, with -dirty if it has uncommitted changes."""
    if not (path / ".git").exists():
        return None
    try:
        head = subprocess.run(["git", "-C", str(path), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(path), "status", "--porcelain",
                                "--untracked-files=no"], capture_output=True, text=True).stdout
        return head + ("-dirty" if dirty.strip() else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def model_files(wf: dict) -> dict[str, int | None]:
    """Every model file the workflow's nodes name -> its size in bytes (None = not found).
    Size is cheap and catches a swapped file; reproduce.py --check --hashes does SHA-256."""
    out: dict[str, int | None] = {}
    for node in wf.values():
        for v in node.get("inputs", {}).values():
            if isinstance(v, str) and v.endswith(MODEL_EXT):
                hits = list((COMFY_DIR / "models").glob(f"*/{v}"))
                out[v] = hits[0].stat().st_size if hits else None
    return out


def environment(wf: dict) -> dict:
    """What a reader needs to tell whether their setup matches this row's."""
    try:
        driver = subprocess.run(["nvidia-smi", "--query-gpu=driver_version",
                                 "--format=csv,noheader"], capture_output=True, text=True,
                                check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        driver = None
    cpu = next((line.split(":", 1)[1].strip() for line in
                Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), platform.processor() or None)
    import psutil
    nodes_dir = COMFY_DIR / "custom_nodes"
    return {
        "genbench_commit": _git(ROOT),
        "comfy_commit": _git(COMFY_DIR),
        "custom_nodes": {d.name: _git(d) for d in sorted(nodes_dir.iterdir())
                         if (d / ".git").exists()},
        "custom_node_files": sorted(f.name for f in nodes_dir.glob("*.py")),
        "nvidia_driver": driver,
        "cpu": cpu,
        "ram_total_mib": round(psutil.virtual_memory().total / 2**20),
        "kernel": platform.release(),
        "python": platform.python_version(),
        "model_files": model_files(wf),
    }


# --- plumbing ---------------------------------------------------------------------------------
def dump_raw(path: Path, res: Result, samples: list[Sample], meta: dict,
             vram_readings: list[tuple[float, int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "meta": meta,
        "t_submit": res.t_submit,
        "error": res.error,
        "images": [str(p) for p in res.images],
        "events": [dataclasses.asdict(e) for e in res.events],
        "samples": [dataclasses.asdict(s) for s in samples],
        "vram_readings": [{"t": t, "vram_mib": v} for t, v in vram_readings],
    }, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("workflow", type=Path)
    ap.add_argument("--name", required=True, help="variant name, e.g. klein-fp8")
    ap.add_argument("--prompt", help="overrides the workflow's prompt")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--cold", action="store_true", help="unload all models before each run")
    ap.add_argument("--raw-only", action="store_true", help="skip summarise(); just dump raw data")
    a = ap.parse_args()

    comfy = Comfy()
    if not comfy.is_up():
        raise SystemExit("ComfyUI is not running: start it with ~/ComfyUI/run.sh")
    stats = comfy.system_stats()

    wf = load_workflow(a.workflow)
    if a.prompt:
        set_input(wf, "PrimitiveStringMultiline", "value", a.prompt)

    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    env = environment(wf)              # once per batch: none of it changes between repeats
    for i in range(a.repeat):
        running, pending = comfy.queue_size()      # checked before EVERY repeat: a browser click
        if running or pending:                     # mid-batch would share the GPU with our run
            raise SystemExit(f"ComfyUI is busy ({running} running, {pending} pending). "
                             "Wait or clear the queue, then re-run.")
        # Warm batches use a separate seed range (1042, 1043, ...) so their first repeat can't match
        # the cold run just before it (6 Dec: warm repeat 0 = seed 42 = cold seed -> fully cached).
        seed = a.seed + i + (0 if a.cold else 1000)  # new noise each repeat, otherwise ComfyUI
        set_input(wf, "RandomNoise", "noise_seed", seed)   # returns every node from cache
        if a.cold:
            comfy.free()
            v0, v1, waited = wait_vram_settled()   # free() is applied between prompts, not at once
            print(f"free(): VRAM {v0} -> {v1} MiB, settled after {waited:.1f} s")
        meta = {"name": a.name, "workflow": a.workflow.name, "seed": seed, "cold": a.cold,
                "prompt": a.prompt,  # None = the prompt saved in the workflow
                "run_index": i, "started": dt.datetime.now().isoformat(timespec="seconds"),
                "comfy_argv": stats["system"].get("argv"),
                "comfy_version": stats["system"].get("comfyui_version"),
                "torch": stats["system"].get("pytorch_version"),
                "device": stats["devices"][0]["name"] if stats.get("devices") else None,
                "vram_budget": vram_budget(stats), "environment": env}
        with Monitor(interval_ms=100) as mon:
            res = comfy.run(wf)

        raw = BENCH / "raw" / f"{stamp}-{a.name}-{i}.json"
        dump_raw(raw, res, mon.samples, meta, mon.vram_readings)
        for img in res.images:
            dest = BENCH / "images" / f"{stamp}-{a.name}-{i}{img.suffix}"
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(img, dest)
        print(f"run {i}: {len(res.events)} events, {len(mon.samples)} samples, "
              f"error={res.error is not None} -> {raw.relative_to(ROOT)}")

        if res.error or a.raw_only:
            continue
        row = summarise(res, mon.samples, mon.vram_readings, meta, wf)
        with (BENCH / f"{dt.date.today()}.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row, indent=1))


if __name__ == "__main__":
    main()
