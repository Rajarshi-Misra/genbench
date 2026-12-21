"""One results table per experiment, from the JSONL rows (instead of reading 28 JSONs).

    uv run python -m genbench.report                           # every row in benchmarks/
    uv run python -m genbench.report --since 2026-12-15T18:27 --until 2026-12-15T18:54
    uv run python -m genbench.report --names klein-fp8 klein-fp8-te-fp8 --csv out.csv

Rows are grouped by (variant name, launch flags, kind), where kind is cold / warm /
new-prompt (a variant named *-newprompt). Each cell is "median (min-max)" over the group.
Rows with a non-empty `invalid` list are left out and counted, except new-prompt rows,
which run.py marks invalid as warm runs by design (they re-encode on purpose).
`--csv` writes the same groups with separate median/min/max columns.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

from genbench.run import BENCH

# column -> how to read it from a row (None when the row has no value)
METRICS = {
    "total_s": lambda r: r["timing"].get("total_s"),
    "text_encode_s": lambda r: _phase(r, "text_encode"),
    "sample_s": lambda r: _phase(r, "sample"),
    "decode_s": lambda r: _phase(r, "decode"),
    "vram_peak_mib": lambda r: r["memory"].get("vram_peak_mib"),
    "comfy_rss_peak_mib": lambda r: r["memory"].get("comfy_rss_peak_mib"),
    "sys_ram_peak_mib": lambda r: r["memory"].get("sys_used_peak_mib"),
    "swap_peak_mib": lambda r: r["memory"].get("swap_peak_mib"),
}


def _phase(r: dict, ph: str) -> float | None:
    v = r["timing"].get("per_phase_s", {}).get(ph)
    return None if v is None and r["meta"].get("cold") else (v or 0.0)


def flags(r: dict) -> str:
    argv = r["meta"].get("comfy_argv") or []
    keep, skip = [], {"main.py", "--port"}
    it = iter(argv)
    for a in it:
        if a in skip:
            if a == "--port":
                next(it, None)
            continue
        keep.append(a)
    return " ".join(keep) or "(defaults)"


def kind(r: dict) -> str:
    if r["meta"]["name"].endswith("-newprompt"):
        return "new prompt"
    return "cold" if r["meta"].get("cold") else "warm"


def load(paths: list[Path], since: str | None, until: str | None,
         names: list[str] | None) -> tuple[list[dict], int]:
    rows, dropped = [], 0
    for p in paths:
        for line in p.read_text().splitlines():
            r = json.loads(line)
            m = r["meta"]
            if since and m["started"] < since or until and m["started"] > until:
                continue
            base = m["name"].removesuffix("-newprompt")
            if names and base not in names:
                continue
            if r["invalid"] and kind(r) != "new prompt":
                dropped += 1
                continue
            rows.append(r)
    return rows, dropped


def summarise(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        key = (r["meta"]["name"].removesuffix("-newprompt"), flags(r), kind(r))
        groups.setdefault(key, []).append(r)
    order = {"cold": 0, "warm": 1, "new prompt": 2}
    out = []
    for (name, fl, k), rs in sorted(groups.items(), key=lambda g: (g[0][0], g[0][1],
                                                                   order[g[0][2]])):
        g = {"variant": name, "flags": fl, "kind": k, "n": len(rs),
             "first": min(r["meta"]["started"] for r in rs)}
        for col, get in METRICS.items():
            v = [x for x in (get(r) for r in rs) if x is not None]
            g[col] = (statistics.median(v), min(v), max(v)) if v else None
        out.append(g)
    return out


def cell(v: tuple | None, digits: int) -> str:
    if v is None:
        return "-"
    med, lo, hi = (round(x, digits) if digits else round(x) for x in v)
    return f"{med}" if lo == hi else f"{med} ({lo}-{hi})"


def markdown(groups: list[dict]) -> str:
    head = ["variant", "flags", "kind", "n", "total s", "encode s", "sample s", "decode s",
            "VRAM peak MiB", "sys RAM peak MiB", "swap peak MiB"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for g in groups:
        lines.append("| " + " | ".join([
            g["variant"], f"`{g['flags']}`", g["kind"], str(g["n"]),
            cell(g["total_s"], 1), cell(g["text_encode_s"], 1), cell(g["sample_s"], 1),
            cell(g["decode_s"], 1), cell(g["vram_peak_mib"], 0),
            cell(g["sys_ram_peak_mib"], 0), cell(g["swap_peak_mib"], 0)]) + " |")
    return "\n".join(lines)


def write_csv(groups: list[dict], path: Path) -> None:
    cols = ["variant", "flags", "kind", "n", "first"]
    for m in METRICS:
        cols += [f"{m}_median", f"{m}_min", f"{m}_max"]
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for g in groups:
            row = [g[c] for c in cols[:5]]
            for m in METRICS:
                row += list(g[m]) if g[m] else ["", "", ""]
            w.writerow(row)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*", type=Path, help="JSONL files (default: all in benchmarks/)")
    ap.add_argument("--since", help="ISO time, compared with meta.started, e.g. 2026-12-15T18:27")
    ap.add_argument("--until")
    ap.add_argument("--names", nargs="+", help="variant names (without -newprompt)")
    ap.add_argument("--csv", type=Path, help="also write the groups to this CSV file")
    a = ap.parse_args()
    files = a.files or sorted(BENCH.glob("*.jsonl"))
    rows, dropped = load(files, a.since, a.until, a.names)
    groups = summarise(rows)
    print(markdown(groups))
    print(f"\n{len(rows)} rows from {len(files)} file(s); {dropped} invalid rows left out. "
          "Cells: median (min-max).")
    if a.csv:
        write_csv(groups, a.csv)
        print(f"wrote {a.csv}")


if __name__ == "__main__":
    main()
