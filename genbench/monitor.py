"""Background memory sampler (ship-mode plumbing).

Records raw samples only; deciding what "peak" means (whole run? per phase? minus the idle
baseline?) is measurement logic and lives in run.py.

    with Monitor(interval_ms=100) as mon:
        ...run something...
    mon.samples  # list[Sample]

VRAM comes from `nvidia-smi -lms`, one long-lived process that prints a line every interval,
so we don't pay process-start cost per sample. Caveat: it is device-wide memory.used, which
includes the desktop (~110-130 MiB idle) and PyTorch's cache, not just live tensors.
RAM comes from psutil: the ComfyUI process RSS and system-wide used memory.
"""
from __future__ import annotations

import subprocess
import threading
import time
from dataclasses import dataclass

import psutil


@dataclass
class Sample:
    t: float                  # time.perf_counter(), same clock as comfy.Event.t
    vram_mib: int | None      # device memory.used
    comfy_rss_mib: float | None
    sys_used_mib: float       # total - available
    swap_used_mib: float


def find_comfy_process(port: int = 8188) -> psutil.Process | None:
    for p in psutil.process_iter(["cmdline"]):
        cmd = p.info["cmdline"] or []
        if any(c.endswith("main.py") for c in cmd) and str(port) in cmd:
            return p
    return None


def vram_now() -> int:
    """One nvidia-smi reading of device memory.used, in MiB (slow: ~0.1-0.5 s per call)."""
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    return int(out.split()[0])


def wait_vram_settled(timeout_s: float = 10, stable_s: float = 1.0) -> tuple[int, int, float]:
    """Poll VRAM until it stops changing for `stable_s`. Used after Comfy.free(): ComfyUI applies
    the unload between prompts, not at once, so we wait for memory to drop and settle before
    submitting. Returns (vram_before, vram_after, seconds waited). Raises after `timeout_s`."""
    t0 = time.perf_counter()
    first = last = vram_now()
    last_change = t0
    while True:
        time.sleep(0.2)
        v = vram_now()
        now = time.perf_counter()
        if v != last:
            last, last_change = v, now
        elif now - last_change >= stable_s and now - t0 >= 0.5:
            return first, last, now - t0
        if now - t0 > timeout_s:
            raise RuntimeError(f"VRAM did not settle within {timeout_s} s after free() "
                               f"({first} -> {last} MiB)")


class Monitor:
    def __init__(self, interval_ms: int = 100, port: int = 8188) -> None:
        self.interval_ms = interval_ms
        self.proc = find_comfy_process(port)
        self.samples: list[Sample] = []
        self._latest_vram: int | None = None
        self.vram_readings: list[tuple[float, int]] = []   # every nvidia-smi line, (perf_counter, MiB)
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._smi: subprocess.Popen | None = None

    def _read_smi(self) -> None:
        assert self._smi and self._smi.stdout
        for line in self._smi.stdout:
            try:
                v = int(line.strip())
            except ValueError:
                continue
            self.vram_readings.append((time.perf_counter(), v))
            self._latest_vram = v

    def _sample_loop(self) -> None:
        dt = self.interval_ms / 1000
        while not self._stop.is_set():
            vm, sw = psutil.virtual_memory(), psutil.swap_memory()
            try:
                rss = self.proc.memory_info().rss / 2**20 if self.proc else None
            except psutil.NoSuchProcess:
                rss = None
            self.samples.append(Sample(time.perf_counter(), self._latest_vram, rss,
                                       (vm.total - vm.available) / 2**20, sw.used / 2**20))
            time.sleep(dt)

    def __enter__(self) -> "Monitor":
        self._smi = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits",
             f"-lms={self.interval_ms}"], stdout=subprocess.PIPE, text=True)
        self._threads = [threading.Thread(target=self._read_smi, daemon=True),
                         threading.Thread(target=self._sample_loop, daemon=True)]
        self._threads[0].start()
        deadline = time.perf_counter() + 5          # nvidia-smi takes ~0.5-1 s to start
        while self._latest_vram is None and time.perf_counter() < deadline:
            time.sleep(0.02)
        if self._latest_vram is None:
            raise RuntimeError("nvidia-smi produced no reading within 5 s")
        self._threads[1].start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._smi:
            self._smi.terminate()
            self._smi.wait()
        for th in self._threads:
            th.join(timeout=2)
