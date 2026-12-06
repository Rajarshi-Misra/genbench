"""Thin client for a local ComfyUI server (ship-mode plumbing).

It submits a workflow (API-format JSON), listens on ComfyUI's websocket and returns every event
with a timestamp. It does NOT decide what counts as load time, step time and so on. That
interpretation lives in run.py.

Event types ComfyUI sends for one prompt, in order:
    execution_start   {prompt_id}
    execution_cached  {nodes: [...]}       nodes skipped because their output was cached
    executing         {node: "77:87"}      a node starts; node=None means the prompt finished
    progress          {value, max, node}   one sampler step finished (value counts 1..max)
    executed          {node, output}       a node finished and produced UI output (e.g. SaveImage)
    execution_success / execution_error / execution_interrupted
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import websocket

DEFAULT_URL = "http://127.0.0.1:8188"
COMFY_OUTPUT = Path.home() / "ComfyUI" / "output"


@dataclass
class Event:
    t: float      # time.perf_counter() when the message arrived, in seconds
    type: str
    data: dict


@dataclass
class Result:
    prompt_id: str
    t_submit: float                 # perf_counter() just before the POST
    events: list[Event] = field(default_factory=list)
    images: list[Path] = field(default_factory=list)
    error: dict | None = None


class Comfy:
    def __init__(self, url: str = DEFAULT_URL) -> None:
        self.url = url.rstrip("/")
        self.client_id = str(uuid.uuid4())

    # --- plain HTTP -------------------------------------------------------------------------
    def _get(self, path: str) -> dict:
        with urllib.request.urlopen(f"{self.url}{path}", timeout=10) as r:
            return json.load(r)

    def _post(self, path: str, body: dict) -> bytes:
        req = urllib.request.Request(f"{self.url}{path}", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.read()

    def system_stats(self) -> dict:
        """ComfyUI version, the launch argv (e.g. --lowvram), torch/CUDA versions, device VRAM."""
        return self._get("/system_stats")

    def is_up(self) -> bool:
        try:
            self.system_stats()
            return True
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            return False

    def queue_size(self) -> tuple[int, int]:
        """(running, pending) prompts in ComfyUI's queue, from GET /queue."""
        q = self._get("/queue")
        return len(q.get("queue_running", [])), len(q.get("queue_pending", []))

    def free(self) -> None:
        """Unload all models and drop cached outputs, so the next run starts cold.
        Weights may still sit in the OS page cache; see the note in run.py."""
        self._post("/free", {"unload_models": True, "free_memory": True})

    # --- one run ----------------------------------------------------------------------------
    def run(self, workflow: dict, timeout: float = 1800) -> Result:
        """Submit the workflow and block until it finishes, recording every event."""
        ws = websocket.create_connection(
            f"{self.url.replace('http', 'ws', 1)}/ws?clientId={self.client_id}", timeout=timeout)
        try:
            t_submit = time.perf_counter()
            resp = json.loads(self._post("/prompt", {"prompt": workflow, "client_id": self.client_id}))
            if resp.get("node_errors"):
                raise RuntimeError(f"ComfyUI rejected the workflow: {resp['node_errors']}")
            res = Result(prompt_id=resp["prompt_id"], t_submit=t_submit)

            while True:
                msg = ws.recv()
                t = time.perf_counter()
                if isinstance(msg, bytes):        # live preview frames; not needed
                    continue
                m = json.loads(msg)
                data = m.get("data", {})
                if data.get("prompt_id") not in (None, res.prompt_id):
                    continue                      # someone else's prompt
                res.events.append(Event(t, m["type"], data))
                if m["type"] in ("execution_error", "execution_interrupted"):
                    res.error = data
                    break
                if m["type"] == "executing" and data.get("node") is None \
                        and data.get("prompt_id") == res.prompt_id:
                    break                         # whole prompt done
        finally:
            ws.close()

        res.images = self._images(res.prompt_id)
        return res

    def _images(self, prompt_id: str) -> list[Path]:
        hist = self._get(f"/history/{prompt_id}").get(prompt_id, {})
        out = []
        for node in hist.get("outputs", {}).values():
            for img in node.get("images", []):
                if img.get("type") == "output":
                    out.append(COMFY_OUTPUT / (img.get("subfolder") or "") / img["filename"])
        return out


# --- editing a workflow -----------------------------------------------------------------------
def load_workflow(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def set_input(wf: dict, class_type: str, name: str, value, *, title: str | None = None) -> None:
    """Set `inputs[name] = value` on the single node of this class_type (optionally matched by its
    _meta title too). Raises if zero or several nodes match, so a changed workflow fails loudly
    instead of silently benchmarking the wrong settings."""
    hits = [n for n in wf.values() if n["class_type"] == class_type
            and (title is None or n.get("_meta", {}).get("title") == title)]
    if len(hits) != 1:
        raise KeyError(f"{len(hits)} nodes match class_type={class_type!r} title={title!r}")
    if name not in hits[0]["inputs"]:
        raise KeyError(f"{class_type} has no input {name!r}; has {list(hits[0]['inputs'])}")
    hits[0]["inputs"][name] = value
