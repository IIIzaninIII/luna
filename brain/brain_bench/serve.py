"""llama-server with one candidate, closed at the end, and what it takes of the memory."""
from __future__ import annotations

import http.client
import json
import re
import subprocess
import threading
import time
from pathlib import Path

import psutil

from candidates import CANDIDATES, ROOT

PORT = 8099
CONTEXT = 8192
GIB = 1 << 30


def gpu_used() -> float:
    """In GiB, by every program: Windows does not tell it per process."""
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, creationflags=subprocess.CREATE_NO_WINDOW)
    return float(out.stdout.split()[0]) / 1024


def buffers(log: str) -> dict:
    """What llama.cpp says it put on the GPU and in the RAM. The memory of the process does not tell: it counts the
    file that was read to fill the GPU."""
    loaded = log[max(log.rfind("load_tensors: offload"), 0):]
    out = {"gpu_gib": 0.0, "ram_gib": 0.0}
    for device, mib in re.findall(r"(\S+)\s+(?:model|output|KV|RS|compute) buffer size\s*=\s*([\d.]+) MiB", loaded):
        out["gpu_gib" if re.fullmatch(r"CUDA\d+", device) else "ram_gib"] += float(mib) / 1024
    layers = re.search(r"offloaded (\d+/\d+) layers", loaded)
    return {k: round(v, 2) for k, v in out.items()} | {"gpu_layers": layers[1] if layers else ""}


class Server:
    def __init__(self, name: str, log: Path, extra: list[str]):
        path = CANDIDATES[name].path(name)
        if not path.is_file():
            raise FileNotFoundError(f"{path} (run download.py {name})")
        self.args = [str(ROOT / "llama/llama-server.exe"), "-m", str(path), "--host", "127.0.0.1", "--port", str(PORT),
                     "-c", str(CONTEXT), "-np", "1", "--cache-ram", "1024", "--no-ui", "--offline", "-lv", "4", *extra]
        self.log, self.meta = log, {"args": self.args[3:]}

    def __enter__(self) -> Server:
        self.gpu_before, start = gpu_used(), time.monotonic()
        self.log.parent.mkdir(parents=True, exist_ok=True)
        self.out = self.log.open("w", encoding="utf-8")
        self.process = psutil.Popen(self.args, stdout=self.out, stderr=subprocess.STDOUT,
                                    creationflags=subprocess.CREATE_NO_WINDOW)
        self.peak = {"vram": 0.0, "free": 1e9}
        self.stop = threading.Event()
        self.watcher = threading.Thread(target=self.watch, daemon=True)
        self.watcher.start()
        try:
            while not self.healthy():
                if self.process.poll() is not None:
                    raise RuntimeError(f"llama-server ended ({self.process.returncode}); see {self.log}")
                if time.monotonic() - start > 900:
                    raise RuntimeError(f"llama-server took more than 15 min to load; see {self.log}")
                time.sleep(0.25)
        except BaseException:
            self.__exit__()
            raise
        self.meta["load_s"] = round(time.monotonic() - start, 1)
        return self

    def healthy(self) -> bool:
        try:
            c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=2)
            c.request("GET", "/health")
            return c.getresponse().status == 200
        except OSError:
            return False

    def watch(self) -> None:
        while not self.stop.wait(1):
            try:
                self.peak["vram"] = max(self.peak["vram"], gpu_used() - self.gpu_before)
                self.peak["free"] = min(self.peak["free"], psutil.virtual_memory().available / GIB)
            except (psutil.Error, ValueError, IndexError):
                pass

    def __exit__(self, *_: object) -> None:
        self.stop.set()
        self.watcher.join(5)
        self.process.kill()  # only the one opened here
        self.process.wait(30)
        self.out.close()
        self.meta |= buffers(self.log.read_text(encoding="utf-8", errors="replace"))
        self.meta |= {"gpu_measured_gib": round(self.peak["vram"], 2), "least_free_ram_gib": round(self.peak["free"], 2)}


def chat(body: dict, timeout: float, port: int = PORT) -> dict:
    """One answer, streamed: calls, text, and when each thing came."""
    start = time.monotonic()
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    calls: dict[int, dict] = {}
    out = {"text": "", "reasoning": "", "first_s": None}
    try:
        connection.request("POST", "/v1/chat/completions", json.dumps(body | {"stream": True}),
                           {"Content-Type": "application/json"})
        response = connection.getresponse()
        if response.status != 200:
            return {"error": f"HTTP {response.status}: {response.read(500).decode('utf-8', 'replace')}"}
        for raw in response:
            if time.monotonic() - start > timeout:
                return out | {"error": f"more than {timeout:.0f} s"}
            if not raw.startswith(b"data: ") or raw.strip() == b"data: [DONE]":
                continue
            event = json.loads(raw[6:])
            if "error" in event:
                return out | {"error": str(event["error"])[:500]}
            if t := event.get("timings"):
                out |= {"tokens_s": round(t["predicted_per_second"], 1), "tokens": t["predicted_n"],
                        "prompt_n": t["prompt_n"], "cached_n": t.get("cache_n")}
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                out["finish"] = choice.get("finish_reason") or out.get("finish")
                if out["first_s"] is None and any(delta.get(k) for k in ("content", "reasoning_content", "reasoning", "tool_calls")):
                    out["first_s"] = round(time.monotonic() - start, 3)
                out["text"] += delta.get("content") or ""
                out["reasoning"] += delta.get("reasoning_content") or delta.get("reasoning") or ""
                for c in delta.get("tool_calls") or []:
                    call = calls.setdefault(c.get("index", 0), {"name": "", "arguments": ""})
                    call["name"] += (c.get("function") or {}).get("name") or ""
                    call["arguments"] += (c.get("function") or {}).get("arguments") or ""
    except (OSError, http.client.HTTPException, ValueError) as e:
        return out | {"error": f"{type(e).__name__}: {e}"}
    finally:
        connection.close()
    out["total_s"] = round(time.monotonic() - start, 3)
    out["calls"] = [(calls[i]["name"], calls[i]["arguments"]) for i in sorted(calls)]
    return out
