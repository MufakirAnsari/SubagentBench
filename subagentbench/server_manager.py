"""VRAM-safe context manager for llama-server.exe with automatic GPU-layer fallback."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parent.parent
TOOLS_LLAMA = ROOT / "tools" / "llamacpp"


def find_llama_server() -> Path:
    for p in TOOLS_LLAMA.rglob("llama-server.exe"):
        if p.is_file():
            return p
    raise FileNotFoundError(f"llama-server.exe not found under {TOOLS_LLAMA}")


class LlamaServerManager:
    def __init__(
        self,
        model_path: Path,
        port: int = 18085,
        ctx_size: int = 8192,
        n_parallel: int = 2,
        gpu_layer_candidates: tuple[int, ...] = (99, 20, 0),
    ):
        self.model_path = Path(model_path)
        self.port = port
        self.ctx_size = ctx_size
        self.n_parallel = n_parallel
        self.gpu_layer_candidates = gpu_layer_candidates
        self.active_gpu_layers: int | None = None
        self.proc: subprocess.Popen | None = None
        self.base_url = f"http://127.0.0.1:{self.port}"

    def _launch_with_ngl(self, exe: Path, ngl: int) -> bool:
        cmd = [
            str(exe),
            "-m",
            str(self.model_path),
            "-ngl",
            str(ngl),
            "-c",
            str(self.ctx_size),
            "-np",
            str(self.n_parallel),
            "--port",
            str(self.port),
            "--host",
            "127.0.0.1",
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        deadline = time.time() + 45.0
        while time.time() < deadline:
            if self.proc.poll() is not None:
                self.proc = None
                return False
            try:
                r = requests.get(f"{self.base_url}/health", timeout=2)
                if r.status_code == 200:
                    self.active_gpu_layers = ngl
                    return True
            except Exception:
                pass
            time.sleep(0.5)
        self._terminate_proc()
        return False

    def _terminate_proc(self) -> None:
        if self.proc is not None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=8)
            except Exception:
                self.proc.kill()
            self.proc = None
            time.sleep(2.0)

    def __enter__(self) -> "LlamaServerManager":
        exe = find_llama_server()
        for ngl in self.gpu_layer_candidates:
            if self._launch_with_ngl(exe, ngl):
                print(f"[SERVER] {self.model_path.name} healthy on port {self.port} (ngl={ngl}, ctx={self.ctx_size}, np={self.n_parallel})")
                return self
            print(f"[WARN] llama-server failed to start with ngl={ngl}; trying fallback...")
        raise RuntimeError(f"llama-server failed for all ngl candidates: {self.gpu_layer_candidates}")

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self._terminate_proc()
