"""Download and verify the local llama.cpp server binary and open-weight GGUF models."""

from __future__ import annotations

import subprocess
import zipfile
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = ROOT / "tools"
MODELS_DIR = ROOT / "models"

LLAMA_VULKAN_URL = (
    "https://github.com/ggml-org/llama.cpp/releases/download/"
    "b13023/llama-b13023-bin-win-vulkan-x64.zip"
)
LLAMA_CPU_URL = (
    "https://github.com/ggml-org/llama.cpp/releases/download/"
    "b13023/llama-b13023-bin-win-cpu-x64.zip"
)

MODELS = {
    "SmolLM2-1.7B-Instruct-Q4_K_M.gguf": (
        "https://huggingface.co/bartowski/SmolLM2-1.7B-Instruct-GGUF/resolve/main/"
        "SmolLM2-1.7B-Instruct-Q4_K_M.gguf",
        950_000_000,
    ),
    "Llama-3.2-3B-Instruct-Q4_K_M.gguf": (
        "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/"
        "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
        1_900_000_000,
    ),
    "qwen2.5-3b-instruct-q4_k_m.gguf": (
        "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/"
        "qwen2.5-3b-instruct-q4_k_m.gguf",
        1_950_000_000,
    ),
}


def download_file(url: str, dest: Path, min_bytes: int = 1000) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= min_bytes:
        print(f"[SKIP] {dest.name} already exists ({dest.stat().st_size / 1e6:.1f} MB)")
        return dest

    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[DOWN] {dest.name} <- {url}")
    with requests.get(url, stream=True, timeout=60, allow_redirects=True) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", 0))
        downloaded = 0
        last_pct = -10
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total > 0:
                        pct = int(downloaded * 100 / total)
                        if pct >= last_pct + 20:
                            print(f"       {pct}% ({downloaded / 1e6:.1f}/{total / 1e6:.1f} MB)")
                            last_pct = pct
    if tmp.stat().st_size < min_bytes:
        raise RuntimeError(f"Downloaded {dest.name} is too small ({tmp.stat().st_size} bytes)")
    tmp.replace(dest)
    print(f"[OK]   {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
    return dest


def extract_zip(zip_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)


def find_exe(root_dir: Path, exe_name: str) -> Path | None:
    for p in root_dir.rglob(exe_name):
        if p.is_file():
            return p
    return None


def main() -> None:
    # 1. llama.cpp server binary
    llama_dir = TOOLS_DIR / "llamacpp"
    srv_exe = find_exe(llama_dir, "llama-server.exe")
    if not srv_exe:
        z = download_file(LLAMA_VULKAN_URL, TOOLS_DIR / "llamacpp_vulkan.zip", min_bytes=10_000_000)
        extract_zip(z, llama_dir)
        z.unlink(missing_ok=True)
        srv_exe = find_exe(llama_dir, "llama-server.exe")
    assert srv_exe and srv_exe.exists(), "llama-server.exe not found"
    ver = subprocess.run([str(srv_exe), "--version"], capture_output=True, text=True)
    if ver.returncode != 0:
        print("[WARN] Vulkan llama-server.exe failed --version; falling back to CPU build")
        z = download_file(LLAMA_CPU_URL, TOOLS_DIR / "llamacpp_cpu.zip", min_bytes=10_000_000)
        extract_zip(z, llama_dir)
        z.unlink(missing_ok=True)
        srv_exe = find_exe(llama_dir, "llama-server.exe")
        subprocess.run([str(srv_exe), "--version"], capture_output=True, text=True, check=True)
    print(f"[VERIFIED] llama-server: {srv_exe}")

    # 2. Open-weight GGUF models
    for fname, (url, min_b) in MODELS.items():
        download_file(url, MODELS_DIR / fname, min_bytes=min_b)

    print("[ALL INFRASTRUCTURE VERIFIED]")


if __name__ == "__main__":
    main()
