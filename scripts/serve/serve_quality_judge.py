import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from quality.judge_model import (
    HF_ID,
    MAX_MODEL_LEN,
    PORT,
    REVISION,
    SERVED_NAME,
)

JUDGE_MEMORY_FRACTION = 0.90
BUSY_VRAM_GB = 4.0


def vram_in_use_gb() -> float | None:

    probe = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True
    )

    if probe.returncode != 0 or not probe.stdout.strip():
        return None

    return max(float(line) for line in probe.stdout.strip().splitlines()) / 1024


def main():

    if not os.environ.get("HF_HOME"):
        raise SystemExit("HF_HOME is not set")

    used = vram_in_use_gb()

    if used is not None and used > BUSY_VRAM_GB:
        raise SystemExit(
            f"{used:.1f} GB of VRAM is still in use. The judge needs "
            f"{JUDGE_MEMORY_FRACTION:.0%} of the card to itself.\n"
            f"Stop the four experiment servers first (Ctrl-C serve_all.py) and\n"
            f"confirm with: nvidia-smi --query-gpu=memory.used --format=csv"
        )

    command = [
        "vllm", "serve", HF_ID,
        "--revision", REVISION,
        "--served-model-name", SERVED_NAME,
        "--host", "127.0.0.1",
        "--port", str(PORT),
        "--gpu-memory-utilization", str(JUDGE_MEMORY_FRACTION),
        "--max-model-len", str(MAX_MODEL_LEN),
        "--generation-config", "vllm",
        "--seed", "1",
        "--disable-log-requests",
    ]

    api_key = os.environ.get("JUDGE_API_KEY")

    if api_key:
        command += ["--api-key", api_key]

    print(f"serving {HF_ID}@{REVISION[:12]} as {SERVED_NAME} on :{PORT}")
    return subprocess.call(command)


if __name__ == "__main__":
    raise SystemExit(main())
