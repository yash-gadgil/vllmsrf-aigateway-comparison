import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from huggingface_hub import snapshot_download #type: ignore
from quality.judge_model import HF_ID, REVISION


def main():

    if not os.environ.get("HF_HOME"):
        raise SystemExit("HF_HOME is not set")

    path = snapshot_download(
        repo_id=HF_ID,
        revision=REVISION,
        token=os.environ.get("HF_TOKEN"),
    )
    print(f"quality judge cached at {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
