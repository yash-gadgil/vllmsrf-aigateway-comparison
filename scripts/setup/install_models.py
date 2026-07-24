import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))

from huggingface_hub import snapshot_download

from src.models import MODELS, validate


def main():

    validate()

    for name, model in MODELS.items():
        print(f"== {name}: {model['hf_id']} @ {model['revision'][:12]} ==", flush=True)
        path = snapshot_download(repo_id=model["hf_id"], revision=model["revision"])
        print(f"   {path}", flush=True)

    print(f"\nall {len(MODELS)} models cached under {os.environ['HF_HOME']}")


if __name__ == "__main__":
    main()
