import json
import os
import re
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.models import MODELS

API = "https://huggingface.co/api/models/{hf_id}"
TARGET = Path(__file__).resolve().parents[2] / "src" / "models.py"


def resolve(hf_id: str, token: str | None):

    request = urllib.request.Request(API.format(hf_id=hf_id))

    if token:
        request.add_header("Authorization", f"Bearer {token}")

    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)["sha"]


def main():

    token = os.environ.get("HF_TOKEN")
    source = TARGET.read_text()
    resolved = {}

    for name, model in MODELS.items():
        hf_id = model["hf_id"]

        try:
            sha = resolve(hf_id, token)
        except Exception as exc:
            print(f"  FAILED {name} ({hf_id}): {exc}")
            print("         if this is a gated repo, accept the licence on the "
                  "model page and export HF_TOKEN")
            return 1

        resolved[name] = sha
        print(f"  {name:14} {hf_id:38} {sha}")

    for name, sha in resolved.items():
        pattern = re.compile(
            r'("hf_id":\s*"' + re.escape(MODELS[name]["hf_id"])
            + r'",\s*\n\s*"revision":\s*)(?:"[0-9a-f]*"|REVISION_PLACEHOLDER)'
        )
        source, count = pattern.subn(lambda m: f'{m.group(1)}"{sha}"', source)

        if count != 1:
            print(f"  ERROR: could not rewrite revision for {name} "
                  f"({count} matches); edit src/models.py by hand")
            return 1

    TARGET.write_text(source)
    print(f"\npinned {len(resolved)} models in {TARGET}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
