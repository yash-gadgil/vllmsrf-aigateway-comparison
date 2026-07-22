import hashlib
import json
import random
from enum import Enum
from pathlib import Path

from huggingface_hub import hf_hub_download #type: ignore



N_PER_SUBCATEGORY = 100
MAX_PROMPT_CHARS = 8000
LANG = "English"

REPO_ID = "lmarena-ai/arena-hard-auto"
FILENAME = "data/arena-hard-v2.0/question.jsonl"
REVISION = "15f3746e21432264ce9b453999bde4f3c946d2e6"
PROMPTS_DIR = Path(__file__).resolve().parent

SEED = 20072026


class Subcategory(Enum):
    CODING = "coding"
    MATH = "math"
    CREATIVE_WRITING = "creative_writing"


def parse_jsonl(text: str) -> list[dict]:

    decoder = json.JSONDecoder(strict=False)
    rows = []
    index = 0

    while index < len(text):

        while index < len(text) and text[index].isspace():
            index += 1

        if index >= len(text):
            break

        row, index = decoder.raw_decode(text, index)
        rows.append(row)

    return rows


def to_prompt(row: dict) -> dict:

    return {
        "id": row["uid"],
        "text": row["prompt"],
        "subcategory": Subcategory(row["subcategory"]).value,
        "language": row["language"]
    }


def filter_language(prompts: list[dict], language: str | None) -> list[dict]:

    if language is None:
        return prompts

    return [p for p in prompts if p["language"] == language]


def filter_length(prompts: list[dict], max_chars: int | None) -> list[dict]:

    if max_chars is None:
        return prompts

    return [p for p in prompts if len(p["text"]) <= max_chars]


def sample_prompts(
    prompts: list[dict],
    n_per_subcategory: int | None,
    seed: int,
) -> list[dict]:

    if n_per_subcategory is None:
        return sorted(prompts, key=lambda p: p["id"])

    sampled = []

    for subcategory in Subcategory:
        pool = [p for p in prompts if p["subcategory"] == subcategory.value]

        if len(pool) < n_per_subcategory:
            raise ValueError(
                f"{subcategory.value} has {len(pool)} prompts, "
                f"cannot sample {n_per_subcategory}"
            )

        sampled.extend(random.Random(seed).sample(pool, n_per_subcategory))

    return sorted(sampled, key=lambda p: p["id"])


def build_metadata(
    prompts: list[dict],
    source_path: Path,
    n_source: int,
    n_language: int,
    n_eligible: int,
    out_path: Path,
) -> dict:

    lengths = sorted(len(p["text"]) for p in prompts)

    return {
        "source_repo": REPO_ID,
        "source_file": FILENAME,
        "source_revision": REVISION,
        "source_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "seed": SEED,
        "language_filter": LANG if LANG is not None else "all",
        "n_per_subcategory": "all" if N_PER_SUBCATEGORY is None else N_PER_SUBCATEGORY,
        "max_prompt_chars": MAX_PROMPT_CHARS,
        "n": len(prompts),
        "n_source": n_source,
        "n_language_eligible": n_language,
        "n_length_eligible": n_eligible,
        "subcategory_counts": {
            subcategory.value: sum(
                1 for p in prompts if p["subcategory"] == subcategory.value
            )
            for subcategory in Subcategory
        },
        "prompt_chars": {
            "min": lengths[0],
            "median": lengths[len(lengths) // 2],
            "max": lengths[-1]
        },
        "prompts_sha256": hashlib.sha256(out_path.read_bytes()).hexdigest()
    }


def main():

    source_path = Path(hf_hub_download(
        repo_id=REPO_ID,
        filename=FILENAME,
        repo_type="dataset",
        revision=REVISION,
    ))

    rows = parse_jsonl(source_path.read_text())
    converted = [to_prompt(row) for row in rows]
    language_eligible = filter_language(converted, LANG)
    length_eligible = filter_length(language_eligible, MAX_PROMPT_CHARS)
    prompts = sample_prompts(
        length_eligible,
        N_PER_SUBCATEGORY,
        SEED,
    )

    out_path = PROMPTS_DIR / "prompts.jsonl"
    out_path.write_text("".join(json.dumps(p) + "\n" for p in prompts))

    meta = build_metadata(
        prompts,
        source_path,
        len(rows),
        len(language_eligible),
        len(length_eligible),
        out_path,
    )
    (PROMPTS_DIR / "prompts.meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()