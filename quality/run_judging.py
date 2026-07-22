import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quality.judge import JudgeError, outcome, parse_verdict, score_pair
from quality.judge_model import (
    HF_ID as PINNED_JUDGE_HF_ID,
    REVISION as PINNED_JUDGE_REVISION,
    PORT as JUDGE_PORT,
    SERVED_NAME as PINNED_JUDGE_SERVED_NAME,
)
from quality.score import summarize

BASELINE_POLICY = "F0"
DEFAULT_ENDPOINT = f"http://127.0.0.1:{JUDGE_PORT}/v1/chat/completions"


def sha256(path: Path) -> str:

    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_answers(run_dir: Path) -> dict:

    answers = {}

    for line in (run_dir / "results.jsonl").open():
        row = json.loads(line)
        answers.setdefault(row["policy"], {})[row["prompt_id"]] = {
            "text": row.get("final_response", ""),
            "subcategory": row.get("subcategory")
        }

    return answers


def call_openai(endpoint: str, api_key: str, body: dict, timeout: int = 120) -> str:

    request = urllib.request.Request(
        endpoint,
        data=json.dumps(body).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}"
        }
    )

    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.load(response)

    return payload["choices"][0]["message"]["content"]


def judge_once(endpoint: str, api_key: str, body: dict, retries: int = 3) -> str:

    for attempt in range(retries):
        try:
            return parse_verdict(call_openai(endpoint, api_key, body))
        except (JudgeError, urllib.error.URLError, urllib.error.HTTPError) as exc:
            if attempt == retries - 1:
                raise
            print(f"      retry {attempt + 1}: {exc}")
            time.sleep(2 ** attempt)

    raise JudgeError("unreachable")


def compare(
    run_dir: Path,
    policy: str,
    model: str,
    endpoint: str,
    api_key: str,
    prompts: dict,
    limit: int | None,
    progress_path: Path,
) -> tuple[list[dict], int]:

    answers = load_answers(run_dir)
    baseline = answers.get(BASELINE_POLICY, {})
    candidate = answers.get(policy, {})

    shared = sorted(set(baseline) & set(candidate))

    if limit:
        shared = shared[:limit]

    existing = []

    if progress_path.exists():
        existing = [
            json.loads(line) for line in progress_path.read_text().splitlines()
            if line.strip()
        ]

    by_prompt = {row["prompt_id"]: row for row in existing}
    rows = []
    progress_path.parent.mkdir(parents=True, exist_ok=True)

    with progress_path.open("a") as progress:
        for index, prompt_id in enumerate(shared, 1):
            if prompt_id in by_prompt:
                rows.append(by_prompt[prompt_id])
                print(f"  [{index}/{len(shared)}] {prompt_id}: resumed")
                continue

            prompt_text = prompts.get(prompt_id)

            if not prompt_text:
                raise JudgeError(f"prompt text missing for {prompt_id}")

            requests = score_pair(
                prompt_text,
                baseline[prompt_id]["text"],
                candidate[prompt_id]["text"],
                model,
            )

            first = judge_once(endpoint, api_key, requests["first"])
            swapped = judge_once(endpoint, api_key, requests["swapped"])

            row = {
                "prompt_id": prompt_id,
                "subcategory": candidate[prompt_id]["subcategory"],
                "first": first,
                "swapped": swapped,
                "outcome": outcome(first, swapped)
            }
            rows.append(row)
            progress.write(json.dumps(row) + "\n")
            progress.flush()

            print(f"  [{index}/{len(shared)}] {prompt_id}: {row['outcome']}")

    rows = [next(row for row in rows if row["prompt_id"] == prompt_id)
            for prompt_id in shared]
    return rows, len(shared)


def main(argv=None):

    parser = argparse.ArgumentParser(
        description="Pairwise quality judging of a completed run against F0."
    )
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--policies", nargs="+", default=["F1", "F2"])
    parser.add_argument("--model", required=True,
                        help="third-party judge model, NOT one of the served models")
    parser.add_argument("--endpoint",
                        default=os.environ.get("JUDGE_ENDPOINT", DEFAULT_ENDPOINT))
    parser.add_argument("--prompts", type=Path,
                        default=Path("prompts/prompts.jsonl"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--progress-dir", type=Path,
                        help="directory for resumable JSONL progress files "
                             "(default: <run_dir>/judge-progress)")
    args = parser.parse_args(argv)

    api_key = os.environ.get("JUDGE_API_KEY")

    if not api_key:
        print("JUDGE_API_KEY is not set", file=sys.stderr)
        return 2

    prompts = {
        json.loads(line)["id"]: json.loads(line)["text"]
        for line in args.prompts.open()
    }

    results = {}
    progress_dir = args.progress_dir or (args.run_dir / "judge-progress")
    progress_dir.mkdir(parents=True, exist_ok=True)
    progress_metadata_path = progress_dir / "metadata.json"
    progress_metadata = {
        "model": args.model,
        "endpoint": args.endpoint,
        "results_sha256": sha256(args.run_dir / "results.jsonl"),
        "prompts_sha256": sha256(args.prompts),
        "policies": args.policies,
        "limit": args.limit,
    }

    if progress_metadata_path.exists():
        existing_metadata = json.loads(progress_metadata_path.read_text())

        if existing_metadata != progress_metadata:
            print(
                f"judge progress was created for different inputs/configuration: "
                f"{progress_metadata_path}",
                file=sys.stderr,
            )
            return 2
    else:
        progress_metadata_path.write_text(
            json.dumps(progress_metadata, indent=2) + "\n"
        )

    for policy in args.policies:
        print(f"\n{policy} vs {BASELINE_POLICY}:")
        progress_path = progress_dir / f"{policy}-vs-{BASELINE_POLICY}.jsonl"

        try:
            rows, expected = compare(
                args.run_dir, policy, args.model, args.endpoint,
                api_key, prompts, args.limit, progress_path,
            )
        except Exception as exc:
            print(f"\njudging stopped: {exc}", file=sys.stderr)
            print(f"progress is safe in {progress_path}; rerun the same command "
                  f"to resume", file=sys.stderr)
            return 1

        if not rows:
            print(f"  no comparable rows for {policy}")
            continue

        if len(rows) != expected:
            print(f"  incomplete: {len(rows)}/{expected} rows", file=sys.stderr)
            return 1

        scored = summarize(rows)

        results[f"{policy} vs {BASELINE_POLICY}"] = {
            **scored["overall"],
            "policy": policy,
            "judge_model": args.model,
            "judge_endpoint": args.endpoint,
            "judge_hf_id": (
                PINNED_JUDGE_HF_ID
                if args.model == PINNED_JUDGE_SERVED_NAME else None
            ),
            "judge_revision": (
                PINNED_JUDGE_REVISION
                if args.model == PINNED_JUDGE_SERVED_NAME else None
            ),
            "by_subcategory": scored["by_subcategory"],
            "rows": rows
        }

        overall = scored["overall"]
        
        print(f"\n  win rate {overall['win_rate']:.3f} "
              f"[{overall['ci_low']:.3f}, {overall['ci_high']:.3f}]  "
              f"n={overall['n']} "
              f"(w{overall['wins']}/l{overall['losses']}/t{overall['ties']})")

        print(f"  beats baseline: {overall['beats_baseline']}   "
              f"not worse: {overall['not_worse_than_baseline']}")

    out = args.out or (args.run_dir / "quality.json")
    out.write_text(json.dumps(results, indent=2))
    print(f"\nwrote {out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
