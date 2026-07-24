import json
import shutil
import sys
from pathlib import Path


def failing_prompts(rows: list[dict], rejected_path: Path) -> set[str]:

    bad = {row["prompt_id"] for row in rows if (row.get("analysis") or {}).get("parse_failed")}

    if rejected_path.exists():
        bad |= {
            json.loads(line)["prompt_id"]
            for line in rejected_path.read_text().splitlines() if line.strip()
        }

    return bad


def main(argv=None):

    argv = sys.argv[1:] if argv is None else argv

    if not argv:
        print("usage: exclude_parse_failures.py RUN_DIR", file=sys.stderr)
        return 2

    source = Path(argv[0])
    destination = source.parent / f"{source.name}-clean"

    rows = [
        json.loads(line)
        for line in (source / "results.jsonl").read_text().splitlines() if line.strip()
    ]

    bad = failing_prompts(rows, source / "rejected.jsonl")
    kept = [row for row in rows if row["prompt_id"] not in bad]
    retained = {row["prompt_id"] for row in kept}

    if not retained:
        print("every prompt was excluded; this is an environment failure, not a run",
              file=sys.stderr)
        return 1

    destination.mkdir(parents=True, exist_ok=True)
    (destination / "results.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in kept)
    )
    (destination / "rejected.jsonl").write_text("")

    manifest = json.loads((source / "manifest.json").read_text())
    manifest["prompt_count"] = len(retained)
    manifest["excluded_prompt_ids"] = sorted(bad)
    manifest["excluded_reason"] = (
        "judge analysis failed to parse (array-shaped judge output); excluded from "
        "all policies pairwise"
    )
    manifest["source_run_dir"] = str(source)
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    for name in ("access.log", "gpu-samples.jsonl"):
        if (source / name).exists():
            shutil.copy2(source / name, destination / name)

    total = len(bad) + len(retained)
    print(f"excluded {len(bad)} of {total} prompts "
          f"({100 * len(bad) / total:.1f}%), retained {len(retained)}")
    print(f"rows {len(rows)} -> {len(kept)}")
    print(f"wrote {destination}")
    print(f"\nvalidate with --expected-prompts {len(retained)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
