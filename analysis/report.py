import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.figures import render_all
from analysis.validate import load_run, validate_run
from src.analyze import (
    compare_policies,
    is_fusion_row,
    latency_decomposition,
)
from src.rates import validate_rates
from src.stage_cost import stage_costs_from_envoy


def quality_points(summary: dict, quality: dict | None) -> list[dict]:

    if not quality:
        return []

    points = []

    for label, result in quality.items():
        policy = result.get("policy")
        cost = (summary.get(policy) or {}).get("mean_gpu_seconds")

        if cost is None:
            continue

        points.append({
            "label": label,
            "mean_gpu_seconds": cost,
            "win_rate": result["win_rate"],
            "ci_low": result.get("ci_low"),
            "ci_high": result.get("ci_high")
        })

    return points


def token_pairs(rows_by_policy: dict, calls_by_request: dict) -> list[dict]:

    pairs = []

    for rows in rows_by_policy.values():
        for row in rows:
            calls = calls_by_request.get(row.get("envoy_request_id"))

            if not calls or not is_fusion_row(row):
                continue

            usage = row["aggregated_usage"]
            envoy_total = sum(
                (c["prompt_tokens"] or 0) + (c["completion_tokens"] or 0) for c in calls
            )

            pairs.append({
                "router_total": usage["prompt_tokens"] + usage["completion_tokens"],
                "envoy_total": envoy_total
            })

    return pairs


def gating_counts(rows_by_policy: dict):

    rows = rows_by_policy.get("F2") or []

    if not rows:
        return {}

    fused = sum(1 for row in rows if is_fusion_row(row))

    return {"fused": fused, "single model": len(rows) - fused}


def main(argv=None):

    parser = argparse.ArgumentParser(
        description="Render figures and a summary from a completed run."
    )
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--rates", type=Path, default=Path("runs/rates.json"))
    parser.add_argument("--quality", type=Path,
                        help="output of quality/run_judging.py")
    parser.add_argument("--out", type=Path,
                        help="figure directory (default <run_dir>/figures)")
    parser.add_argument("--force", action="store_true",
                        help="draw figures even if the run fails validation")
    args = parser.parse_args(argv)

    rows_by_policy, calls_by_request, manifest = load_run(args.run_dir)

    rates_doc = validate_rates(json.loads(args.rates.read_text()))
    rates = rates_doc["models"]

    result = validate_run(
        rows_by_policy, rates_doc, manifest.get("environment", {}), calls_by_request,
        expected_prompts=manifest.get("prompt_count"),
        run_dir=args.run_dir,
        gpu_sampling_required=manifest.get("gpu_sampling_required", False),
    )

    if not result["ok"]:
        print(f"{len(result['problems'])} validation problem(s):")
        for problem in result["problems"]:
            print(f"  - {problem}")

        if not args.force:
            print("\nRefusing to draw figures from a run that failed validation.")
            print("Pass --force only if you understand which numbers are wrong.")
            return 1

        print("\n--force given; figures below describe a run that failed validation.")

    summary = compare_policies(rows_by_policy, rates, calls_by_request)
    latency_publishable = manifest.get("topology") != "split"

    if not latency_publishable:
        for stats in summary.values():
            stats["mean_client_latency_s"] = None
            stats["mean_fusion_latency_s"] = None
            stats["mean_orchestration_overhead_s"] = None
            stats["latency_publishable"] = False

    fusion_rows = [
        row for rows in rows_by_policy.values() for row in rows if is_fusion_row(row)
    ]

    decompositions = [
        latency_decomposition(row, calls_by_request.get(row.get("envoy_request_id")))
        for row in fusion_rows
    ] if latency_publishable else []

    breakdowns = [
        stage_costs_from_envoy(row, calls_by_request[row["envoy_request_id"]], rates)
        for row in fusion_rows
        if calls_by_request.get(row.get("envoy_request_id"))
    ]

    quality = json.loads(args.quality.read_text()) if args.quality else None

    out_dir = args.out or (args.run_dir / "figures")
    figures = render_all({
        "summary": summary,
        "decompositions": decompositions,
        "stage_breakdowns": breakdowns,
        "quality_points": quality_points(summary, quality),
        "baseline_cost": (summary.get("F0") or {}).get("mean_gpu_seconds"),
        "timing_rows_by_policy": rows_by_policy if latency_publishable else {},
        "gating_counts": gating_counts(rows_by_policy),
        "token_pairs": token_pairs(rows_by_policy, calls_by_request)
    }, out_dir)

    (args.run_dir / "summary.json").write_text(json.dumps({
        "summary": summary,
        "validation": result,
        "figures": figures,
        "latency_publishable": latency_publishable,
        "rates_environment": rates_doc.get("environment")
    }, indent=2))

    for policy, stats in sorted(summary.items()):
        
        cost = stats["mean_gpu_seconds"]
        cost_text = f"{cost:.4f} gpu-s" if cost is not None else "n/a"

        print(f"  {policy}: n={stats['requests']:4}  cost={cost_text:14}  "
              f"fused={stats['fusion_fraction']:.2f}")

    print(f"\nfigures: {len(figures['written'])} written, "
          f"{len(figures['skipped'])} skipped ({', '.join(figures['skipped']) or 'none'})")
    print(f"summary: {args.run_dir / 'summary.json'}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
