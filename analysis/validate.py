from src.analyze import POLICY_ORDER, is_fusion_row
from src.stage_cost import reconciles

MIN_FUSION_FRACTION_F1 = 0.95


class ValidationError(ValueError):
    pass


def check_arms_match(rows_by_policy: dict) -> list[str]:

    problems = []
    missing_policies = [p for p in POLICY_ORDER if p not in rows_by_policy]

    if missing_policies:
        problems.append(
            f"missing policy arm(s): {', '.join(missing_policies)}"
        )

    ids = {policy: {row["prompt_id"] for row in rows}
           for policy, rows in rows_by_policy.items()}

    if not ids:
        return ["no rows in any policy arm"]

    shared = set.intersection(*ids.values())

    for policy, present in sorted(ids.items()):
        row_count = len(rows_by_policy[policy])

        if row_count != len(present):
            problems.append(
                f"{policy} contains {row_count - len(present)} duplicate prompt row(s)"
            )

        missing = present ^ shared

        if missing:
            problems.append(
                f"{policy} does not cover the same prompts as the other arms "
                f"({len(missing)} differ); cost and quality are not comparable"
            )

    return problems


def check_f1_actually_fused(rows_by_policy: dict) -> list[str]:

    rows = rows_by_policy.get("F1")

    if not rows:
        return []

    fused = [row for row in rows if is_fusion_row(row)]
    fraction = len(fused) / len(rows)

    if fraction < MIN_FUSION_FRACTION_F1:
        return [
            f"F1 fused on only {fraction:.0%} of requests. F1 is the always-Fusion "
            f"arm, so the rest silently fell back -- most likely judge analysis "
            f"parse failures, which still return HTTP 200."
        ]

    return []


def check_stage_costs_reconcile(rows: list[dict], calls_by_request: dict) -> list[str]:

    problems = []

    for row in rows:
        calls = calls_by_request.get(row.get("envoy_request_id"))

        if not calls:
            continue

        if not reconciles(calls, row["aggregated_usage"]):
            problems.append(
                f"prompt {row['prompt_id']}: Envoy per-stage tokens do not sum to "
                f"the router's aggregate; the time-window join is unreliable"
            )

    return problems


def check_stage_join_coverage(
    rows_by_policy: dict,
    calls_by_request: dict,
) -> list[str]:

    fusion_rows = [
        row for rows in rows_by_policy.values()
        for row in rows if is_fusion_row(row)
    ]

    if not fusion_rows:
        return []

    missing = [
        row for row in fusion_rows
        if not calls_by_request.get(row.get("envoy_request_id"))
    ]
    incomplete = [
        row for row in fusion_rows
        if calls_by_request.get(row.get("envoy_request_id"))
        and any(
            call.get(field) is None
            for call in calls_by_request[row["envoy_request_id"]]
            for field in ("prompt_tokens", "completion_tokens")
        )
    ]
    problems = []

    if missing:
        problems.append(
            f"Envoy stage calls are missing for {len(missing)}/{len(fusion_rows)} "
            f"Fusion rows; asymmetric-panel cost cannot be computed without the "
            f"streaming access log"
        )

    if incomplete:
        problems.append(
            f"Envoy token metadata is missing for {len(incomplete)}/{len(fusion_rows)} "
            f"Fusion rows; verify manifests/envoy-proxy.yaml was applied"
        )

    return problems


def check_rates_environment(rates: dict, run_environment: dict) -> list[str]:

    measured = (rates.get("environment") or {}).get("gpu_name")
    served = run_environment.get("gpu_name")

    if measured and not served:
        return [
            "the run manifest does not identify the serving GPU; rate/run "
            "compatibility cannot be verified"
        ]

    if measured and served and measured != served:
        return [
            f"rates were measured on {measured} but the run served on {served}; "
            f"every GPU-second figure would be wrong"
        ]

    return []


def check_gpu_samples(
    run_dir,
    run_environment: dict,
    required: bool,
) -> list[str]:

    import json
    from pathlib import Path

    path = Path(run_dir) / "gpu-samples.jsonl"

    if not path.exists():
        return ["gpu-samples.jsonl is missing"] if required else []

    names = set()

    for line in path.open():
        try:
            sample = json.loads(line)
        except json.JSONDecodeError:
            continue

        names.update(
            gpu.get("name") for gpu in sample.get("gpus", []) if gpu.get("name")
        )

    if required and not names:
        return ["gpu-samples.jsonl contains no usable GPU samples"]

    expected = run_environment.get("gpu_name")

    if expected and names and names != {expected}:
        return [
            f"GPU samples came from {sorted(names)}, but the run manifest says "
            f"{expected}; the controller GPU may have been sampled instead of the "
            f"serving GPU"
        ]

    return []


def check_not_throttled(run_dir, max_fraction: float = 0.05) -> list[str]:

    import json
    from pathlib import Path

    from telemetry.gpu import busy_samples, is_throttled

    samples_path = Path(run_dir) / "gpu-samples.jsonl"

    if not samples_path.exists():
        return []

    samples = []

    for line in samples_path.open():
        try:
            samples.append(json.loads(line))
        except json.JSONDecodeError:
            continue

    busy = busy_samples(samples)

    if len(busy) < 20:
        return []

    throttled = sum(1 for sample in busy if is_throttled(sample))
    fraction = throttled / len(busy)

    if fraction > max_fraction:
        return [
            f"GPU was throttled in {fraction:.0%} of {len(busy)} samples taken under "
            f"load. Latency numbers describe the pod, not Fusion, and the cost rates "
            f"were measured on an unthrottled card. F1 absorbs more of this than F0, "
            f"so the comparison is biased, not merely noisy."
        ]

    return []


def check_no_rejections(run_dir) -> list[str]:

    import json
    from pathlib import Path

    path = Path(run_dir) / "rejected.jsonl"

    if not path.exists():
        return []

    reasons = []

    for line in path.open():
        try:
            reasons.append(json.loads(line)["reason"])
        except (json.JSONDecodeError, KeyError):
            continue

    if not reasons:
        return []

    counts = {}

    for reason in reasons:
        key = reason.split(":")[0].strip()
        counts[key] = counts.get(key, 0) + 1

    summary = ", ".join(f"{key} x{count}" for key, count in
                        sorted(counts.items(), key=lambda kv: -kv[1]))

    return [
        f"{len(reasons)} request(s) were rejected and are not usable data: {summary}. "
        f"See {path}."
    ]


def check_coverage(rows_by_policy: dict, expected: int) -> list[str]:

    problems = []

    for policy in POLICY_ORDER:
        rows = rows_by_policy.get(policy, [])

        if len(rows) != expected:
            problems.append(
                f"{policy} has {len(rows)} rows, expected {expected}"
            )

    return problems


def validate_run(
    rows_by_policy: dict,
    rates: dict,
    run_environment: dict,
    calls_by_request: dict | None = None,
    expected_prompts: int | None = None,
    run_dir=None,
    gpu_sampling_required: bool = False,
):

    calls_by_request = calls_by_request or {}
    problems = []

    problems += check_arms_match(rows_by_policy)
    problems += check_f1_actually_fused(rows_by_policy)
    problems += check_rates_environment(rates, run_environment)

    if run_dir is not None:
        problems += check_no_rejections(run_dir)
        problems += check_gpu_samples(
            run_dir, run_environment, gpu_sampling_required
        )
        problems += check_not_throttled(run_dir)

    if expected_prompts is not None:
        problems += check_coverage(rows_by_policy, expected_prompts)

    for rows in rows_by_policy.values():
        problems += check_stage_costs_reconcile(
            [row for row in rows if is_fusion_row(row)], calls_by_request
        )

    problems += check_stage_join_coverage(rows_by_policy, calls_by_request)

    return {"ok": not problems, "problems": problems}


def require_valid(*args, **kwargs) -> None:

    result = validate_run(*args, **kwargs)

    if not result["ok"]:
        raise ValidationError(
            "run failed validation:\n  - " + "\n  - ".join(result["problems"])
        )


def load_run(run_dir) -> tuple:

    import json
    from pathlib import Path

    from telemetry.access_log import calls_by_request, parse_entries

    run_dir = Path(run_dir)
    rows = [json.loads(line) for line in (run_dir / "results.jsonl").open()]

    rows_by_policy = {}

    for row in rows:
        rows_by_policy.setdefault(row["policy"], []).append(row)

    joined = {}
    access_log = run_dir / "access.log"

    if access_log.exists():
        by_request = calls_by_request(parse_entries(access_log.open()))

        for row in rows:
            request_id = row.get("envoy_request_id")

            if request_id and by_request.get(request_id):
                joined[request_id] = by_request[request_id]

    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

    return rows_by_policy, joined, manifest


def main(argv=None):

    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(
        description="Gate a completed run before any figure is drawn from it."
    )
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--rates", type=Path, default=Path("runs/rates.json"))
    parser.add_argument("--expected-prompts", type=int)
    args = parser.parse_args(argv)

    rows_by_policy, calls_by_request, manifest = load_run(args.run_dir)
    rates = json.loads(args.rates.read_text()) if args.rates.exists() else {}

    result = validate_run(
        rows_by_policy,
        rates,
        manifest.get("environment", {}),
        calls_by_request,
        args.expected_prompts,
        run_dir=args.run_dir,
        gpu_sampling_required=manifest.get("gpu_sampling_required", False),
    )

    for policy, rows in sorted(rows_by_policy.items()):
        fused = sum(1 for row in rows if is_fusion_row(row))
        print(f"  {policy}: {len(rows)} rows, {fused} fused")

    print(f"  per-stage calls joined for {len(calls_by_request)} requests")

    if result["ok"]:
        print("\nrun is valid")
        return 0

    print(f"\n{len(result['problems'])} problem(s):")
    for problem in result["problems"]:
        print(f"  - {problem}")

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
