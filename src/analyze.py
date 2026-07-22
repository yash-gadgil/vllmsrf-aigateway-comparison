import statistics

from src.stage_cost import stage_costs_from_envoy

POLICY_ORDER = ("F0", "F1", "F2")
MIN_PANEL = 2


def latency_decomposition(row: dict, calls: list[dict] | None = None):

    if not calls:
        return {
            "timed": False,
            "panel_concurrent_s": None,
            "judge_s": None,
            "synthesis_s": None,
            "total_s": None
        }

    panel = [c["duration_s"] for c in calls if c["stage"] == "panel"]
    judge = next((c["duration_s"] for c in calls if c["stage"] == "judge"), 0.0)
    synthesis = next((c["duration_s"] for c in calls if c["stage"] == "synthesis"), 0.0)

    panel_max = max(panel) if panel else 0.0

    return {
        "timed": True,
        "panel_concurrent_s": panel_max,
        "judge_s": judge,
        "synthesis_s": synthesis,
        "total_s": panel_max + judge + synthesis
    }


def orchestration_overhead_s(row: dict, calls: list[dict] | None = None) -> float | None:

    decomposition = latency_decomposition(row, calls)
    client = row.get("client_latency_s")

    if not decomposition["timed"] or client is None:
        return None

    return max(0.0, client - decomposition["total_s"])


def is_fusion_row(row: dict):

    if (row.get("analysis") or {}).get("parse_failed"):
        return False

    return len(row.get("responses") or []) >= MIN_PANEL


def request_cost(
    row: dict,
    rates: dict,
    calls: list[dict] | None = None,
) -> float | None:

    if calls:
        return stage_costs_from_envoy(row, calls, rates)["total_gpu_seconds"]

    return None


def single_model_cost(row: dict, rates: dict) -> float | None:

    model = row.get("served_model")
    usage = row.get("usage") or row.get("aggregated_usage") or {}

    if model not in rates:
        return None

    rate = rates[model]

    return (
        usage.get("prompt_tokens", 0) * rate["prefill_gpu_seconds_per_token"]
        + usage.get("completion_tokens", 0) * rate["decode_gpu_seconds_per_token"]
    )


def mean_or_none(values: list) -> float | None:

    present = [v for v in values if v is not None]
    return statistics.mean(present) if present else None


def summarize_policy(
    rows: list[dict],
    rates: dict,
    calls_by_request: dict | None = None,
):

    calls_by_request = calls_by_request or {}

    def calls_for(row):
        return calls_by_request.get(row.get("envoy_request_id"))

    fusion_rows = [row for row in rows if is_fusion_row(row)]
    single_rows = [row for row in rows if not is_fusion_row(row)]

    costs = [
        cost for cost in (
            request_cost(row, rates, calls_for(row)) for row in fusion_rows
        )
        if cost is not None
    ]
    costs += [c for c in (single_model_cost(r, rates) for r in single_rows) if c is not None]

    decompositions = [latency_decomposition(row, calls_for(row)) for row in fusion_rows]
    timed = [d["total_s"] for d in decompositions if d["timed"]]

    return {
        "requests": len(rows),
        "fusion_fraction": len(fusion_rows) / len(rows) if rows else 0.0,
        "mean_gpu_seconds": mean_or_none(costs),
        "median_gpu_seconds": statistics.median(costs) if costs else None,
        "max_gpu_seconds": max(costs) if costs else None,
        "mean_fusion_latency_s": statistics.mean(timed) if timed else None,
        "timed_fraction": len(timed) / len(decompositions) if decompositions else 0.0,
        "mean_client_latency_s": mean_or_none([r.get("client_latency_s") for r in rows]),
        "mean_orchestration_overhead_s": mean_or_none(
            [orchestration_overhead_s(row, calls_for(row)) for row in fusion_rows]
        )
    }


def compare_policies(
    rows_by_policy: dict,
    rates: dict,
    calls_by_request: dict | None = None,
):

    return {
        policy: summarize_policy(rows, rates, calls_by_request)
        for policy, rows in sorted(rows_by_policy.items())
    }
