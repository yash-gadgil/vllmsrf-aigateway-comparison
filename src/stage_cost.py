STAGE_PANEL = "panel"
STAGE_JUDGE = "judge"
STAGE_SYNTHESIS = "synthesis"


def stage_gpu_seconds(stage: dict, rates: dict) -> float:

    model = stage["model"]

    if model not in rates:
        raise ValueError(f"no GPU-second rate for model {model!r}")

    rate = rates[model]

    return (
        stage["prompt_tokens"] * rate["prefill_gpu_seconds_per_token"]
        + stage["completion_tokens"] * rate["decode_gpu_seconds_per_token"]
    )


def compose_stage_cost(stages: list[dict], rates: dict):

    breakdown = []
    total = 0.0

    for stage in stages:
        gpu_seconds = stage_gpu_seconds(stage, rates)
        total += gpu_seconds

        breakdown.append({
            "stage": stage["stage"],
            "model": stage["model"],
            "gpu_seconds": gpu_seconds
        })

    return {
        "total_gpu_seconds": total,
        "stages": breakdown
    }


def total_cost(usage: dict, model: str, rates: dict) -> float:

    return stage_gpu_seconds(
        {"model": model,
         "prompt_tokens": usage["prompt_tokens"],
         "completion_tokens": usage["completion_tokens"]},
        rates
    )


def stage_kinds(trace: dict) -> list[tuple[str, str]]:

    kinds = [(STAGE_PANEL, panel["model"]) for panel in trace.get("responses", [])]

    judge = trace.get("judge_model")

    if judge:
        kinds.append((STAGE_JUDGE, judge))
        kinds.append((STAGE_SYNTHESIS, judge))

    return kinds


def stage_costs_from_envoy(trace: dict, calls: list[dict], rates: dict) -> dict:

    expected = stage_kinds(trace)

    if len(calls) != len(expected):
        raise ValueError(
            f"envoy recorded {len(calls)} upstream calls but the trace implies "
            f"{len(expected)} stages ({[k for k, _ in expected]}); refusing to guess"
        )

    stages = [
        {
            "stage": kind,
            "model": call.get("model") or model,
            "prompt_tokens": call["prompt_tokens"],
            "completion_tokens": call["completion_tokens"]
        }
        for (kind, model), call in zip(expected, calls)
    ]

    def panel_models(pairs):
        return sorted(model for kind, model in pairs if kind == STAGE_PANEL)

    declared = panel_models(expected)
    observed = sorted(s["model"] for s in stages if s["stage"] == STAGE_PANEL)

    if declared != observed:
        raise ValueError(
            f"panel model mismatch: trace declares {declared}, "
            f"envoy recorded {observed}; the time-window join is wrong"
        )

    return compose_stage_cost(stages, rates)


def reconciles(stages: list[dict], usage: dict, tolerance: float = 0.02) -> bool:

    for field in ("prompt_tokens", "completion_tokens"):
        values = [stage.get(field) for stage in stages]

        if any(not isinstance(value, int) for value in values):
            return False

        summed = sum(value for value in values if value is not None)
        reported = usage[field]

        if reported == 0:
            if summed != 0:
                return False
            continue

        if abs(summed - reported) / reported > tolerance:
            return False

    return True
