from enum import Enum

SCHEMA_VERSION = 1

MIN_SUCCESSFUL_PANELS = 2


class Record(Enum):
    FUSION_TRACE = "fusion_trace"
    SINGLE_MODEL = "single_model"
    TIMING = "timing"
    REJECTED = "rejected"


class SchemaError(ValueError):
    pass


FUSION_TRACE_KEYS = (
    "schema_version",
    "prompt_id",
    "policy",
    "responses",
    "analysis",
    "judge_model",
    "analysis_models",
    "aggregated_usage",
    "final_response",
    "client_latency_s"
)

ANALYSIS_KEYS = (
    "consensus",
    "contradictions",
    "partial_coverage",
    "unique_insights",
    "blind_spots"
)

SINGLE_MODEL_KEYS = (
    "schema_version",
    "prompt_id",
    "policy",
    "served_model",
    "usage",
    "final_response",
    "client_latency_s"
)

TIMING_KEYS = (
    "schema_version",
    "prompt_id",
    "policy",
    "ttft_s",
    "client_latency_s",
    "final_response"
)

REJECTED_KEYS = ("schema_version", "prompt_id", "policy", "reason")


def require(record: dict, keys: tuple, kind: str) -> None:

    missing = [key for key in keys if key not in record]

    if missing:
        raise SchemaError(f"{kind} is missing required fields: {', '.join(sorted(missing))}")


def require_version(record: dict, kind: str) -> None:

    version = record.get("schema_version")

    if version != SCHEMA_VERSION:
        raise SchemaError(f"{kind} has schema_version {version!r}, expected {SCHEMA_VERSION}")


def validate_fusion_trace(
    record: dict,
    min_successful_panels: int = MIN_SUCCESSFUL_PANELS,
) -> dict:

    require_version(record, Record.FUSION_TRACE.value)
    require(record, FUSION_TRACE_KEYS, Record.FUSION_TRACE.value)

    panels = record["responses"]

    if not isinstance(panels, list):
        raise SchemaError("fusion_trace.responses must be a list")

    if len(panels) < min_successful_panels:
        raise SchemaError(
            f"fusion_trace has {len(panels)} panel responses, "
            f"requires at least {min_successful_panels}"
        )

    for panel in panels:
        require(panel, ("model", "content"), "fusion_trace response")

        if not panel["content"].strip():
            raise SchemaError(f"fusion_trace response from {panel['model']} is empty")

    analysis = record["analysis"]

    if not isinstance(analysis, dict):
        raise SchemaError("fusion_trace.analysis must be an object")

    if analysis.get("parse_failed"):
        raise SchemaError(
            "fusion_trace judge analysis failed to parse; the router silently fell "
            "back to synthesising without structured analysis"
        )

    if not any(key in analysis for key in ANALYSIS_KEYS):
        raise SchemaError(
            f"fusion_trace.analysis has none of the judge keys "
            f"({', '.join(ANALYSIS_KEYS)}); the judge did not return its contract"
        )

    require(record["aggregated_usage"], ("prompt_tokens", "completion_tokens"),
            "fusion_trace aggregated_usage")

    return record


def validate_single_model(record: dict) -> dict:

    require_version(record, Record.SINGLE_MODEL.value)
    require(record, SINGLE_MODEL_KEYS, Record.SINGLE_MODEL.value)
    require(record["usage"], ("prompt_tokens", "completion_tokens"),
            "single_model usage")

    return record


def validate_timing(record: dict) -> dict:

    require_version(record, Record.TIMING.value)
    require(record, TIMING_KEYS, Record.TIMING.value)

    if record["ttft_s"] is not None and record["ttft_s"] <= 0:
        raise SchemaError("timing.ttft_s must be positive when present")

    return record


def validate_rejected(record: dict) -> dict:

    require_version(record, Record.REJECTED.value)
    require(record, REJECTED_KEYS, Record.REJECTED.value)

    if not record["reason"]:
        raise SchemaError("rejected.reason must be non-empty")

    return record


VALIDATORS = {
    Record.FUSION_TRACE: validate_fusion_trace,
    Record.SINGLE_MODEL: validate_single_model,
    Record.TIMING: validate_timing,
    Record.REJECTED: validate_rejected
}


def validate_record(kind: Record, record: dict) -> dict:

    return VALIDATORS[kind](record)
