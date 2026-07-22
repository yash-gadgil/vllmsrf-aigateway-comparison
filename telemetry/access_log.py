import json
from datetime import datetime, timezone

from src.stage_cost import STAGE_JUDGE, STAGE_PANEL, STAGE_SYNTHESIS

LOOPER_USER_AGENT = "Go-http-client"


class AccessLogError(ValueError):
    pass


def parse_time(value: str) -> float:

    return (
        datetime.strptime(value, "%Y-%m-%dT%H:%M:%S.%fZ")
        .replace(tzinfo=timezone.utc)
        .timestamp()
    )


def parse_int(value) -> int | None:

    if value in (None, "", "-"):
        return None

    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def parse_entries(lines) -> list[dict]:

    entries = []

    for line in lines:
        line = line.strip()

        if not line.startswith("{"):
            continue

        try:
            raw = json.loads(line)
        except json.JSONDecodeError:
            continue

        if "start_time" not in raw or "duration_ms" not in raw:
            continue

        start = parse_time(raw["start_time"])
        duration = float(raw.get("duration_ms") or 0) / 1000.0

        entries.append({
            "start_s": start,
            "end_s": start + duration,
            "duration_s": duration,
            "model": raw.get("model"),
            "authority": raw.get("authority"),
            "response_code": raw.get("response_code"),
            "request_id": raw.get("request_id"),
            "is_looper": LOOPER_USER_AGENT in (raw.get("user_agent") or ""),
            "prompt_tokens": parse_int(raw.get("input_tokens")),
            "completion_tokens": parse_int(raw.get("output_tokens"))
        })

    return sorted(entries, key=lambda entry: entry["start_s"])


def label_stages(calls: list[dict]) -> list[dict]:

    if len(calls) < 3:
        raise AccessLogError(
            f"a Fusion request must produce at least 3 upstream calls "
            f"(>=1 panel + judge + synthesis), found {len(calls)}"
        )

    labelled = []

    for index, call in enumerate(calls):
        if index == len(calls) - 1:
            stage = STAGE_SYNTHESIS
        elif index == len(calls) - 2:
            stage = STAGE_JUDGE
        else:
            stage = STAGE_PANEL

        labelled.append({**call, "stage": stage})

    return labelled


def calls_for_window(entries: list[dict], start_s: float, end_s: float) -> list[dict]:

    return [
        entry for entry in entries
        if entry["is_looper"] and start_s <= entry["start_s"] <= end_s
    ]


def assert_sequential(entries: list[dict]) -> None:

    client = [entry for entry in entries if not entry["is_looper"]]

    for earlier, later in zip(client, client[1:]):
        if later["start_s"] < earlier["end_s"]:
            raise AccessLogError(
                f"client requests overlap ({earlier['request_id']} and "
                f"{later['request_id']}); per-stage attribution requires "
                f"concurrency 1"
            )


def calls_by_request(entries: list[dict]) -> dict:

    assert_sequential(entries)

    grouped = {}

    for client in (entry for entry in entries if not entry["is_looper"]):
        calls = calls_for_window(entries, client["start_s"], client["end_s"])

        grouped[client["request_id"]] = label_stages(calls) if len(calls) >= 3 else calls

    return grouped
