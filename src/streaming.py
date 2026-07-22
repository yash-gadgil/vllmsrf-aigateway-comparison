import json
import statistics
import time

from src.client import DEFAULT_TIMEOUT, connect, headers

DATA_PREFIX = b"data: "
DONE_MARKER = b"[DONE]"


def content_delta(event: dict) -> str | None:

    choices = event.get("choices") or [{}]
    return choices[0].get("delta", {}).get("content")


def median_gap(times: list[float]) -> float | None:

    return None if len(times) < 2 else statistics.median(b - a for a, b in zip(times, times[1:]))


def parse_stream(lines, started: float) -> dict:

    ttft_s = None
    chunk_times = []
    parts = []
    last_event = None

    for line in lines:

        if not line.startswith(DATA_PREFIX):
            continue

        payload = line[len(DATA_PREFIX):].strip()

        if payload == DONE_MARKER:
            break

        event = json.loads(payload)
        last_event = event
        delta = content_delta(event)

        if not delta:
            continue

        now = time.perf_counter()

        if ttft_s is None:
            ttft_s = now - started

        chunk_times.append(now)
        parts.append(delta)

    return {
        "ttft_s": ttft_s,
        "itl_median_s": median_gap(chunk_times),
        "chunk_count": len(chunk_times),
        "text": "".join(parts),
        "last_event": last_event
    }


def post_chat_streaming(
    url: str,
    body: dict,
    api_key: str | None = None,
    timeout: int = DEFAULT_TIMEOUT,
) -> dict:

    connection, path = connect(url, timeout)
    streamed = {**body, "stream": True}
    started = time.perf_counter()

    try:
        connection.request(
            "POST", path, body=json.dumps(streamed), headers=headers(api_key)
        )
        response = connection.getresponse()

        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}: {response.read()[:500]!r}")

        result = parse_stream(iter(response.readline, b""), started)
    finally:
        connection.close()

    result["client_latency_s"] = time.perf_counter() - started
    return result
