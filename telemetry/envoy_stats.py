import http.client
from urllib.parse import urlsplit

DEFAULT_ADMIN_URL = "http://127.0.0.1:19000"
TOKEN_HINTS = ("token", "llm", "ai_gateway")


def fetch_stats(admin_url: str = DEFAULT_ADMIN_URL, timeout: int = 10) -> str:

    parsed = urlsplit(admin_url)

    if parsed.hostname is None:
        raise ValueError(f"admin_url is missing a host: {admin_url!r}")

    connection = http.client.HTTPConnection(
        parsed.hostname, parsed.port or 19000, timeout=timeout
    )

    try:
        connection.request("GET", "/stats")
        response = connection.getresponse()
        return response.read().decode("utf-8", errors="replace")
    finally:
        connection.close()


def parse_stats(text: str) -> dict:

    parsed = {}

    for line in text.splitlines():
        name, separator, value = line.partition(":")

        if not separator:
            continue

        try:
            parsed[name.strip()] = float(value.strip())
        except ValueError:
            continue

    return parsed


def upstream_requests(stats: dict) -> float:

    return sum(v for k, v in stats.items() if k.endswith("upstream_rq_total"))


def token_counters(stats: dict) -> dict:

    return {
        k: v for k, v in stats.items()
        if any(hint in k.lower() for hint in TOKEN_HINTS)
    }


def snapshot(admin_url: str = DEFAULT_ADMIN_URL):

    stats = parse_stats(fetch_stats(admin_url))

    return {
        "upstream_rq_total": upstream_requests(stats),
        "token_counters": token_counters(stats),
        "counter_count": len(stats)
    }


def delta(before: dict, after: dict):

    tokens_before, tokens_after = before["token_counters"], after["token_counters"]

    return {
        "upstream_requests": after["upstream_rq_total"] - before["upstream_rq_total"],
        "token_deltas": {
            k: tokens_after[k] - tokens_before.get(k, 0.0)
            for k in tokens_after
            if tokens_after[k] != tokens_before.get(k, 0.0)
        }
    }
