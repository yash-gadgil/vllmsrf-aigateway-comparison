import http.client
from urllib.parse import urlsplit

INTERESTING = (
    "vllm:num_requests_running",
    "vllm:num_requests_waiting",
    "vllm:gpu_cache_usage_perc",
    "vllm:num_preemptions_total",
    "vllm:prompt_tokens_total",
    "vllm:generation_tokens_total"
)


def parse_prometheus(text: str) -> dict:

    parsed = {}

    for line in text.splitlines():
        line = line.strip()

        if not line or line.startswith("#"):
            continue

        name, _, value = line.rpartition(" ")
        name = name.strip()

        if not name:
            continue

        base = name.split("{", 1)[0]

        try:
            parsed.setdefault(base, []).append(float(value))
        except ValueError:
            continue

    return parsed


def fetch_metrics(base_url: str, timeout: int = 10) -> str:

    parsed = urlsplit(base_url)

    if parsed.hostname is None:
        raise ValueError(f"Invalid base URL: {base_url}")
    
    connection = http.client.HTTPConnection(
        parsed.hostname, parsed.port or 80, timeout=timeout
    )

    try:
        connection.request("GET", "/metrics")
        response = connection.getresponse()
        return response.read().decode("utf-8", errors="replace")
    finally:
        connection.close()


def scrape(base_url: str) -> dict:

    parsed = parse_prometheus(fetch_metrics(base_url))
    scraped = {}

    for name in INTERESTING:
        values = parsed.get(name)
        scraped[name] = sum(values) if values else None

    scraped["missing_metrics"] = [n for n in INTERESTING if scraped[n] is None]
    return scraped
