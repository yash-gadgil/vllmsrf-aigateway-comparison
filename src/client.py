import http.client
import json
import time
import uuid
from urllib.parse import urlsplit

DEFAULT_TIMEOUT = 660


def connect(url: str, timeout: int) -> tuple:

    parsed = urlsplit(url)

    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"endpoint must be http:// or https://, got {url!r}")

    if parsed.hostname is None:
        raise ValueError(f"endpoint is missing a host: {url!r}")

    if parsed.scheme == "https":
        connection = http.client.HTTPSConnection(
            parsed.hostname, parsed.port or 443, timeout=timeout
        )
    else:
        connection = http.client.HTTPConnection(
            parsed.hostname, parsed.port or 80, timeout=timeout
        )

    return connection, parsed.path or "/v1/chat/completions"


def headers(api_key: str | None, request_id: str | None = None):

    built = {"Content-Type": "application/json"}

    if api_key:
        built["Authorization"] = f"Bearer {api_key}"

    if request_id:
        built["x-request-id"] = request_id

    return built


def new_request_id():

    return str(uuid.uuid4())


def post_chat(
    url: str,
    body: dict,
    api_key: str | None = None,
    timeout: int = DEFAULT_TIMEOUT,
    request_id: str | None = None,
) -> tuple[dict, float]:

    connection, path = connect(url, timeout)

    started = time.perf_counter()

    try:
        connection.request("POST", path, body=json.dumps(body), headers=headers(api_key, request_id))
        response = connection.getresponse()
        payload = response.read().decode("utf-8", errors="replace")
    finally:
        connection.close()

    client_latency_s = time.perf_counter() - started

    if response.status != 200:
        raise RuntimeError(f"HTTP {response.status}: {payload[:500]}")

    return json.loads(payload), client_latency_s
