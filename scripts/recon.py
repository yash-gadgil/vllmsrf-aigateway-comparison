import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.client import post_chat
from src.request import Policy, build_request
from src.streaming import post_chat_streaming
from telemetry import envoy_stats

PANEL_HINTS = ("panel", "analysis_models", "analyses", "responses", "members")
JUDGE_HINTS = ("judge", "analysis", "evaluation")
SYNTHESIS_HINTS = ("synthesis", "final", "aggregat")

PROBE_PROMPT = (
    "Compare gRPC and REST for internal service-to-service communication in a "
    "latency-sensitive payments platform. Weigh developer ergonomics, streaming, "
    "tooling, and operational cost, then recommend one."
)


def utc_now():

    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def walk(node, path: str = "$"):

    yield path, node

    if isinstance(node, dict):
        for key, value in node.items():
            yield from walk(value, f"{path}.{key}")

    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from walk(value, f"{path}[{index}]")


def looks_like_trace(node):

    if not isinstance(node, dict):
        return False

    keys = " ".join(node.keys()).lower()

    return (
        any(hint in keys for hint in PANEL_HINTS)
        and any(hint in keys for hint in JUDGE_HINTS + SYNTHESIS_HINTS)
    )


def find_trace_candidates(response: dict) -> list[dict]:

    candidates = []

    for path, node in walk(response):

        if path == "$" or not looks_like_trace(node):
            continue

        candidates.append({
            "json_path": path,
            "keys": sorted(node.keys()),
            "has_timing": any(
                k in node for k in ("start_s", "end_s", "started_at", "duration_ms")
            )
        })

    return candidates


def stage_timing_report(response: dict) -> dict:

    timing_keys = ("start_s", "end_s", "started_at", "finished_at",
                   "duration_ms", "latency_ms", "elapsed_s")
    found = {}

    for path, node in walk(response):
        if isinstance(node, dict):
            present = [k for k in timing_keys if k in node]

            if present:
                found[path] = present

    return found


def describe_shape(response: dict):

    return {
        "top_level_keys": sorted(response.keys()),
        "trace_candidates": find_trace_candidates(response),
        "stage_timing_locations": stage_timing_report(response),
        "usage": response.get("usage"),
        "model": response.get("model")
    }


def probe(url: str, policy: Policy, single_model: str, max_tokens: int):

    body = build_request(
        policy=policy,
        single_model=single_model,
        prompt=PROBE_PROMPT,
        max_tokens=max_tokens,
    )

    response, client_latency_s = post_chat(url, body)

    return {
        "policy": policy.name,
        "request_model": body["model"],
        "client_latency_s": client_latency_s,
        "response": response,
        "shape": describe_shape(response)
    }


def probe_streaming(url: str, policy: Policy, single_model: str, max_tokens: int):

    body = build_request(
        policy=policy,
        single_model=single_model,
        prompt=PROBE_PROMPT,
        max_tokens=max_tokens,
        stream=True,
    )

    try:
        result = post_chat_streaming(url, body)
    except Exception as error:
        return {
            "policy": policy.name,
            "streamed": False,
            "error": f"{type(error).__name__}: {error}"
        }

    last_event = result.pop("last_event", None)

    return {
        "policy": policy.name,
        "streamed": result["chunk_count"] > 0,
        "ttft_s": result["ttft_s"],
        "itl_median_s": result["itl_median_s"],
        "chunk_count": result["chunk_count"],
        "client_latency_s": result["client_latency_s"],
        "text_chars": len(result["text"]),
        "trace_in_final_chunk": (
            bool(find_trace_candidates(last_event)) if isinstance(last_event, dict) else False
        ),
        "last_event_keys": sorted(last_event.keys()) if isinstance(last_event, dict) else None
    }


def envoy_delta(admin_url: str, before: dict | None) -> dict | None:

    if before is None:
        return None

    try:
        return envoy_stats.delta(before, envoy_stats.snapshot(admin_url))
    except OSError as error:
        return {"error": f"{type(error).__name__}: {error}"}


def envoy_before(admin_url: str) -> dict | None:

    try:
        return envoy_stats.snapshot(admin_url)
    except OSError:
        print(f"note: Envoy admin unreachable at {admin_url}; skipping stats", file=sys.stderr)
        return None


def summarise(findings: dict) -> list[str]:

    lines = []
    fusion = findings["probes"].get("F1", {})
    candidates = fusion.get("shape", {}).get("trace_candidates", [])

    if candidates:
        lines.append(f"TRACE KEY: found {len(candidates)} candidate(s)")
        for candidate in candidates:
            lines.append(f"  {candidate['json_path']}  keys={candidate['keys']}")
            lines.append(f"    stage timings present: {candidate['has_timing']}")
    else:
        lines.append("TRACE KEY: NOT FOUND -- inspect recon-f1-response.json by hand.")
        lines.append("  Everything downstream (cost, latency, figures) depends on this.")

    timings = fusion.get("shape", {}).get("stage_timing_locations", {})
    lines.append(f"STAGE TIMINGS: {'present at ' + ', '.join(timings) if timings else 'ABSENT'}")

    if not timings:
        lines.append("  -> latency_decomposition will always report timed=False.")
        lines.append("  -> client_latency_s is your only latency source.")

    for name, stream in findings.get("streaming", {}).items():
        if stream.get("streamed"):
            lines.append(
                f"STREAMING {name}: yes, ttft={stream['ttft_s']:.3f}s, "
                f"trace in final chunk: {stream['trace_in_final_chunk']}"
            )
        else:
            lines.append(f"STREAMING {name}: NO ({stream.get('error', 'no content deltas')})")

    envoy = findings.get("envoy", {}).get("F1")

    if envoy and "upstream_requests" in envoy:
        count = envoy["upstream_requests"]
        lines.append(f"ENVOY: {count:g} upstream request(s) for one Fusion call")
        lines.append(
            "  -> ext_proc dials the panel; gateway metering sees 1 of 4 calls"
            if count <= 1.5 else
            "  -> Envoy dials the panel; gateway sees the full fan-out"
        )

    return lines


def parse_args(argv=None):

    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:18080/v1/chat/completions")
    parser.add_argument("--envoy-admin", default=envoy_stats.DEFAULT_ADMIN_URL)
    parser.add_argument("--single-model", default="panel-a")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "recon")

    return parser.parse_args(argv)


def main(argv=None):

    args = parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    findings = {
        "recorded_at": utc_now(),
        "endpoint": args.url,
        "probes": {},
        "streaming": {},
        "envoy": {}
    }

    for policy in (Policy.F0, Policy.F1, Policy.F2):

        before = envoy_before(args.envoy_admin)

        try:
            result = probe(args.url, policy, args.single_model, args.max_tokens)
        except Exception as error:
            findings["probes"][policy.name] = {"error": f"{type(error).__name__}: {error}"}
            print(f"{policy.name}: FAILED -- {error}", file=sys.stderr)
            continue

        (args.out_dir / f"recon-{policy.name.lower()}-response.json").write_text(
            json.dumps(result.pop("response"), indent=2) + "\n"
        )

        findings["probes"][policy.name] = result
        findings["envoy"][policy.name] = envoy_delta(args.envoy_admin, before)
        print(f"{policy.name}: ok ({result['client_latency_s']:.2f}s)")

    for policy in (Policy.F0, Policy.F1):
        findings["streaming"][policy.name] = probe_streaming(
            args.url, policy, args.single_model, args.max_tokens
        )

    (args.out_dir / "recon-findings.json").write_text(
        json.dumps(findings, indent=2) + "\n"
    )

    print()
    for line in summarise(findings):
        print(line)

    print(f"\nwrote {args.out_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
