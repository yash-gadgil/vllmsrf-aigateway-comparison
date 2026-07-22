import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
import hashlib

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.client import new_request_id, post_chat
from src.request import Policy, build_request
from src.streaming import post_chat_streaming
from telemetry.gpu import GpuSampler, inventory
from telemetry.schemas import SCHEMA_VERSION, SchemaError, validate_fusion_trace

TRACE_KEY = "fusion"


def utc_now():

    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def git_commit():

    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT,
        capture_output=True, text=True, check=True,
    ).stdout.strip()


def git_dirty() -> bool:

    return bool(subprocess.run(
        ["git", "status", "--porcelain"], cwd=ROOT,
        capture_output=True, text=True, check=True,
    ).stdout.strip())


def file_sha256(path: Path) -> str:

    return hashlib.sha256(path.read_bytes()).hexdigest()


def find_trace(response: dict) -> dict | None:

    trace = response.get(TRACE_KEY)

    return trace if isinstance(trace, dict) else None


def fusion_row(
    response: dict,
    prompt: dict,
    policy: Policy,
    client_latency_s: float,
):

    choice = (response.get("choices") or [{}])[0]
    usage = response.get("usage", {})
    trace = find_trace(response)

    return {
        "schema_version": SCHEMA_VERSION,
        "prompt_id": prompt["id"],
        "policy": policy.name,
        "subcategory": prompt.get("subcategory"),
        "served_model": response.get("model"),
        "responses": (trace or {}).get("responses", []),
        "analysis": (trace or {}).get("analysis") or {},
        "judge_model": (trace or {}).get("judge_model"),
        "analysis_models": (trace or {}).get("analysis_models", []),
        "prompt_version": (trace or {}).get("prompt_version"),
        "aggregated_usage": {
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0)
        },
        "final_response": choice.get("message", {}).get("content", ""),
        "client_latency_s": client_latency_s,
        "trace_present": trace is not None
    }


def single_row(
    response: dict,
    prompt: dict,
    policy: Policy,
    client_latency_s: float,
):

    choice = (response.get("choices") or [{}])[0]
    usage = response.get("usage", {})

    return {
        "schema_version": SCHEMA_VERSION,
        "prompt_id": prompt["id"],
        "policy": policy.name,
        "subcategory": prompt.get("subcategory"),
        "served_model": response.get("model"),
        "usage": {
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0)
        },
        "final_response": choice.get("message", {}).get("content", ""),
        "client_latency_s": client_latency_s
    }


def timing_row(result: dict, prompt: dict, policy: Policy):

    return {
        "schema_version": SCHEMA_VERSION,
        "prompt_id": prompt["id"],
        "policy": policy.name,
        "subcategory": prompt.get("subcategory"),
        "ttft_s": result["ttft_s"],
        "itl_median_s": result["itl_median_s"],
        "chunk_count": result["chunk_count"],
        "client_latency_s": result["client_latency_s"],
        "final_response": result["text"]
    }


def rejected_entry(prompt: dict, policy: Policy, reason: str):

    return {
        "schema_version": SCHEMA_VERSION,
        "prompt_id": prompt["id"],
        "policy": policy.name,
        "reason": reason
    }


def run_one(
    url: str,
    prompt: dict,
    policy: Policy,
    single_model: str,
    max_tokens: int,
    stream: bool,
) -> tuple[dict, str | None]:

    body = build_request(
        policy=policy,
        single_model=single_model,
        prompt=prompt["text"],
        max_tokens=max_tokens,
        stream=stream,
    )

    if stream:
        result = post_chat_streaming(url, body)
        result.pop("last_event", None)
        return timing_row(result, prompt, policy), None

    request_id = new_request_id()
    response, client_latency_s = post_chat(url, body, request_id=request_id)

    if policy is Policy.F0:
        row = single_row(response, prompt, policy, client_latency_s)
        row["envoy_request_id"] = request_id
        return row, None

    row = fusion_row(response, prompt, policy, client_latency_s)
    row["envoy_request_id"] = request_id

    if policy is Policy.F1:
        try:
            validate_fusion_trace(row)
        except SchemaError as error:
            return row, str(error)

    return row, None


def interleaved(prompts: list[dict], policies: tuple) -> list[tuple]:

    return [(prompt, policy) for prompt in prompts for policy in policies]


def load_jsonl(path: Path) -> list[dict]:

    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def build_manifest(args, prompts: list[dict]) -> dict:

    rates_document = json.loads(args.rates.read_text()) if args.rates else {}
    serving_environment = rates_document.get("environment", {})
    manifest = {
        "git_commit": git_commit(),
        "git_dirty": git_dirty(),
        "endpoint": args.url,
        "topology": args.topology,
        "single_model": args.single_model,
        "max_tokens": args.max_tokens,
        "stream": args.stream,
        "prompt_count": len(prompts),
        "prompts_sha256": file_sha256(args.prompts),
        "trace_key": TRACE_KEY,
        "environment": serving_environment,
        "controller_gpu_inventory": inventory(),
        "gpu_sampling_required": bool(args.rates) and not args.stream,
        "started_at": utc_now()
    }

    if args.rates:
        manifest["rates_path"] = str(args.rates)
        manifest["rates_sha256"] = file_sha256(args.rates)

    return manifest


def diagnose(reason: str, url: str) -> str:

    if "Connection refused" in reason:
        return (
            f"Nothing is listening on {url}. The harness does NOT create its own\n"
            f"port-forward -- `make trace` and `make doctor` each start one and kill\n"
            f"it on exit. Start a persistent one and leave it running:\n"
            f"    make forward"
        )

    if "504" in reason:
        return (
            "HTTP 504 is Envoy timing out on something upstream. On EVERY request,\n"
            "including plain single-model ones, the usual cause is the ext_proc --\n"
            "Envoy calls the Semantic Router for every request, so a router that is\n"
            "unready, still downloading its classifier models, or OOM-killed makes\n"
            "everything time out rather than just Fusion.\n"
            "\n"
            "    make doctor\n"
            "\n"
            "Check in this order:\n"
            "  1. semantic-router ready?  It downloads embedding + classifier models\n"
            "     at startup and its probe allows 60 min, so a wedged pod never looks\n"
            "     failed. Exit 137 in lastState means OOMKilled -- raise its memory.\n"
            "  2. panel-a / panel-b ready? `make stub-up` if you have not run it.\n"
            "  3. If only Fusion 504s but single-model works, it is the looper\n"
            "     endpoint in manifests/router-values.yaml, not the backends."
        )

    if "503" in reason:
        return (
            "HTTP 503 means Envoy had no healthy upstream. The backends are missing\n"
            "or not ready:\n"
            "    make stub-up      # local stub backends\n"
            "    make doctor"
        )

    if "404" in reason:
        return (
            "HTTP 404 from the gateway usually means the ext_proc never rewrote the\n"
            "model header, so the request fell through to the catch-all rule. Check\n"
            "that the EnvoyPatchPolicy is Programmed:\n"
            "    make doctor"
        )

    return "Run `make doctor` to find which layer is broken."


def parse_args(argv=None):

    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:18080/v1/chat/completions")
    parser.add_argument("--prompts", type=Path, default=ROOT / "prompts" / "prompts.jsonl")
    parser.add_argument("--single-model", required=True,
                        help="the F0 baseline model, e.g. baseline-14b")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--prompt-limit", type=int)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--topology", choices=("local", "split"), default="local",
                        help="split means vLLM is remote and GPU sampling is run "
                             "separately on that host")
    parser.add_argument("--rates", type=Path,
                        help="rates.json measured on the serving GPU; required for "
                             "a real run and for split topology")
    parser.add_argument("--policy", action="append", choices=[p.name for p in Policy])
    parser.add_argument("--allow-dirty", action="store_true")

    return parser.parse_args(argv)


def main(argv=None):

    args = parse_args(argv)

    if args.topology == "split" and not args.rates:
        print("ERROR: --topology split requires --rates copied from the GPU host", file=sys.stderr)
        return 2

    if git_dirty() and not args.allow_dirty:
        print("ERROR: working tree is dirty; commit first or pass --allow-dirty", file=sys.stderr)
        return 2

    prompts = load_jsonl(args.prompts)

    if args.prompt_limit:
        prompts = prompts[: args.prompt_limit]

    policies = tuple(Policy[name] for name in (args.policy or [p.name for p in Policy]))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest(args, prompts)
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    sampler = None

    if args.topology == "local":
        sampler = GpuSampler(args.out_dir / "gpu-samples.jsonl")
        sampler.start()

    total_requests = len(prompts) * len(policies)
    rows_path = args.out_dir / "results.jsonl"
    rejected_path = args.out_dir / "rejected.jsonl"
    rejected_count = 0

    try:
        with rows_path.open("w") as output, rejected_path.open("w") as rejects:

            pairs = interleaved(prompts, policies)

            for index, (prompt, policy) in enumerate(pairs, 1):

                try:
                    row, reason = run_one(
                        args.url, prompt, policy, args.single_model,
                        args.max_tokens, args.stream,
                    )
                except Exception as error:
                    reason = f"{type(error).__name__}: {error}"
                    row = rejected_entry(prompt, policy, reason)

                output.write(json.dumps(row) + "\n")
                output.flush()

                if reason:
                    rejected_count += 1
                    rejects.write(json.dumps(rejected_entry(prompt, policy, reason)) + "\n")
                    rejects.flush()

                if index % 25 == 0:
                    print(f"{index} requests, {rejected_count} rejected")
    finally:
        if sampler:
            sampler.stop()

    manifest["finished_at"] = utc_now()
    manifest["rejected_count"] = rejected_count
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    print(f"wrote {rows_path} ({rejected_count} rejected)")

    if not rejected_count:
        return 0

    first = json.loads(rejected_path.read_text().splitlines()[0])
    print(f"\nfirst rejection: {first['reason']}", file=sys.stderr)

    if rejected_count == total_requests:
        print("\nEVERY request failed. This is an environment problem, not a result.", file=sys.stderr)
        print(diagnose(first["reason"], args.url), file=sys.stderr)

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
