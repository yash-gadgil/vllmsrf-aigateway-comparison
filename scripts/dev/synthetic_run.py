import argparse
import json
import random
import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.models import MODELS, model_by_role
from telemetry.schemas import ANALYSIS_KEYS, SCHEMA_VERSION

RATES = {
    "baseline-14b": {"prefill_gpu_seconds_per_token": 2.5e-5,
                     "decode_gpu_seconds_per_token": 2.2e-4},
    "panel-a": {"prefill_gpu_seconds_per_token": 6.0e-6,
                "decode_gpu_seconds_per_token": 6.0e-5},
    "panel-b": {"prefill_gpu_seconds_per_token": 6.5e-6,
                "decode_gpu_seconds_per_token": 6.5e-5},
    "judge-7b": {"prefill_gpu_seconds_per_token": 1.3e-5,
                 "decode_gpu_seconds_per_token": 1.1e-4}
}

FUSION_RATE_F2 = 0.21
SUBCATEGORIES = ("coding", "math", "creative_writing")


def iso(t: datetime):

    return t.strftime("%Y-%m-%dT%H:%M:%S.") + f"{t.microsecond // 1000:03d}Z"


def analysis():

    return {key: [f"a {key} observation"] for key in ANALYSIS_KEYS}


def access_entry(t: datetime, ms: int, model: str, looper: bool,
                 request_id, tin, tout):

    return json.dumps({
        "start_time": iso(t),
        "duration_ms": ms,
        "authority": f"{model}.local",
        "upstream_cluster": "synthetic",
        "response_code": 200,
        "user_agent": "Go-http-client/1.1" if looper else "curl/8.7.1",
        "request_id": request_id,
        "model": model,
        "input_tokens": tin,
        "output_tokens": tout,
        "total_tokens": (tin + tout) if isinstance(tin, int) else "-"
    })


def main(argv=None):

    parser = argparse.ArgumentParser(
        description="Write a synthetic run directory for exercising the analysis path."
    )
    parser.add_argument("--out", type=Path, default=Path("runs/synthetic"))
    parser.add_argument("--prompts", type=Path,
                        default=Path("prompts/prompts.jsonl"))
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)

    rng = random.Random(args.seed)
    prompts = [json.loads(line) for line in args.prompts.open()]

    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    panel = model_by_role("panel")
    judge = model_by_role("judge")[0]
    baseline = model_by_role("baseline")[0]

    rows, log_lines, samples = [], [], []
    clock = datetime(2026, 7, 26, 9, 0, 0, tzinfo=timezone.utc)

    def fusion_request(prompt, policy):
        nonlocal clock
        request_id = str(uuid.uuid4())
        prompt_tokens = max(20, len(prompt["text"]) // 4)
        client_start = clock

        calls, offset = [], 6
        panel_out = []

        for model in panel:
            out_tokens = rng.randint(280, 512)
            panel_out.append(out_tokens)
            duration = out_tokens * RATES[model["served_name"]]["decode_gpu_seconds_per_token"]
            calls.append((clock + timedelta(milliseconds=offset), duration,
                          model["served_name"], prompt_tokens, out_tokens))

        judge_start = offset + int(max(d for _, d, _, _, _ in calls) * 1000)
        judge_in = prompt_tokens + sum(panel_out) + 250
        judge_out = rng.randint(60, 140)
        judge_duration = judge_out * RATES[judge["served_name"]]["decode_gpu_seconds_per_token"]
        calls.append((clock + timedelta(milliseconds=judge_start), judge_duration,
                      judge["served_name"], judge_in, judge_out))

        synth_start = judge_start + int(judge_duration * 1000)
        synth_in = judge_in + judge_out
        synth_out = rng.randint(300, 520)
        synth_duration = synth_out * RATES[judge["served_name"]]["decode_gpu_seconds_per_token"]
        calls.append((clock + timedelta(milliseconds=synth_start), synth_duration,
                      judge["served_name"], synth_in, synth_out))

        total_ms = synth_start + int(synth_duration * 1000) + 40
        log_lines.append(access_entry(client_start, total_ms, "vllm-sr/fusion",
                                      False, request_id, "-", "-"))
        for start, duration, model, tin, tout in calls:
            log_lines.append(access_entry(start, max(1, int(duration * 1000)),
                                          model, True, None, tin, tout))

        rows.append({
            "schema_version": SCHEMA_VERSION,
            "prompt_id": prompt["id"],
            "policy": policy,
            "subcategory": prompt["subcategory"],
            "served_model": judge["served_name"],
            "responses": [{"model": m["served_name"], "content": "synthetic answer"}
                          for m in panel],
            "analysis": analysis(),
            "judge_model": judge["served_name"],
            "analysis_models": [m["served_name"] for m in panel],
            "prompt_version": "fusion-v1",
            "aggregated_usage": {
                "prompt_tokens": sum(c[3] for c in calls),
                "completion_tokens": sum(c[4] for c in calls)
            },
            "final_response": "synthetic fused answer",
            "client_latency_s": total_ms / 1000.0,
            "envoy_request_id": request_id,
            "trace_present": True
        })

        clock = client_start + timedelta(milliseconds=total_ms + 120)

    def single_request(prompt, policy, model_name):
        nonlocal clock
        request_id = str(uuid.uuid4())
        prompt_tokens = max(20, len(prompt["text"]) // 4)
        out_tokens = rng.randint(300, 512)
        duration = out_tokens * RATES[model_name]["decode_gpu_seconds_per_token"]
        total_ms = int(duration * 1000) + 40

        log_lines.append(access_entry(clock, total_ms, model_name, False,
                                      request_id, "-", "-"))

        rows.append({
            "schema_version": SCHEMA_VERSION,
            "prompt_id": prompt["id"],
            "policy": policy,
            "subcategory": prompt["subcategory"],
            "served_model": model_name,
            "usage": {"prompt_tokens": prompt_tokens,
                      "completion_tokens": out_tokens},
            "final_response": "synthetic single answer",
            "client_latency_s": total_ms / 1000.0,
            "envoy_request_id": request_id
        })

        clock += timedelta(milliseconds=total_ms + 120)

    for prompt in prompts:
        single_request(prompt, "F0", baseline["served_name"])
        fusion_request(prompt, "F1")

        if rng.random() < FUSION_RATE_F2:
            fusion_request(prompt, "F2")
        else:
            single_request(prompt, "F2", baseline["served_name"])

    for index in range(400):
        busy = index % 20 != 0
        samples.append({
            "schema_version": 1,
            "timestamp": iso(clock + timedelta(seconds=2 * index)),
            "gpus": [{
                "index": 0, "uuid": "GPU-synthetic", "name": "NVIDIA A100-SXM4-80GB",
                "utilization.gpu": rng.randint(85, 99) if busy else 0,
                "memory.used": 62000, "memory.total": 81920,
                "temperature.gpu": rng.randint(58, 71),
                "clocks.current.sm": rng.randint(1300, 1410) if busy else 300,
                "clocks.max.sm": 1410
            }]
        })

    (out / "results.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows))
    (out / "access.log").write_text("\n".join(log_lines) + "\n")
    (out / "gpu-samples.jsonl").write_text(
        "".join(json.dumps(s) + "\n" for s in samples))
    (out / "manifest.json").write_text(json.dumps({
        "synthetic": True,
        "environment": {"gpu_name": "NVIDIA A100-SXM4-80GB"},
        "prompt_count": len(prompts)
    }, indent=2))

    rates_path = out / "rates.json"
    rates_path.write_text(json.dumps({
        "schema_version": 1,
        "environment": {"gpu_name": "NVIDIA A100-SXM4-80GB", "gpu_count": 1,
                        "driver_version": "synthetic", "vllm_version": "synthetic"},
        "models": RATES
    }, indent=2))

    quality = {}

    for policy in ("F1", "F2"):
        outcomes = []

        for prompt in prompts:
            roll = rng.random()
            outcomes.append("candidate" if roll < 0.40
                            else "baseline" if roll < 0.78 else "tie")

        from quality.score import summarize
        scored = summarize([
            {"subcategory": p["subcategory"], "outcome": o}
            for p, o in zip(prompts, outcomes)
        ])
        quality[f"{policy} vs F0"] = {
            **scored["overall"], "policy": policy,
            "by_subcategory": scored["by_subcategory"]
        }

    (out / "quality.json").write_text(json.dumps(quality, indent=2))

    print(f"wrote {out}")
    print(f"  results.jsonl     {len(rows)} rows")
    print(f"  access.log        {len(log_lines)} entries")
    print(f"  gpu-samples.jsonl {len(samples)} samples")
    print(f"  rates.json, quality.json, manifest.json")
    print()
    print("Now run the REAL analysis over it:")
    print(f"  uv run python -m analysis.report {out} "
          f"--rates {rates_path} --quality {out}/quality.json")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
