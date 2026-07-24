import argparse
import json
import statistics
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.models import MODELS, validate
from src.rates import RATES_SCHEMA_VERSION

OUTPUT_LENGTHS = (32, 64, 128, 256, 512)
INPUT_LENGTHS = (128, 512, 1024, 2048)
REPEATS = 3
WARMUP = 2
MIN_DECODE_R_SQUARED = 0.98
MIN_PREFILL_R_SQUARED = 0.95

FILLER = "benchmark calibration filler token "


def post(port: int, body: dict, timeout: int = 600) -> tuple[dict, float]:

    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}
    )

    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.load(response)
    elapsed = time.perf_counter() - start

    return payload, elapsed


def prompt_of_length(tokens: int):

    return (FILLER * ((tokens // 5) + 1))[:tokens * 6]


def sample(port: int, model: str, input_tokens: int, output_tokens: int):

    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt_of_length(input_tokens)}],
        "max_tokens": output_tokens,
        "min_tokens": output_tokens,
        "temperature": 0,
        "ignore_eos": True
    }

    payload, elapsed = post(port, body)
    usage = payload["usage"]

    return usage["prompt_tokens"], usage["completion_tokens"], elapsed


def linear_fit(xs: list[float], ys: list[float]):

    n = len(xs)
    mean_x, mean_y = statistics.mean(xs), statistics.mean(ys)
    denominator = sum((x - mean_x) ** 2 for x in xs)

    if denominator == 0:
        raise ValueError("all sweep points had the same x; cannot fit a slope")

    slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / denominator

    intercept = mean_y - slope * mean_x
    fitted = [intercept + slope * x for x in xs]
    residual = sum((actual - predicted) ** 2
                   for actual, predicted in zip(ys, fitted))
    total = sum((actual - mean_y) ** 2 for actual in ys)
    r_squared = 1.0 - residual / total if total else 1.0

    return {
        "slope": slope,
        "intercept": intercept,
        "r_squared": r_squared,
    }


def slope_intercept(xs: list[float], ys: list[float]):

    fit = linear_fit(xs, ys)
    return fit["slope"], fit["intercept"]


def measure_model(model: dict, enforce_fit: bool = True):

    port, name = model["port"], model["served_name"]
    print(f"\n{name}:", flush=True)

    for _ in range(WARMUP):
        sample(port, name, 128, 32)

    xs, ys, decode_samples = [], [], []

    for output_tokens in OUTPUT_LENGTHS:
        sample(port, name, 128, output_tokens)

        for _ in range(REPEATS):
            prompt, completion, elapsed = sample(port, name, 128, output_tokens)

            if completion != output_tokens:
                raise SystemExit(
                    f"{name}: requested {output_tokens} output tokens but vLLM "
                    f"reported {completion}; min_tokens/ignore_eos was not honoured"
                )

            xs.append(completion)
            ys.append(elapsed)
            decode_samples.append({
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "elapsed_seconds": elapsed,
            })
        print(f"  decode sweep out={output_tokens} done", flush=True)

    decode_fit = linear_fit(xs, ys)
    decode_per_token = decode_fit["slope"]

    xs, ys, prefill_samples = [], [], []

    for input_tokens in INPUT_LENGTHS:
        sample(port, name, input_tokens, 1)

        for _ in range(REPEATS):
            prompt, completion, elapsed = sample(port, name, input_tokens, 1)
            xs.append(prompt)
            ys.append(elapsed - completion * decode_per_token)
            prefill_samples.append({
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "elapsed_seconds": elapsed,
            })
        print(f"  prefill sweep in={input_tokens} done", flush=True)

    prefill_fit = linear_fit(xs, ys)
    prefill_per_token = prefill_fit["slope"]

    if decode_per_token <= 0 or prefill_per_token <= 0:
        raise SystemExit(
            f"{name}: measured a non-positive rate "
            f"(prefill={prefill_per_token:.3e}, decode={decode_per_token:.3e}). "
            f"Something else was using the GPU, or the server was still warming up."
        )

    poor_fit = []

    if decode_fit["r_squared"] < MIN_DECODE_R_SQUARED:
        poor_fit.append(
            f"decode R^2={decode_fit['r_squared']:.4f} < "
            f"{MIN_DECODE_R_SQUARED:.2f}"
        )

    if prefill_fit["r_squared"] < MIN_PREFILL_R_SQUARED:
        poor_fit.append(
            f"prefill R^2={prefill_fit['r_squared']:.4f} < "
            f"{MIN_PREFILL_R_SQUARED:.2f}"
        )

    if poor_fit and enforce_fit:
        raise SystemExit(
            f"{name}: {'; '.join(poor_fit)}. The one-rate-per-token cost model "
            f"is not supported by these measurements; do not use the resulting "
            f"cost figures."
        )

    if poor_fit:
        print(f"  SMOKE WARNING: {'; '.join(poor_fit)}", flush=True)

    print(f"  prefill {prefill_per_token:.3e} s/tok   "
          f"decode {decode_per_token:.3e} s/tok   "
          f"decode R^2 {decode_fit['r_squared']:.4f}   "
          f"prefill R^2 {prefill_fit['r_squared']:.4f}", flush=True)

    return {
        "prefill_gpu_seconds_per_token": prefill_per_token,
        "decode_gpu_seconds_per_token": decode_per_token,
        "decode_fit": decode_fit,
        "prefill_fit": prefill_fit,
        "samples": {
            "decode": decode_samples,
            "prefill": prefill_samples,
        },
    }


def gpu_environment():

    query = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version,count",
         "--format=csv,noheader"],
        capture_output=True, text=True, check=True
    ).stdout.strip().splitlines()

    name, driver, _ = [field.strip() for field in query[0].split(",")]

    try:
        import vllm
        vllm_version = vllm.__version__
    except ImportError:
        vllm_version = "unknown"

    return {
        "gpu_name": name,
        "gpu_count": len(query),
        "driver_version": driver,
        "vllm_version": vllm_version
    }


def servers_ready(models: dict) -> list[str]:

    missing = []

    for name, model in models.items():
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{model['port']}/health", timeout=5
            ) as response:
                if response.status != 200:
                    missing.append(f"{model['served_name']} (:{model['port']})")
        except Exception:
            missing.append(f"{model['served_name']} (:{model['port']})")

    return missing


def selected(only: list[str] | None):

    if not only:
        return MODELS

    missing = [name for name in only if name not in MODELS]

    if missing:
        raise SystemExit(
            f"unknown model(s): {', '.join(missing)}. Known: {', '.join(MODELS)}"
        )

    return {name: MODELS[name] for name in only}


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="+",
                        help="measure only these models (smoke testing)")
    parser.add_argument("--out", type=Path,
                        help="output path (default: rates.json, or rates-smoke.json "
                             "when --only is used)")
    args = parser.parse_args()

    models = selected(args.only)
    validate(models)

    if args.only:
        print("SMOKE TEST: these rates are NOT usable for a real run.\n")

    missing = servers_ready(models)

    if missing:
        print("These model servers are not answering:", file=sys.stderr)
        for name in missing:
            print(f"  {name}", file=sys.stderr)
        print("\nStart them first and wait for 'all models ready':", file=sys.stderr)
        print("  uv run python scripts/serve/serve_all.py", file=sys.stderr)
        return 2

    rates = {
        model["served_name"]: measure_model(model, enforce_fit=not bool(args.only))
        for model in models.values()
    }

    document = {
        "schema_version": RATES_SCHEMA_VERSION,
        "measured_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "environment": gpu_environment(),
        "protocol": {
            "input_lengths": list(INPUT_LENGTHS),
            "output_lengths": list(OUTPUT_LENGTHS),
            "repeats": REPEATS,
            "warmup_requests": WARMUP,
            "sequential": True,
        },
        "models": rates
    }

    default_name = "rates-smoke.json" if args.only else "rates.json"
    out = args.out or (
        Path(__file__).resolve().parents[2] / "runs" / default_name
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(document, indent=2))

    print(f"\nwrote {out}")
    if args.only:
        print("SMOKE ARTIFACT ONLY: this file is deliberately separate from "
              "runs/rates.json.")
    print("These rates are valid ONLY for this GPU type. Re-measure on a different "
          "card before reusing any cost number.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
