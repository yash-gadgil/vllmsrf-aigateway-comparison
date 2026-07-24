import argparse
import json
import re
import subprocess
import urllib.request
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCORE_RE = re.compile(
    r"Complexity rule '(?P<name>[^']+)': hard_score=(?P<hard>[-\d.]+), "
    r"easy_score=(?P<easy>[-\d.]+), signal=(?P<signal>[-\d.]+), "
    r"difficulty=(?P<difficulty>\w+)"
)


def send(url: str, prompt: str, timeout: int = 120) -> None:

    body = json.dumps({
        "model": "vllm-sr/auto",
        "max_tokens": 1,
        "messages": [{"role": "user", "content": prompt}]
    }).encode()

    request = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}
    )

    try:
        urllib.request.urlopen(request, timeout=timeout).read()
    except Exception as exc:
        print(f"    request failed (still scored if the router logged it): {exc}")


def router_logs(since: str) -> str:

    return subprocess.run(
        ["kubectl", "logs", "-n", "vllm-semantic-router-system",
         "deployment/semantic-router", f"--since={since}"],
        capture_output=True, text=True,
        env={**os.environ, "KUBECONFIG": str(ROOT / "kubeconfig")}
    ).stdout


def signals_from(logs: str):

    return [
        {
            "hard": float(m.group("hard")),
            "easy": float(m.group("easy")),
            "signal": float(m.group("signal")),
            "difficulty": m.group("difficulty")
        }
        for line in logs.splitlines()
        for m in [SCORE_RE.search(line)]
        if m
    ]


def quantile(values: list[float], q: float) -> float:

    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))

    return ordered[index]


def main(argv=None):

    parser = argparse.ArgumentParser(
        description="Calibrate the complexity threshold from real prompts."
    )
    parser.add_argument("--url",
                        default="http://127.0.0.1:18080/v1/chat/completions")
    parser.add_argument("--prompts", type=Path,
                        default=ROOT / "prompts" / "prompts.jsonl")
    parser.add_argument("--limit", type=int, default=60)
    parser.add_argument("--target-rate", type=float, default=0.35,
                        help="fraction of prompts you want F2 to fuse on")
    args = parser.parse_args(argv)

    prompts = [json.loads(line) for line in args.prompts.open()][: args.limit]
    print(f"scoring {len(prompts)} prompts through the router...")

    for index, prompt in enumerate(prompts, 1):
        send(args.url, prompt["text"])

        if index % 10 == 0:
            print(f"  {index}/{len(prompts)}")

    scored = signals_from(router_logs(f"{len(prompts) * 5 + 120}s"))

    if not scored:
        print("\nNo complexity scores in the router log.")
        print("Either routing.signals.complexity is not declared, or the router")
        print("never saw these requests. Run `make doctor` to find out which.")
        return 1

    if len(scored) < max(20, len(prompts) // 2):
        print(f"\nOnly {len(scored)} of {len(prompts)} prompts were scored.")
        print("Most requests failed, so this sample is not a distribution and no")
        print("threshold will be recommended from it. Run `make doctor`, fix the")
        print("stack, and re-run.")
        return 1

    signals = [s["signal"] for s in scored]
    difficulties = {}

    for entry in scored:
        difficulties[entry["difficulty"]] = difficulties.get(entry["difficulty"], 0) + 1

    print(f"\nscored {len(signals)} requests")
    print(f"  signal min    {min(signals):+.3f}")
    print(f"  signal median {quantile(signals, 0.5):+.3f}")
    print(f"  signal max    {max(signals):+.3f}")
    print(f"  difficulty    {difficulties}")

    print("\nfusion rate by threshold:")
    for threshold in (0.00, 0.02, 0.05, 0.08, 0.10, 0.15, 0.20, 0.75):
        rate = sum(1 for s in signals if s > threshold) / len(signals)
        marker = "   <- reference default, UNREACHABLE" if threshold == 0.75 else ""
        print(f"  {threshold:.2f} -> {rate:5.1%}{marker}")

    suggested = quantile(signals, 1 - args.target_rate)
    print(f"\nfor a {args.target_rate:.0%} fusion rate, set threshold: {suggested:.3f}")
    print("Put it in routing.signals.complexity[0].threshold, in BOTH")
    print("manifests/router-values.yaml and scripts/setup/render_gpu_manifests.py,")
    print("then RECORD the rate the measured run actually produced -- the threshold")
    print("is a stated parameter of the experiment, not a hidden one.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
