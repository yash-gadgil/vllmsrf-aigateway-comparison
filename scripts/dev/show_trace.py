import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from telemetry.access_log import parse_entries, calls_by_request, label_stages
from src.stage_cost import reconciles


def main(argv=None):

    argv = argv if argv is not None else sys.argv[1:]
    response_path, log_path = argv

    response = json.load(open(response_path))
    trace = response.get("fusion")

    if trace is None:
        print("NO TRACE on the response. Keys:", list(response))
        raise SystemExit(1)

    print("=" * 62)
    print("TRACE (key: 'fusion')")
    print("=" * 62)
    print("  judge_model     :", trace.get("judge_model"))
    print("  analysis_models :", trace.get("analysis_models"))
    print("  prompt_version  :", trace.get("prompt_version"))
    print("  responses       :", len(trace.get("responses", [])), "panel members")

    for member in trace.get("responses", []):
        print(f"      {member['model']:12} {len(member['content'])} chars")

    analysis = trace.get("analysis", {})

    if analysis.get("parse_failed"):
        print("  analysis        : PARSE FAILED -- router silently fell back.")
        print("                    This request is NOT a Fusion measurement.")
    else:
        print("  analysis keys   :", sorted(analysis))

    usage = response["usage"]
    print("  usage           :", usage)

    entries = parse_entries(open(log_path))
    groups = {k: v for k, v in calls_by_request(entries).items() if v}

    if not groups:
        print("\nNo per-stage calls found. Is manifests/envoy-proxy.yaml applied?")
        raise SystemExit(1)

    calls = list(groups.values())[-1]

    print()
    print("=" * 62)
    print("PER-STAGE, recovered from the Envoy access log")
    print("=" * 62)
    for call in label_stages(calls):
        print(f"  {call['stage']:10} {call['model']:12} "
              f"in={call['prompt_tokens']:5} out={call['completion_tokens']:5} "
              f"{call['duration_s']*1000:6.0f}ms")

    print(f"  {'':10} {'SUM':12} "
          f"in={sum(c['prompt_tokens'] for c in calls):5} "
          f"out={sum(c['completion_tokens'] for c in calls):5}")
    print()
    print("  reconciles with the router's aggregate:",
          reconciles(calls, usage))


if __name__ == "__main__":
    main()
