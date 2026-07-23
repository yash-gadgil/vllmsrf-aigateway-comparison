import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.analyze import POLICY_ORDER

DPI = 160

POLICY_LABELS = {
    "F0": "F0 single model",
    "F1": "F1 always Fusion",
    "F2": "F2 router decides"
}

STAGE_ORDER = ("panel", "judge", "synthesis")
STAGE_COLORS = {"panel": "#293681", "judge": "#BE1A1A", "synthesis": "#17433F"}


def save(figure, out_dir: Path, name: str) -> Path:

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.png"
    figure.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(figure)

    return path


def policy_comparison(summary: dict, out_dir: Path):

    policies = [p for p in POLICY_ORDER if p in summary]

    if not policies:
        return None

    costs = [summary[p]["mean_gpu_seconds"] for p in policies]

    if any(cost is None for cost in costs):
        return None

    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4.5))

    left.bar([POLICY_LABELS[p] for p in policies], costs, color="#4C72B0")
    left.set_ylabel("mean GPU-seconds per request")
    left.set_title("Cost")

    latencies = [summary[p]["mean_client_latency_s"] for p in policies]

    if all(value is not None for value in latencies):
        right.bar([POLICY_LABELS[p] for p in policies], latencies, color="#DD8452")
        right.set_ylabel("mean client latency (s)")
        right.set_title("Latency")
    else:
        right.text(0.5, 0.5, "no latency data", ha="center", va="center")
        right.set_axis_off()

    for axis in (left, right):
        axis.tick_params(axis="x", rotation=15)

    figure.suptitle("Cost and latency by routing policy")

    return save(figure, out_dir, "01-policy-comparison")


def stage_latency(decompositions: list[dict], out_dir: Path):

    timed = [d for d in decompositions if d.get("timed")]

    if not timed:
        return None

    means = {
        "panel": sum(d["panel_concurrent_s"] for d in timed) / len(timed),
        "judge": sum(d["judge_s"] for d in timed) / len(timed),
        "synthesis": sum(d["synthesis_s"] for d in timed) / len(timed)
    }

    figure, axis = plt.subplots(figsize=(9, 2.6))
    left = 0.0

    for stage in STAGE_ORDER:
        axis.barh([0], [means[stage]], left=[left],
                  color=STAGE_COLORS[stage], label=stage)
        left += means[stage]

    axis.set_yticks([])
    axis.set_xlabel("seconds")
    axis.set_title(
        f"Mean Fusion latency by stage (n={len(timed)}); "
        "panel is concurrent, judge and synthesis are sequential"
    )
    axis.legend(loc="upper right", ncol=3)

    return save(figure, out_dir, "02-stage-latency")


def stage_cost(breakdowns: list[dict], out_dir: Path):

    if not breakdowns:
        return None

    totals = {}

    for breakdown in breakdowns:
        for stage in breakdown["stages"]:
            totals.setdefault(stage["stage"], []).append(stage["gpu_seconds"])

    if not totals:
        return None

    stages = [s for s in STAGE_ORDER if s in totals]
    means = [sum(totals[s]) / len(breakdowns) for s in stages]

    figure, axis = plt.subplots(figsize=(7, 4.5))
    axis.bar(stages, means, color=[STAGE_COLORS[s] for s in stages])
    axis.set_ylabel("mean GPU-seconds per Fusion request")
    axis.set_title(
        "Where a Fusion request's cost goes (panel members summed, not maxed)"
    )

    return save(figure, out_dir, "03-stage-cost")


def quality_vs_cost(points: list[dict], out_dir: Path,
                    baseline_cost: float | None = None,
                    margin: float = 0.05):

    usable = [p for p in points if p.get("win_rate") is not None
              and p.get("mean_gpu_seconds") is not None]

    if not usable:
        return None

    figure, axis = plt.subplots(figsize=(8, 5.5))

    if baseline_cost:
        axis.axvspan(0, baseline_cost, ymin=0, ymax=1, color="#558467", alpha=0.07)
        axis.axvline(baseline_cost, linestyle="-", linewidth=1.4, color="#D0311E")
        axis.annotate(
            f"baseline cost\n({baseline_cost:.3f} GPU-s)",
            (baseline_cost, 0.03), xytext=(4, 0), textcoords="offset points",
            fontsize=8, color="#D0311E", va="bottom"
        )

    for point in usable:
        low, high = point.get("ci_low"), point.get("ci_high")
        yerr = None

        if low is not None and high is not None:
            yerr = [[point["win_rate"] - low], [high - point["win_rate"]]]

        axis.errorbar(
            [point["mean_gpu_seconds"]], [point["win_rate"]],
            yerr=yerr, fmt="o", capsize=4, markersize=9, label=point["label"]
        )

    axis.axhline(0.5, linestyle="--", linewidth=1, color="grey")
    axis.axhline(0.5 - margin, linestyle=":", linewidth=1, color="grey")
    axis.annotate("parity", (0.995, 0.5), xycoords=("axes fraction", "data"),  # type: ignore[arg-type]
                  fontsize=8, color="grey", ha="right", va="bottom")
    axis.annotate(f"non-inferiority margin ({margin:.0%})",
                  (0.995, 0.5 - margin), xycoords=("axes fraction", "data"),  # type: ignore[arg-type]
                  fontsize=8, color="grey", ha="right", va="top")

    axis.set_xlabel("mean GPU-seconds per request  (left is cheaper)")
    axis.set_ylabel("win rate vs baseline  (higher is better)")
    axis.set_ylim(0, 1)

    if baseline_cost:
        right = max([p["mean_gpu_seconds"] for p in usable] + [baseline_cost])
        axis.set_xlim(0, right * 1.12)

    axis.set_title("Answer quality against cost, relative to the single-model baseline")
    axis.legend(loc="upper left")

    return save(figure, out_dir, "04-quality-vs-cost")


def ttft(rows_by_policy: dict, out_dir: Path):

    series = {}

    for policy, rows in rows_by_policy.items():
        values = [r["ttft_s"] for r in rows if r.get("ttft_s") is not None]

        if values:
            series[policy] = values

    if not series:
        return None

    policies = [p for p in POLICY_ORDER if p in series]

    figure, axis = plt.subplots(figsize=(7.5, 5))
    axis.boxplot([series[p] for p in policies],
                 tick_labels=[POLICY_LABELS[p] for p in policies])
    axis.set_ylabel("time to first token (s)")
    axis.set_title("Time to first token: Fusion cannot emit before the judge returns")
    axis.tick_params(axis="x", rotation=15)

    return save(figure, out_dir, "05-ttft")


def gating(counts: dict, out_dir: Path):

    if not counts or not sum(counts.values()):
        return None

    labels = list(counts)
    figure, axis = plt.subplots(figsize=(6.5, 4.5))
    axis.bar(labels, [counts[k] for k in labels], color="#4274D9")
    axis.set_ylabel("requests")
    axis.set_title("What the router chose under F2 (auto)")

    return save(figure, out_dir, "06-gating")


def token_accounting(pairs: list[dict], out_dir: Path):

    usable = [p for p in pairs if p.get("router_total") and p.get("envoy_total")]

    if not usable:
        return None

    figure, axis = plt.subplots(figsize=(6, 6))
    router = [p["router_total"] for p in usable]
    envoy = [p["envoy_total"] for p in usable]

    axis.scatter(router, envoy, s=18, alpha=0.6)
    limit = max(max(router), max(envoy)) * 1.05
    axis.plot([0, limit], [0, limit], linestyle="--", color="grey", linewidth=1)
    axis.set_xlim(0, limit)
    axis.set_ylim(0, limit)
    axis.set_xlabel("router-reported total tokens")
    axis.set_ylabel("tokens metered by Envoy across all upstream calls")
    axis.set_title("Does the gateway see the whole Fusion request?")

    return save(figure, out_dir, "07-token-accounting")


def render_all(bundle: dict, out_dir: Path) -> dict:

    renderers = [
        ("policy_comparison", lambda: policy_comparison(bundle.get("summary", {}), out_dir)),
        ("stage_latency", lambda: stage_latency(bundle.get("decompositions", []), out_dir)),
        ("stage_cost", lambda: stage_cost(bundle.get("stage_breakdowns", []), out_dir)),
        ("quality_vs_cost", lambda: quality_vs_cost(
            bundle.get("quality_points", []), out_dir,
            bundle.get("baseline_cost"))),
        ("ttft", lambda: ttft(bundle.get("timing_rows_by_policy", {}), out_dir)),
        ("gating", lambda: gating(bundle.get("gating_counts", {}), out_dir)),
        ("token_accounting", lambda: token_accounting(bundle.get("token_pairs", []), out_dir))
    ]

    written, skipped = {}, []

    for name, render in renderers:
        path = render()

        if path is None:
            skipped.append(name)
        else:
            written[name] = str(path)

    manifest = {"written": written, "skipped": skipped}
    (out_dir / "figures.json").write_text(json.dumps(manifest, indent=2))

    return manifest
