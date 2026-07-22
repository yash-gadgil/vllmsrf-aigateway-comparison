import math

Z_95 = 1.959963984540054

CANDIDATE = "candidate"
BASELINE = "baseline"
TIE = "tie"

NONINFERIORITY_MARGIN = 0.05


def wilson_interval(successes: float, total: int, z: float = Z_95):

    if total == 0:
        return (None, None)

    proportion = successes / total
    denominator = 1 + z * z / total
    centre = proportion + z * z / (2 * total)
    spread = z * math.sqrt(
        proportion * (1 - proportion) / total + z * z / (4 * total * total)
    )

    return (
        max(0.0, (centre - spread) / denominator),
        min(1.0, (centre + spread) / denominator)
    )


def tally(outcomes: list[str]):

    return {
        CANDIDATE: outcomes.count(CANDIDATE),
        BASELINE: outcomes.count(BASELINE),
        TIE: outcomes.count(TIE)
    }


def win_rate(outcomes: list[str]):

    counts = tally(outcomes)
    total = len(outcomes)

    successes = counts[CANDIDATE] + 0.5 * counts[TIE]
    rate = successes / total if total else None
    low, high = wilson_interval(successes, total)

    return {
        "n": total,
        "wins": counts[CANDIDATE],
        "losses": counts[BASELINE],
        "ties": counts[TIE],
        "win_rate": rate,
        "ci_low": low,
        "ci_high": high,
        "beats_baseline": low is not None and low > 0.5,
        "not_worse_than_baseline": low is not None and low > 0.5 - NONINFERIORITY_MARGIN
    }


def by_subcategory(rows: list[dict]):

    grouped = {}

    for row in rows:
        grouped.setdefault(row["subcategory"], []).append(row["outcome"])

    return {name: win_rate(outcomes) for name, outcomes in sorted(grouped.items())}


def summarize(rows: list[dict]):

    return {
        "overall": win_rate([row["outcome"] for row in rows]),
        "by_subcategory": by_subcategory(rows)
    }
