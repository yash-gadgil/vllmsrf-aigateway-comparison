import json
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.models import (
    BYTES_PER_PARAM,
    GATED,
    MODELS,
    fits_in_vram,
    total_memory_fraction,
    total_weight_bytes,
    validate,
)

HF_API = "https://huggingface.co/api/models/{hf_id}/revision/{revision}"

JUDGE_PARAMS = 24e9
MIN_GPU_GIB = 75.0
SUPPORTED_GPU_NAMES = ("A100",)


class Check:

    def __init__(self):
        self.failures = []

    def ok(self, label: str, detail: str = ""):
        print(f"  PASS  {label}{'  ' + detail if detail else ''}")

    def fail(self, label: str, detail: str):
        print(f"  FAIL  {label}\n          {detail}")
        self.failures.append(label)


def check_gpu(check: Check) -> float:

    if not shutil.which("nvidia-smi"):
        check.fail("gpu present", "nvidia-smi not found; this is not a GPU pod")
        return 0.0

    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,memory.used",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True
    ).stdout.strip().splitlines()

    if len(out) != 1:
        check.fail(
            "exactly one GPU",
            f"found {len(out)} cards; this experiment and its memory fractions "
            f"are defined for one dedicated A100 80 GB"
        )
    else:
        check.ok("exactly one GPU")

    name, total_mb, used_mb = [f.strip() for f in out[0].split(",")]
    total_gb = float(total_mb) / 1024

    check.ok("gpu present", f"{name}, {total_gb:.0f} GiB, {len(out)} card(s)")

    if not any(supported in name for supported in SUPPORTED_GPU_NAMES):
        check.fail(
            "supported GPU",
            f"{name} is not the A100 target; remeasure/redefine the experiment "
            f"before using another accelerator"
        )
    elif total_gb < MIN_GPU_GIB:
        check.fail(
            "supported GPU",
            f"{name} has only {total_gb:.0f} GiB; the four-server layout requires "
            f"the 80 GB variant"
        )
    else:
        check.ok("supported GPU", f"{name}, {total_gb:.0f} GiB")

    if float(used_mb) > 1024:
        check.fail("gpu is idle",
                   f"{float(used_mb)/1024:.1f} GiB already in use; rates measured "
                   f"here would include another tenant's load")
    else:
        check.ok("gpu is idle")

    return total_gb


def check_capacity(check: Check, total_gb: float) -> None:

    if total_gb == 0:
        return

    needed_gb = total_weight_bytes() / 1e9

    if needed_gb > total_gb * 0.85:
        check.fail(
            "models fit on one card",
            f"weights alone need ~{needed_gb:.0f} GB of {total_gb:.0f} GB. "
            f"Serve the baseline and the panel in two phases instead."
        )
    else:
        check.ok("models fit on one card",
                 f"~{needed_gb:.0f} GB weights of {total_gb:.0f} GB")

    problems = fits_in_vram(total_gb * 1e9)

    if problems:
        for problem in problems:
            check.fail("per-model VRAM budget", problem)
    else:
        check.ok("per-model VRAM budget",
                 f"all {len(MODELS)} fit their gpu_memory_utilization share")


def check_pins(check: Check) -> None:

    try:
        validate()
        check.ok("model revisions pinned", f"gpu fraction {total_memory_fraction():.2f}")
    except Exception as exc:
        check.fail("model revisions pinned", str(exc))


def check_reachable(check: Check, token: str | None) -> None:

    for name, model in MODELS.items():
        url = HF_API.format(hf_id=model["hf_id"], revision=model["revision"])
        request = urllib.request.Request(url)

        if token:
            request.add_header("Authorization", f"Bearer {token}")

        try:
            urllib.request.urlopen(request, timeout=20).read(1)
            check.ok(f"reachable: {name}")
        except urllib.error.HTTPError as exc:
            hint = ""

            if exc.code in (401, 403):
                hint = (" -- gated repo: accept the licence on the model page "
                        "and export HF_TOKEN" if model["hf_id"] in GATED
                        else " -- check HF_TOKEN")

            check.fail(f"reachable: {name}", f"HTTP {exc.code}{hint}")
        except Exception as exc:
            check.fail(f"reachable: {name}", str(exc))


def check_disk(check: Check) -> None:

    import os

    target = Path(os.environ.get("HF_HOME") or Path.home() / ".cache")

    while not target.exists() and target != target.parent:
        target = target.parent

    usage = shutil.disk_usage(target)
    free_gb = usage.free / 1e9

    experiment_gb = total_weight_bytes() / 1e9
    judge_gb = JUDGE_PARAMS * BYTES_PER_PARAM / 1e9
    needed_gb = (experiment_gb + judge_gb) * 1.3

    if free_gb < needed_gb:
        check.fail(
            "disk space",
            f"{free_gb:.0f} GB free on {target}, need ~{needed_gb:.0f} GB "
            f"({experiment_gb:.0f} GB experiment + {judge_gb:.0f} GB judge + 30%)"
        )
    else:
        check.ok("disk space",
                 f"{free_gb:.0f} GB free on {target}, need ~{needed_gb:.0f} GB")


def check_docker(check: Check) -> None:

    if not shutil.which("docker"):
        check.fail("docker available",
                   "no docker binary; kind cannot run here -- see docs/runpod-run.md "
                   "'if Docker is unavailable'")
        return

    probe = subprocess.run(["docker", "info"], capture_output=True, text=True)

    if probe.returncode != 0:
        check.fail("docker available",
                   f"docker present but the daemon is not usable: "
                   f"{probe.stderr.strip().splitlines()[-1] if probe.stderr.strip() else 'unknown'}")
        return

    check.ok("docker available")


def check_host_tools(check: Check) -> None:

    missing = [
        command for command in ("kind", "kubectl", "helm")
        if not shutil.which(command)
    ]

    if missing:
        check.fail(
            "Kubernetes host tools",
            f"missing {', '.join(missing)}; run `make install-host-tools`, "
            f"then ensure ~/.local/bin is on PATH"
        )
    else:
        check.ok("Kubernetes host tools", "kind, kubectl, helm")


def check_vllm(check: Check) -> None:

    from src.models import EXPECTED_VLLM_VERSION

    try:
        import vllm
    except ImportError:
        check.fail(
            "vLLM version",
            f"vLLM is not installed in this environment; install exactly "
            f"vllm=={EXPECTED_VLLM_VERSION}"
        )
        return

    if vllm.__version__ != EXPECTED_VLLM_VERSION:
        check.fail(
            "vLLM version",
            f"found {vllm.__version__}, expected {EXPECTED_VLLM_VERSION}"
        )
        return

    check.ok("vLLM version", vllm.__version__)


def check_context_fits(check: Check) -> None:

    from src.models import MAX_MODEL_LEN

    root = Path(__file__).resolve().parents[2]
    prompts = root / "prompts" / "prompts.jsonl"

    if not prompts.exists():
        return

    panel_count = len([m for m in MODELS.values() if m["role"] == "panel"])
    max_completion = 512
    template_overhead = 250

    worst = max(len(json.loads(line)["text"]) for line in prompts.open()) / 4.0
    judge_input = worst + panel_count * max_completion + template_overhead
    needed = judge_input + max_completion

    if needed > MAX_MODEL_LEN:
        check.fail(
            "prompts fit the context window",
            f"longest prompt drives the judge to ~{needed:.0f} tokens, over "
            f"max-model-len {MAX_MODEL_LEN}. Raise MAX_MODEL_LEN in "
            f"scripts/serve/serve_all.py or shorten the prompt set."
        )
    else:
        check.ok("prompts fit the context window",
                 f"worst case ~{needed:.0f} of {MAX_MODEL_LEN} tokens")


def check_prompts(check: Check) -> None:

    root = Path(__file__).resolve().parents[2]
    prompts = root / "prompts" / "prompts.jsonl"
    meta = root / "prompts" / "prompts.meta.json"

    if not prompts.exists():
        check.fail("prompts present", f"{prompts} missing; run make prompts")
        return

    count = sum(1 for _ in prompts.open())

    if meta.exists():
        recorded = json.loads(meta.read_text()).get("count")

        if recorded is not None and recorded != count:
            check.fail("prompts present",
                       f"{count} lines but metadata records {recorded}")
            return

    check.ok("prompts present", f"{count} prompts")


def main():

    import argparse
    import os

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--topology",
        choices=("split", "all-on-pod"),
        default="split",
        help="RunPod does not support nested Docker; split keeps kind on the "
             "controller laptop",
    )
    args = parser.parse_args()

    print("preflight\n")
    check = Check()

    total_gb = check_gpu(check)
    check_capacity(check, total_gb)
    check_disk(check)
    if args.topology == "all-on-pod":
        check_docker(check)
        check_host_tools(check)
    else:
        check.ok("topology", "split: Docker/kind runs on the controller")
    check_vllm(check)
    check_pins(check)
    check_prompts(check)
    check_context_fits(check)
    check_reachable(check, os.environ.get("HF_TOKEN"))

    if check.failures:
        print(f"\n{len(check.failures)} check(s) failed: "
              f"{', '.join(check.failures)}")
        print("Fix these BEFORE starting any server. The meter is running.")
        return 1

    print("\nall checks passed")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
