import argparse
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.models import MAX_MODEL_LEN, MODELS, validate

READY_TIMEOUT_S = 1800


def default_hf_home():

    workspace = Path("/workspace")

    if workspace.is_dir() and os.access(workspace, os.W_OK):
        return str(workspace / "huggingface")

    return str(Path.home() / "hf-cache")


def bind_host():

    return os.environ.get("HOST", "0.0.0.0")


def log_dir():

    if "LOG_DIR" in os.environ:
        return Path(os.environ["LOG_DIR"])

    workspace = Path("/workspace")

    if workspace.is_dir() and os.access(workspace, os.W_OK):
        return workspace / "logs"

    return Path(__file__).resolve().parents[2] / "runs" / "serve-logs"


LOG_DIR = log_dir()
BIND_HOST = bind_host()


def check_cache() -> None:

    hf_home = os.environ.get("HF_HOME")

    if not hf_home:
        raise SystemExit(
            f"HF_HOME is not set. vLLM would fall back to ~/.cache, which on\n"
            f"RunPod is container-local -- a restarted pod re-downloads every\n"
            f"model -- and which on Lambda sits on an EPHEMERAL root disk that is\n"
            f"destroyed when the instance is terminated.\n"
            f"  export HF_HOME={default_hf_home()}"
        )

    if not Path(hf_home).is_dir():
        raise SystemExit(
            f"HF_HOME={hf_home} does not exist. Run scripts/setup/install_models.sh "
            f"first, or create it on the network volume."
        )

    print(f"HF_HOME={hf_home}")


def launch(model: dict):

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log = open(LOG_DIR / f"{model['served_name']}.log", "w")

    command = [
        "vllm", "serve", model["hf_id"],
        "--revision", model["revision"],
        "--served-model-name", model["served_name"],
        "--port", str(model["port"]),
        "--gpu-memory-utilization", str(model["gpu_memory_utilization"]),
        "--host", BIND_HOST,
        "--max-model-len", str(MAX_MODEL_LEN),
        "--no-enable-prefix-caching",
        "--generation-config", "vllm",
        "--seed", "1",
        "--disable-log-requests"
    ]

    print(f"  starting {model['served_name']} on :{model['port']}", flush=True)

    environment = {**os.environ, "VLLM_HTTP_TIMEOUT_KEEP_ALIVE": "900"}

    return subprocess.Popen(
        command, stdout=log, stderr=subprocess.STDOUT, env=environment
    )


def ready(port: int):

    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
            return r.status == 200
    except (urllib.error.URLError, OSError):
        return False


def wait_for(model: dict, process, deadline: float) -> None:

    while time.time() < deadline:
        if ready(model["port"]):
            print(f"  {model['served_name']} ready", flush=True)
            return

        if process.poll() is not None:
            log = LOG_DIR / f"{model['served_name']}.log"
            raise SystemExit(
                f"{model['served_name']} exited with code {process.returncode} "
                f"before becoming ready; see {log}"
            )

        time.sleep(5)

    raise SystemExit(f"{model['served_name']} did not become ready in time")


def selected(only: list[str] | None):

    if not only:
        return MODELS

    missing = [name for name in only if name not in MODELS]

    if missing:
        raise SystemExit(f"unknown model(s): {', '.join(missing)}. "
                         f"Known: {', '.join(MODELS)}")

    return {name: MODELS[name] for name in only}


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="+",
                        help="serve only these models (smoke testing on small GPUs)")
    args = parser.parse_args()

    models = selected(args.only)

    validate(models)
    check_cache()
    print(f"logs: {LOG_DIR}")
    print(f"binding vLLM to {BIND_HOST}")

    if BIND_HOST == "0.0.0.0":
        print(
            "  WARNING: 0.0.0.0 exposes an UNAUTHENTICATED OpenAI API on every\n"
            "  interface. On a VM with a public IP (Lambda and most clouds) that is\n"
            "  internet-reachable and anyone can spend your GPU. Close 8001-8005 in\n"
            "  the provider firewall, or set HOST=127.0.0.1 if only this host needs\n"
            "  them. See docs/lambda-run.md.",
            flush=True,
        )

    if args.only:
        print(f"SMOKE TEST: serving only {', '.join(models)} -- "
              f"any rates measured here are NOT usable.")

    processes = {}
    deadline = time.time() + READY_TIMEOUT_S

    try:
        for name, model in models.items():
            process = launch(model)
            processes[name] = process
            wait_for(model, process, deadline)

        print("\nall models ready:")
        for name, model in models.items():
            print(f"  {model['served_name']:14} :{model['port']}  {model['hf_id']}")

        print("\nleave this running; Ctrl-C stops every server", flush=True)

        while True:
            for name, process in processes.items():
                if process.poll() is not None:
                    raise SystemExit(
                        f"{name} died mid-run (code {process.returncode}); "
                        f"any measurement after this point is invalid"
                    )
            time.sleep(10)
    except KeyboardInterrupt:
        print("\nstopping model servers", flush=True)
    finally:
        for process in processes.values():
            if process.poll() is None:
                process.terminate()

        deadline = time.time() + 30
        for process in processes.values():
            if process.poll() is None:
                try:
                    process.wait(timeout=max(0, deadline - time.time()))
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
