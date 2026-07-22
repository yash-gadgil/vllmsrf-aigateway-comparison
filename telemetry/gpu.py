import json
import subprocess
import threading
from datetime import datetime, timezone
from pathlib import Path


QUERY_FIELDS = (
    "index",
    "uuid",
    "name",
    "utilization.gpu",
    "memory.used",
    "memory.total",
    "temperature.gpu",
    "clocks.current.sm",
    "clocks.max.sm"
)

NUMERIC_FIELDS = {
    "index",
    "utilization.gpu",
    "memory.used",
    "memory.total",
    "temperature.gpu",
    "clocks.current.sm",
    "clocks.max.sm"
}


def utc_now() -> str:

    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def parse_row(line: str) -> dict:

    values = [value.strip() for value in line.split(",")]
    row = {}

    for field, value in zip(QUERY_FIELDS, values):
        if field in NUMERIC_FIELDS:
            row[field] = int(value) if value.isdigit() else None
        else:
            row[field] = value

    return row


def query_gpus() -> list[dict]:

    result = subprocess.run(
        [
            "nvidia-smi",
            f"--query-gpu={','.join(QUERY_FIELDS)}",
            "--format=csv,noheader,nounits"
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    return [parse_row(line) for line in result.stdout.strip().splitlines() if line]


def inventory() -> list[dict]:

    try:
        return [
            {"index": gpu["index"], "uuid": gpu["uuid"], "name": gpu["name"]}
            for gpu in query_gpus()
        ]
    except (FileNotFoundError, subprocess.CalledProcessError):
        return []


BUSY_UTILISATION = 30


def is_throttled(sample: dict, ratio: float = 0.7, busy_utilisation: int = BUSY_UTILISATION) -> bool:

    for gpu in sample["gpus"]:
        current, maximum = gpu.get("clocks.current.sm"), gpu.get("clocks.max.sm")
        utilisation = gpu.get("utilization.gpu")

        if utilisation is None or utilisation < busy_utilisation:
            continue

        if current and maximum and current < maximum * ratio:
            return True

    return False


def busy_samples(samples: list[dict], busy_utilisation: int = BUSY_UTILISATION) -> list[dict]:

    return [
        sample for sample in samples
        if any((gpu.get("utilization.gpu") or 0) >= busy_utilisation
            for gpu in sample["gpus"])
    ]


class GpuSampler:

    def __init__(self, out_path: Path, interval_s: float = 2.0):

        self.out_path = Path(out_path)
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread = None

    def sample(self) -> dict:

        return {
            "schema_version": 1,
            "timestamp": utc_now(),
            "gpus": query_gpus()
        }

    def _loop(self) -> None:

        self.out_path.parent.mkdir(parents=True, exist_ok=True)

        with self.out_path.open("a") as output:

            while not self._stop.is_set():

                try:
                    output.write(json.dumps(self.sample()) + "\n")
                    output.flush()
                except (FileNotFoundError, subprocess.CalledProcessError):
                    pass

                self._stop.wait(self.interval_s)

    def start(self) -> None:

        if not inventory():
            return

        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:

        self._stop.set()

        if self._thread:
            self._thread.join(timeout=self.interval_s * 2)


def main(argv=None) -> int:

    import argparse
    import signal

    parser = argparse.ArgumentParser(
        description="Continuously sample the GPU until interrupted."
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--interval", type=float, default=2.0)
    args = parser.parse_args(argv)

    if not inventory():
        raise SystemExit("nvidia-smi did not report a GPU")

    stop = threading.Event()

    def request_stop(_signum, _frame):
        stop.set()

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    sampler = GpuSampler(args.out, args.interval)
    sampler.start()
    print(f"sampling GPU every {args.interval:g}s to {args.out}", flush=True)

    try:
        while not stop.wait(1):
            pass
    finally:
        sampler.stop()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
