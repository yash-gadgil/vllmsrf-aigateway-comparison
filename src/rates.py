import json
from pathlib import Path

RATES_SCHEMA_VERSION = 1

MODEL_RATE_KEYS = ("prefill_gpu_seconds_per_token", "decode_gpu_seconds_per_token")
ENVIRONMENT_KEYS = ("gpu_name", "gpu_count", "driver_version", "vllm_version")


class RatesError(ValueError):
    pass


def validate_rates(document: dict) -> dict:

    version = document.get("schema_version")

    if version != RATES_SCHEMA_VERSION:
        raise RatesError(
            f"rates has schema_version {version!r}, expected {RATES_SCHEMA_VERSION}"
        )

    environment = document.get("environment", {})

    for key in ENVIRONMENT_KEYS:
        if key not in environment:
            raise RatesError(f"rates.environment is missing {key}")

    models = document.get("models")

    if not isinstance(models, dict) or not models:
        raise RatesError("rates.models must be a non-empty object")

    for name, rate in models.items():
        for key in MODEL_RATE_KEYS:

            if key not in rate:
                raise RatesError(f"rates.models[{name!r}] is missing {key}")

            if not isinstance(rate[key], (int, float)) or rate[key] <= 0:
                raise RatesError(
                    f"rates.models[{name!r}].{key} must be a positive number"
                )

    return document


def load_rates(path: Path) -> dict:

    return validate_rates(json.loads(path.read_text()))["models"]
