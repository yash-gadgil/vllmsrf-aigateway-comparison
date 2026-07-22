
REVISION_PLACEHOLDER = "placeholder"
MAX_MODEL_LEN = 16384
EXPECTED_VLLM_VERSION = "0.14.1"


class ModelsError(ValueError):
    pass


MODELS = {
    "baseline-14b": {
        "hf_id": "Qwen/Qwen2.5-14B-Instruct",
        "revision": "cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8",
        "role": "baseline",
        "served_name": "baseline-14b",
        "param_size": "14B",
        "port": 8001,
        "gpu_memory_utilization": 0.42
    },
    "panel-a": {
        "hf_id": "Qwen/Qwen2.5-3B-Instruct",
        "revision": "aa8e72537993ba99e69dfaafa59ed015b17504d1",
        "role": "panel",
        "served_name": "panel-a",
        "param_size": "3B",
        "port": 8002,
        "gpu_memory_utilization": 0.14
    },
    "panel-b": {
        "hf_id": "meta-llama/Llama-3.2-3B-Instruct",
        "revision": "0cb88a4f764b7a12671c53f0838cd831a0843b95",
        "role": "panel",
        "served_name": "panel-b",
        "param_size": "3B",
        "port": 8003,
        "gpu_memory_utilization": 0.14
    },
    "judge-7b": {
        "hf_id": "Qwen/Qwen2.5-7B-Instruct",
        "revision": "a09a35458c702b33eeacc393d103063234e8bc28",
        "role": "judge",
        "served_name": "judge-7b",
        "param_size": "7B",
        "port": 8004,
        "gpu_memory_utilization": 0.22
    }
}

GATED = ("meta-llama/Llama-3.2-3B-Instruct",)


def model_by_role(role: str) -> list[dict]:

    return [model for model in MODELS.values() if model["role"] == role]


BYTES_PER_PARAM = 2  # bf16


def parameter_count(model: dict) -> float:

    size = model["param_size"].strip().upper()
    multiplier = {"B": 1e9, "M": 1e6}.get(size[-1])

    if multiplier is None:
        raise ModelsError(f"cannot parse param_size {model['param_size']!r}")

    return float(size[:-1]) * multiplier


def weight_bytes(model: dict) -> float:

    return parameter_count(model) * BYTES_PER_PARAM


def total_weight_bytes(models: dict | None = None) -> float:

    return sum(weight_bytes(m) for m in (models or MODELS).values())


def fits_in_vram(total_vram_bytes: float, models: dict | None = None) -> list[str]:

    problems = []

    for _, model in (models or MODELS).items():
        budget = model["gpu_memory_utilization"] * total_vram_bytes
        weights = weight_bytes(model)

        if weights >= budget * 0.85:
            problems.append(
                f"{model['served_name']}: {weights/1e9:.0f} GB of weights needs more "
                f"than gpu_memory_utilization={model['gpu_memory_utilization']} "
                f"({budget/1e9:.0f} GB) leaves room for, on a "
                f"{total_vram_bytes/1e9:.0f} GB card"
            )

    return problems


def total_memory_fraction(models: dict | None = None) -> float:

    models = MODELS if models is None else models
    return sum(model["gpu_memory_utilization"] for model in models.values())


def validate(models: dict | None = None) -> None:

    models = MODELS if models is None else models

    unpinned = [
        name for name, model in models.items()
        if model["revision"] == REVISION_PLACEHOLDER
    ]

    if unpinned:
        raise ModelsError(
            f"unpinned model revisions: {', '.join(sorted(unpinned))}. "
            f"Run scripts/setup/pin_models.py -- a run against a moving tag is "
            f"not reproducible and its cost numbers cannot be attributed."
        )

    total = total_memory_fraction(models)

    if total > 0.95:
        raise ModelsError(
            f"gpu_memory_utilization sums to {total:.2f}, leave headroom under 0.95"
        )
