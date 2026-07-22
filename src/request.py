from enum import Enum


class Policy(Enum):
    F0 = "F0"
    F1 = "vllm-sr/fusion"
    F2 = "vllm-sr/auto"


def build_request(
    policy: Policy,
    prompt: str,
    single_model: str,
    max_tokens: int,
    seed: int = 1,
    temperature: float = 0,
    stream: bool = False,
) -> dict:

    return {
        "model": single_model if policy == Policy.F0 else policy.value,
        "max_tokens": max_tokens,
        "seed": seed,
        "temperature": temperature,
        "stream": stream,
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ]
    }