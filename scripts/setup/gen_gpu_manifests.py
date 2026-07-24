import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.models import (
    MAX_MODEL_LEN,
    MODELS,
    model_by_role,
    validate,
)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "manifests" / "gpu"
KIND_NETWORK = "kind"


def host_address(network: str = KIND_NETWORK):

    raw = subprocess.run(
        ["docker", "network", "inspect", network, "--format", "{{json .IPAM.Config}}"],
        capture_output=True, text=True, check=True
    ).stdout.strip()

    for entry in json.loads(raw):
        gateway = entry.get("Gateway", "")

        if gateway and ":" not in gateway:
            return gateway

    raise SystemExit(
        f"no IPv4 gateway on docker network {network!r}; is the kind cluster up?"
    )


def gateway_service() -> str | None:

    probe = subprocess.run(
        ["kubectl", "get", "svc", "-n", "envoy-gateway-system",
         "-l", "gateway.envoyproxy.io/owning-gateway-name=fusion-gateway",
         "-o", "jsonpath={.items[0].metadata.name}"],
        capture_output=True, text=True,
        env={**os.environ, "KUBECONFIG": str(ROOT / "kubeconfig")}
    )

    name = probe.stdout.strip()

    return name or None


def render_router_values(host: str, gateway: str | None):

    panel = model_by_role("panel")
    judge = model_by_role("judge")[0]
    baseline = model_by_role("baseline")[0]

    lines = [
        "image:",
        "  repository: ghcr.io/vllm-project/semantic-router/extproc",
        "  pullPolicy: IfNotPresent",
        '  tag: "latest@sha256:e6188c8567672eb8f39466aa8a2871b9b998e39cf8d7932eb3374f0afdddc930"',
        "",
        "resources:",
        "  limits:",
        '    cpu: "8"',
        "    memory: 6Gi",
        "  requests:",
        '    cpu: "2"',
        "    memory: 2Gi",
        "",
        "strategy:",
        "  type: Recreate",
        "",
        "config:",
        "  listeners:",
        "    - name: http-8899",
        "      address: 0.0.0.0",
        "      port: 8899",
        "      timeout: 600s",
        "",
        "  providers:",
        "    defaults:",
        f"      default_model: {baseline['served_name']}",
        "    models:",
    ]

    for model in MODELS.values():
        name = model["served_name"]
        lines += [
            f'      - name: "{name}"',
            f'        provider_model_id: "{name}"',
            "        api_format: openai",
            "        backend_refs:",
            f'          - name: "{name}"',
            f'            endpoint: "{host}:{model["port"]}"',
            '            protocol: "http"',
            "            weight: 100",
            "            type: chat",
        ]

    lines += [
        "",
        "  routing:",
        "    signals:",
        "      complexity:",
        "        - name: needs_reasoning",
        "          threshold: 0.007",
        "          description: Escalate multi-step reasoning or synthesis-heavy prompts.",
        "          hard:",
        "            candidates:",
        "              - solve this step by step",
        "              - compare multiple tradeoffs",
        "              - analyze the root cause",
        "              - prove this rigorously",
        "              - design and justify an approach",
        "          easy:",
        "            candidates:",
        "              - answer briefly",
        "              - quick summary",
        "              - simple rewrite",
        "              - what is the definition of",
        "",
        "    modelCards:",
    ]

    for model in MODELS.values():
        lines += [
            f"      - name: {model['served_name']}",
            f"        param_size: {model['param_size']}",
            f"        context_window_size: {MAX_MODEL_LEN}",
            f"        description: {model['role']} model ({model['hf_id']}).",
            "        capabilities: [chat, reasoning]",
            "        quality_score: 0.80",
            "        modality: ar",
            f"        tags: [{model['role']}]",
        ]

    lines += [
        "",
        "    decisions:",
        '      - name: "fusion-deliberation"',
        '        description: "Panel-judge-synthesis."',
        "        priority: 165",
        "        rules:",
        "          operator: AND",
        "          conditions:",
        "            - type: complexity",
        '              name: "needs_reasoning:hard"',
        "        modelRefs:",
    ]

    for model in panel:
        lines += [
            f"          - model: {model['served_name']}",
            "            use_reasoning: true",
            f"            weight: {1.0 / len(panel):.2f}",
        ]

    lines += [
        "        algorithm:",
        "          type: fusion",
        "          fusion:",
        f"            model: {judge['served_name']}",
        "            analysis_models:",
    ]

    for model in panel:
        lines.append(f"              - {model['served_name']}")

    lines += [
        f"            max_concurrent: {len(panel)}",
        "            max_completion_tokens: 1024",
        "            round_timeout_seconds: 300",
        "            temperature: 0",
        f"            min_successful_responses: {len(panel)}",
        "            on_error: fail",
        "            include_analysis: true",
        "            include_intermediate_responses: true",
        "            judge_prompt_version: fusion-v1",
        "",
        "  global:",
        "    router:",
        "      strategy: priority",
        "      auto_model_names:",
        '        - "vllm-sr/auto"',
        '        - "auto"',
        "",
        "    stores:",
        "      semantic_cache:",
        "        enabled: false",
        "",
        "    integrations:",
        "      looper:",
        f"        endpoint: http://{gateway or 'GATEWAY_SERVICE_NOT_RESOLVED'}"
        ".envoy-gateway-system.svc.cluster.local:80/v1/chat/completions",
        "        timeout_seconds: 600",
        "        fusion:",
        "          model_names:",
        '            - "vllm-sr/fusion"',
        "",
    ]

    return "\n".join(lines)


def render_ai_gateway(host: str):

    lines = []

    for model in MODELS.values():
        name = model["served_name"]
        lines += [
            "apiVersion: gateway.envoyproxy.io/v1alpha1",
            "kind: Backend",
            "metadata:",
            f"  name: {name}",
            "  namespace: default",
            "spec:",
            "  endpoints:",
            "    - ip:",
            f"        address: {host}",
            f"        port: {model['port']}",
            "---",
        ]

    for model in MODELS.values():
        name = model["served_name"]
        lines += [
            "apiVersion: aigateway.envoyproxy.io/v1beta1",
            "kind: AIServiceBackend",
            "metadata:",
            f"  name: {name}",
            "  namespace: default",
            "spec:",
            "  schema:",
            "    name: OpenAI",
            "  backendRef:",
            f"    name: {name}",
            "    kind: Backend",
            "    group: gateway.envoyproxy.io",
            "---",
        ]

    lines += [
        "apiVersion: aigateway.envoyproxy.io/v1beta1",
        "kind: AIGatewayRoute",
        "metadata:",
        "  name: fusion-route",
        "  namespace: default",
        "spec:",
        "  parentRefs:",
        "    - name: fusion-gateway",
        "      kind: Gateway",
        "      group: gateway.networking.k8s.io",
        "  llmRequestCosts:",
        "    - metadataKey: input_tokens",
        "      type: InputToken",
        "    - metadataKey: output_tokens",
        "      type: OutputToken",
        "    - metadataKey: total_tokens",
        "      type: TotalToken",
        "  rules:",
    ]

    judge = model_by_role("judge")[0]
    baseline = model_by_role("baseline")[0]

    routes = [(m["served_name"], m["served_name"]) for m in MODELS.values()]
    routes += [
        ("vllm-sr/fusion", judge["served_name"]),
        ("vllm-sr/auto", baseline["served_name"]),
    ]

    for match_value, backend in routes:
        lines += [
            "    - matches:",
            "        - headers:",
            "            - type: Exact",
            "              name: x-ai-eg-model",
            f"              value: {match_value}",
            "      backendRefs:",
            f"        - name: {backend}",
        ]

    return "\n".join(lines) + "\n"


def main():

    validate()

    host = host_address()
    gateway = gateway_service()
    OUT.mkdir(parents=True, exist_ok=True)

    (OUT / "router-values.yaml").write_text(render_router_values(host, gateway))
    (OUT / "ai-gateway.yaml").write_text(render_ai_gateway(host))

    print(f"host address (kind bridge gateway): {host}")
    print(f"gateway service: {gateway or 'NOT RESOLVED'}")
    print(f"wrote {OUT}/router-values.yaml")
    print(f"wrote {OUT}/ai-gateway.yaml")
    print()
    print("Models:")
    for model in MODELS.values():
        print(f"  {model['served_name']:14} :{model['port']}  "
              f"{model['role']:9} {model['hf_id']}")

    if not gateway:
        print()
        print("WARNING: could not resolve the Envoy gateway service. Bring the")
        print("gateway up (make gateway-up) and re-run, or every Fusion request")
        print("will fail with connection refused from the looper.")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
