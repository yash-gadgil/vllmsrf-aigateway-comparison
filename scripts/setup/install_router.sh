#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/../.."
export KUBECONFIG="$PWD/kubeconfig"

ROUTER_CHART_VERSION="${ROUTER_CHART_VERSION:-0.3.0}"

ROUTER_VALUES="${ROUTER_VALUES:-manifests/router-values.yaml}"

if [[ ! -f "$ROUTER_VALUES" ]]; then
  echo "ERROR: $ROUTER_VALUES does not exist." >&2
  echo "For the GPU phase, generate it first: make gpu-manifests" >&2
  exit 1
fi

echo "installing router with values: $ROUTER_VALUES"

helm upgrade --install semantic-router \
  oci://ghcr.io/vllm-project/charts/semantic-router \
  --version "$ROUTER_CHART_VERSION" \
  --namespace vllm-semantic-router-system --create-namespace \
  --force-conflicts \
  -f "$ROUTER_VALUES"

kubectl wait --for=condition=Available deployment/semantic-router \
  --namespace vllm-semantic-router-system --timeout=10m

kubectl delete -f manifests/patch-policy.yaml --ignore-not-found

echo "router installed (chart $ROUTER_CHART_VERSION), ext_proc NOT yet wired"
echo "resolved image:"
kubectl get deployment semantic-router -n vllm-semantic-router-system \
  -o jsonpath='{.spec.template.spec.containers[0].image}{"\n"}'
