#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/../.."
export KUBECONFIG="$PWD/kubeconfig"

ENVOY_GATEWAY_VERSION="${ENVOY_GATEWAY_VERSION:-v1.8.2}"
AI_GATEWAY_VERSION="${AI_GATEWAY_VERSION:-v1.0.0}"

helm upgrade --install eg oci://docker.io/envoyproxy/gateway-helm \
  --version "$ENVOY_GATEWAY_VERSION" \
  --namespace envoy-gateway-system --create-namespace \
  -f manifests/envoy-gateway-values.yaml

kubectl wait --for=condition=Available deployment/envoy-gateway \
  --namespace envoy-gateway-system --timeout=5m

helm upgrade --install aieg-crd oci://docker.io/envoyproxy/ai-gateway-crds-helm \
  --version "$AI_GATEWAY_VERSION" \
  --namespace envoy-ai-gateway-system --create-namespace

helm upgrade --install aieg oci://docker.io/envoyproxy/ai-gateway-helm \
  --version "$AI_GATEWAY_VERSION" \
  --namespace envoy-ai-gateway-system --create-namespace

kubectl wait --for=condition=Available deployment/ai-gateway-controller \
  --namespace envoy-ai-gateway-system --timeout=5m

echo "gateway installed (envoy-gateway $ENVOY_GATEWAY_VERSION, ai-gateway $AI_GATEWAY_VERSION)"
