#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/../.."
export KUBECONFIG="$PWD/kubeconfig"

PORT="${PORT:-18080}"

SVC=$(kubectl get svc -n envoy-gateway-system \
  -l gateway.envoyproxy.io/owning-gateway-name=fusion-gateway \
  -o jsonpath='{.items[0].metadata.name}' 2>/dev/null)

if [[ -z "$SVC" ]]; then
  echo "ERROR: no Envoy gateway service. Run: make doctor" >&2
  exit 1
fi

echo "forwarding 127.0.0.1:${PORT} -> ${SVC}:80"
echo "leave this running; Ctrl-C stops it"
exec kubectl port-forward -n envoy-gateway-system "svc/$SVC" "${PORT}:80"
