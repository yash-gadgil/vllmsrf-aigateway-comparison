#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/../.."
export KUBECONFIG="$PWD/kubeconfig"

PANEL_SIM="${PANEL_SIM:-1}"

kubectl apply -f manifests/gateway.yaml

if [ "$PANEL_SIM" = "1" ]; then
  kubectl apply -f manifests/panel-sim.yaml
  kubectl wait --for=condition=Available deployment/panel-a deployment/panel-b \
    --namespace default --timeout=3m
fi

kubectl apply -f manifests/ai-gateway.yaml

echo "waiting for the generated Envoy data plane..."
for _ in $(seq 1 60); do
  DEPLOY="$(kubectl get deploy -n envoy-gateway-system \
    -l gateway.envoyproxy.io/owning-gateway-name=fusion-gateway \
    -o name 2>/dev/null | head -1)"
  [ -n "$DEPLOY" ] && break
  sleep 3
done

if [ -z "${DEPLOY:-}" ]; then
  echo "ERROR: Envoy Gateway never generated a data plane for fusion-gateway" >&2
  kubectl get gateway fusion-gateway -n default -o yaml >&2
  exit 1
fi

kubectl wait --for=condition=Available "$DEPLOY" \
  --namespace envoy-gateway-system --timeout=5m

SVC="$(kubectl get svc -n envoy-gateway-system \
  -l gateway.envoyproxy.io/owning-gateway-name=fusion-gateway \
  -o jsonpath='{.items[0].metadata.name}')"

kubectl get gateway,aigatewayroute,aiservicebackend -n default
echo
echo "Envoy service: $SVC"
echo "Start the port-forward in a SEPARATE terminal, then run 'make recon':"
echo "  (port 18080, not 8080 -- VS Code commonly holds 8080)"
echo "  KUBECONFIG=$KUBECONFIG kubectl port-forward --address 127.0.0.1 \\"
echo "    -n envoy-gateway-system svc/$SVC 18080:80"
