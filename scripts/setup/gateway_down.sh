#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/../.."
export KUBECONFIG="$PWD/kubeconfig"

kubectl delete -f manifests/ai-gateway.yaml --ignore-not-found
kubectl delete -f manifests/panel-sim.yaml --ignore-not-found
kubectl delete -f manifests/gateway.yaml --ignore-not-found
echo "gateway objects removed"
