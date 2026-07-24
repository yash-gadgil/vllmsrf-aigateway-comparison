#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/../.."
export KUBECONFIG="$PWD/kubeconfig"

kubectl apply -f manifests/patch-policy.yaml
kubectl wait --for=condition=Available deployment/semantic-router \
  --namespace vllm-semantic-router-system --timeout=5m

sleep 5
kubectl get envoypatchpolicy -n default
echo "router ON (ext_proc wired)"
