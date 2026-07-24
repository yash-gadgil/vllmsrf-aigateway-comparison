#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/../.."
export KUBECONFIG="$PWD/kubeconfig"

kubectl create configmap stub-openai \
  --from-file=stub_openai.py=scripts/dev/stub_openai.py \
  --dry-run=client -o yaml | kubectl apply -f -

kubectl apply -f manifests/stub-sim.yaml

kubectl rollout restart deployment/panel-a deployment/panel-b
kubectl rollout status deployment/panel-a --timeout=3m
kubectl rollout status deployment/panel-b --timeout=3m

echo "stub panel backends ready"
