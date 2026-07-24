#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/../.."
export KUBECONFIG="$PWD/kubeconfig"

kubectl delete -f manifests/patch-policy.yaml --ignore-not-found
sleep 5
echo "router OFF (ext_proc removed)"
