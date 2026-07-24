#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/../.."
export KUBECONFIG="$PWD/kubeconfig"

CLUSTER_NAME="${CLUSTER_NAME:-fusion}"

if kind get clusters 2>/dev/null | grep -qx "$CLUSTER_NAME"; then
  echo "cluster '$CLUSTER_NAME' already exists"
else
  kind create cluster --name "$CLUSTER_NAME" --config manifests/kind-cluster.yaml
fi

kind export kubeconfig --name "$CLUSTER_NAME" --kubeconfig "$KUBECONFIG"
kubectl cluster-info
echo "KUBECONFIG=$KUBECONFIG"
