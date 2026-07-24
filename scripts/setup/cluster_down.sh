#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/../.."
CLUSTER_NAME="${CLUSTER_NAME:-fusion}"

kind delete cluster --name "$CLUSTER_NAME"
rm -f "$PWD/kubeconfig"
echo "cluster '$CLUSTER_NAME' deleted"
