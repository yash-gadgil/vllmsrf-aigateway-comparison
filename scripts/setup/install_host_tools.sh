#!/bin/bash
set -euo pipefail

KIND_VERSION="${KIND_VERSION:-v0.27.0}"
KUBECTL_VERSION="${KUBECTL_VERSION:-v1.32.2}"
HELM_VERSION="${HELM_VERSION:-v3.17.2}"
BIN_DIR="${BIN_DIR:-$HOME/.local/bin}"

case "$(uname -m)" in
  x86_64) ARCH=amd64 ;;
  aarch64|arm64) ARCH=arm64 ;;
  *) echo "unsupported architecture: $(uname -m)" >&2; exit 1 ;;
esac

mkdir -p "$BIN_DIR"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

curl -fL --retry 3 \
  "https://kind.sigs.k8s.io/dl/${KIND_VERSION}/kind-linux-${ARCH}" \
  -o "$TMP_DIR/kind"
curl -fL --retry 3 \
  "https://dl.k8s.io/release/${KUBECTL_VERSION}/bin/linux/${ARCH}/kubectl" \
  -o "$TMP_DIR/kubectl"
curl -fL --retry 3 \
  "https://get.helm.sh/helm-${HELM_VERSION}-linux-${ARCH}.tar.gz" \
  -o "$TMP_DIR/helm.tar.gz"
tar -xzf "$TMP_DIR/helm.tar.gz" -C "$TMP_DIR"

install -m 0755 "$TMP_DIR/kind" "$BIN_DIR/kind"
install -m 0755 "$TMP_DIR/kubectl" "$BIN_DIR/kubectl"
install -m 0755 "$TMP_DIR/linux-${ARCH}/helm" "$BIN_DIR/helm"

echo "installed under $BIN_DIR:"
"$BIN_DIR/kind" version
"$BIN_DIR/kubectl" version --client
"$BIN_DIR/helm" version --short
echo
echo "Add this to the current shell if needed:"
echo "  export PATH=\"$BIN_DIR:\$PATH\""
