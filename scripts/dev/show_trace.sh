#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/../.."
export KUBECONFIG="$PWD/kubeconfig"

PORT="${PORT:-18080}"
PROMPT="${1:-Write a function to reverse a linked list and explain the tradeoffs.}"

SVC=$(kubectl get svc -n envoy-gateway-system \
  -l gateway.envoyproxy.io/owning-gateway-name=fusion-gateway \
  -o jsonpath='{.items[0].metadata.name}' 2>/dev/null)

if [[ -z "$SVC" ]]; then
  echo "ERROR: no Envoy gateway service found." >&2
  echo "The gateway is not up. Run: make doctor" >&2
  exit 1
fi

pkill -f "port-forward.*${PORT}" 2>/dev/null || true
sleep 1
kubectl port-forward -n envoy-gateway-system "svc/$SVC" "${PORT}:80" >/tmp/pf-trace.log 2>&1 &
PF=$!
trap 'kill $PF 2>/dev/null || true' EXIT

for _ in $(seq 1 20); do
  curl -s -m 2 -o /dev/null "http://127.0.0.1:${PORT}/" && break
  sleep 1
done

RESP=$(mktemp)
STATUS=$(curl -sS -m 300 -X POST "http://127.0.0.1:${PORT}/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -w '%{http_code}' \
  -d "$(python3 -c '
import json,sys
print(json.dumps({"model":"vllm-sr/fusion","max_tokens":256,"temperature":0,
                  "messages":[{"role":"user","content":sys.argv[1]}]}))' "$PROMPT")" \
  -o "$RESP" 2>/dev/null) || STATUS="000"

if [[ "$STATUS" != "200" ]] || [[ ! -s "$RESP" ]]; then
  echo "ERROR: the Fusion request failed (HTTP $STATUS)." >&2
  echo >&2
  if [[ -s "$RESP" ]]; then
    echo "Response body:" >&2
    head -c 800 "$RESP" >&2
    echo >&2
  else
    echo "Empty response body -- nothing answered on port ${PORT}." >&2
  fi
  echo >&2
  echo "Run: make doctor" >&2
  exit 1
fi

sleep 3

POD=$(kubectl get pod -n envoy-gateway-system \
  -l gateway.envoyproxy.io/owning-gateway-name=fusion-gateway \
  -o jsonpath='{.items[0].metadata.name}')
LOG=$(mktemp)
kubectl logs -n envoy-gateway-system "$POD" -c envoy --tail=40 > "$LOG" 2>&1

uv run python scripts/dev/show_trace.py "$RESP" "$LOG"
