#!/bin/bash
set -uo pipefail

cd "$(dirname "$0")/../.."
export KUBECONFIG="$PWD/kubeconfig"

PORT="${PORT:-18080}"
OUT="${OUT:-runs/rehearsal}"
LIMIT="${LIMIT:-6}"
MAX_TOKENS="${MAX_TOKENS:-128}"
SINGLE_MODEL="${SINGLE_MODEL:-panel-a}"

SVC=$(kubectl get svc -n envoy-gateway-system \
  -l gateway.envoyproxy.io/owning-gateway-name=fusion-gateway \
  -o jsonpath='{.items[0].metadata.name}' 2>/dev/null)

if [[ -z "$SVC" ]]; then
  echo "ERROR: no Envoy gateway service. Run: make doctor" >&2
  exit 1
fi

rm -rf "$OUT"
mkdir -p "$OUT"

PF=""; CAP=""
cleanup() {
  [[ -n "$PF"  ]] && kill "$PF"  2>/dev/null
  [[ -n "$CAP" ]] && kill "$CAP" 2>/dev/null
  return 0
}
trap cleanup EXIT

echo "== port-forward 127.0.0.1:${PORT} -> ${SVC}:80"
kubectl port-forward -n envoy-gateway-system "svc/$SVC" "${PORT}:80" \
  >/tmp/rehearse-pf.log 2>&1 &
PF=$!

for _ in $(seq 1 25); do
  curl -s -m 2 -o /dev/null "http://127.0.0.1:${PORT}/" && break
  sleep 1
done

echo "== capturing the access log DURING the run (not after)"
kubectl logs -n envoy-gateway-system \
  -l gateway.envoyproxy.io/owning-gateway-name=fusion-gateway \
  -c envoy -f > "$OUT/access.log" 2>/dev/null &
CAP=$!
sleep 3

echo "== harness: ${LIMIT} prompts x 3 policies"
uv run python -m src.harness \
  --out-dir "$OUT" \
  --single-model "$SINGLE_MODEL" \
  --prompt-limit "$LIMIT" \
  --max-tokens "$MAX_TOKENS" \
  --allow-dirty
STATUS=$?

sleep 5
kill "$CAP" 2>/dev/null
CAP=""

echo
echo "== access log: $(wc -l < "$OUT/access.log") entries"
echo "== validating"
uv run python -m analysis.validate "$OUT" --expected-prompts "$LIMIT"
VALID=$?

echo
if [[ $STATUS -eq 0 && $VALID -eq 0 ]]; then
  echo "REHEARSAL PASSED -- the whole path works on this machine."
else
  echo "REHEARSAL FAILED (harness=$STATUS validate=$VALID). Run: make doctor"
fi

exit $(( STATUS != 0 || VALID != 0 ))
