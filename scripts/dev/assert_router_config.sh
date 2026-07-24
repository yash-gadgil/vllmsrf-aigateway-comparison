#!/bin/bash
set -uo pipefail

cd "$(dirname "$0")/../.."
export KUBECONFIG="$PWD/kubeconfig"

NS="vllm-semantic-router-system"
EXPECTED_MAX_TOKENS="${1:-1024}"
FAILURES=0

pass() { printf '  PASS  %s\n' "$1"; }
fail() { printf '  FAIL  %s\n' "$1"; FAILURES=$((FAILURES + 1)); }

echo "asserting router config in namespace $NS"
echo

CM=$(kubectl get cm -n "$NS" -o yaml 2>/dev/null)

if [[ -z "$CM" ]]; then
  fail "could not read any ConfigMap in $NS -- is the router installed?"
  exit 1
fi

CACHE_BLOCK=$(printf '%s\n' "$CM" | grep -A8 'semantic_cache:' || true)

if [[ -z "$CACHE_BLOCK" ]]; then
  pass "semantic_cache block absent (nothing to disable)"
elif printf '%s\n' "$CACHE_BLOCK" | grep -qE '^\s*enabled:\s*false\s*$'; then
  pass "semantic_cache enabled: false"
else
  fail "SEMANTIC CACHE IS NOT DISABLED. The same prompt goes to F0, F1 and F2
        seconds apart; a cache hit serves the later arms the baseline's own
        answer and the run silently measures nothing. Set
        config.global.stores.semantic_cache.enabled=false in BOTH
        manifests/router-values.yaml and scripts/setup/render_gpu_manifests.py,
        then reinstall and restart. Deployed block was:
$CACHE_BLOCK"
fi

check_value() {
  local key="$1" want="$2" label="$3"
  local got
  got=$(printf '%s\n' "$CM" | grep -oE "^\s*${key}:\s*\S+" | head -1 | awk '{print $2}')

  if [[ -z "$got" ]]; then
    fail "$label: '$key' not found in the deployed ConfigMap"
  elif [[ "$got" == "$want" ]]; then
    pass "$label: $key = $got"
  else
    fail "$label: $key = $got, expected $want"
  fi
}

check_value "max_completion_tokens" "$EXPECTED_MAX_TOKENS" "token ceiling"
check_value "judge_prompt_version"  "fusion-v1"            "judge prompt"
check_value "on_error"              "fail"                 "partial-panel policy"
check_value "min_successful_responses" "2"                 "panel arity"

THRESHOLD=$(printf '%s\n' "$CM" |
  grep -oE '^\s*threshold:\s*0\.[0-9]+' | awk '{print $2}' | sort -u | head -5)

if [[ -z "$THRESHOLD" ]]; then
  fail "complexity threshold: no threshold found"
elif printf '%s\n' "$THRESHOLD" | grep -qE '^0\.0[0-9]+$'; then
  pass "complexity threshold present and reachable: $(printf '%s ' $THRESHOLD)"
else
  fail "complexity threshold values are $(printf '%s ' $THRESHOLD) -- anything at
        or above ~0.1 is unreachable on real prompts and F2 will never fuse"
fi

if printf '%s\n' "$CM" | grep -q 'GATEWAY_SERVICE_NOT_RESOLVED'; then
  fail "looper endpoint is GATEWAY_SERVICE_NOT_RESOLVED -- make gpu-manifests
        failed and install-gpu deployed its output anyway. Re-run chained:
        kubectl apply -f manifests/envoy-proxy.yaml && PANEL_SIM=0 make gateway-up \\
          && make gpu-manifests && make install-gpu"
elif printf '%s\n' "$CM" | grep -q 'endpoint: http://envoy-.*envoy-gateway-system'; then
  pass "looper endpoint resolves to the gateway service"
else
  fail "looper endpoint does not point at an Envoy gateway service; Envoy would
        not observe the panel fan-out and per-stage token accounting would be wrong"
fi

POD=$(kubectl get pod -n "$NS" -l app.kubernetes.io/name=semantic-router \
        --field-selector=status.phase=Running \
        -o jsonpath='{.items[0].metadata.name}' 2>/dev/null)

if [[ -z "$POD" ]]; then
  POD=$(kubectl get pod -n "$NS" --field-selector=status.phase=Running \
          -o jsonpath='{.items[0].metadata.name}' 2>/dev/null)
fi

RUNNING_COUNT=$(kubectl get pods -n "$NS" --field-selector=status.phase=Running \
                  --no-headers 2>/dev/null | wc -l | tr -d ' ')

if [[ "$RUNNING_COUNT" != "1" ]]; then
  fail "expected exactly 1 Running router pod, found $RUNNING_COUNT"
else
  pass "exactly one Running router pod: $POD"
fi

POD_START=$(kubectl get pod -n "$NS" "$POD" -o jsonpath='{.status.startTime}' 2>/dev/null)
REL_TIME=$(helm history semantic-router -n "$NS" -o json 2>/dev/null |
             sed -e 's/.*"updated":"\([^"]*\)".*/\1/' | tail -1)

if [[ -z "$POD_START" ]]; then
  fail "could not read the router pod's start time"
elif [[ -z "$REL_TIME" ]]; then
  echo "  NOTE  helm history unavailable; pod started $POD_START --"
  echo "        confirm by eye that it is NEWER than your last install"
else
  POD_CMP=${POD_START%Z}
  REL_CMP=$(printf '%s' "$REL_TIME" | cut -c1-19 | tr ' ' 'T')

  if [[ "$POD_CMP" > "$REL_CMP" ]]; then
    pass "router pod ($POD_START) is newer than the last helm release"
  else
    fail "router pod started $POD_START but the last helm release is $REL_TIME.
        The process predates the config -- a values-only upgrade does not restart
        this chart. Run:
        kubectl rollout restart deployment/semantic-router -n $NS"
  fi
fi

echo
if [[ "$FAILURES" -eq 0 ]]; then
  echo "ALL ROUTER ASSERTIONS PASSED"
  exit 0
fi

echo "$FAILURES ASSERTION(S) FAILED -- do not start a measured run"
exit 1
