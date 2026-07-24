#!/bin/bash
set -uo pipefail

cd "$(dirname "$0")/../.."
export KUBECONFIG="$PWD/kubeconfig"

PORT="${PORT:-18080}"
FAIL=0

ok()   {
  printf '  PASS  %s\n' "$1";
}

bad()  {
  printf '  FAIL  %s\n         -> %s\n' "$1" "$2"; FAIL=1;
}

warn() {
  printf '  WARN  %s\n         -> %s\n' "$1" "$2";
}

echo "doctor"
echo

if ! docker info >/dev/null 2>&1; then
  bad "docker daemon" "not running or not permitted; start Docker"
  echo; echo "Stopping here: nothing else can work."; exit 1
fi
ok "docker daemon"

if ! docker ps --format '{{.Names}}' | grep -q '^fusion-control-plane$'; then
  if docker ps -a --format '{{.Names}}' | grep -q '^fusion-control-plane$'; then
    STATE=$(docker inspect -f '{{.State.Status}} (exit {{.State.ExitCode}})' fusion-control-plane 2>/dev/null)
    bad "kind node running" "container exists but is $STATE. Exit 137 means it was
            OOM-killed -- raise Docker's memory. Restart with:
              docker start fusion-control-plane && kind export kubeconfig --name fusion --kubeconfig \$PWD/kubeconfig"
  else
    bad "kind node running" "no cluster; run: make cluster-up"
  fi
  echo; echo "Stopping here."; exit 1
fi
ok "kind node running"

if ! kubectl get nodes >/dev/null 2>&1; then
  bad "kubernetes API reachable" "stale kubeconfig (the API port changes when the
            node restarts). Fix with:
              kind export kubeconfig --name fusion --kubeconfig \$PWD/kubeconfig"
  echo; echo "Stopping here."; exit 1
fi
ok "kubernetes API reachable"

for ns_dep in "envoy-gateway-system:envoy-gateway" "envoy-ai-gateway-system:ai-gateway-controller"; do
  ns="${ns_dep%%:*}"; dep="${ns_dep##*:}"
  if kubectl get deploy "$dep" -n "$ns" >/dev/null 2>&1; then
    ready=$(kubectl get deploy "$dep" -n "$ns" -o jsonpath='{.status.readyReplicas}' 2>/dev/null)
    [[ "${ready:-0}" -ge 1 ]] && ok "$dep ready" || bad "$dep ready" "installed but not ready; kubectl -n $ns describe deploy/$dep"
  else
    bad "$dep installed" "run: make install"
  fi
done

SVC=$(kubectl get svc -n envoy-gateway-system \
  -l gateway.envoyproxy.io/owning-gateway-name=fusion-gateway \
  -o jsonpath='{.items[0].metadata.name}' 2>/dev/null)
if [[ -n "$SVC" ]]; then
  ok "gateway service ($SVC)"
else
  bad "gateway service" "run: make gateway-up"
fi

EPP=$(kubectl get envoypatchpolicy semantic-router-extproc -n default \
  -o jsonpath='{.status.ancestors[0].conditions[?(@.type=="Programmed")].status}' 2>/dev/null)
case "$EPP" in
  True) ok "ext_proc patch programmed" ;;
  "")   bad "ext_proc patch programmed" "policy missing or ignored. If it exists with
            blank status, extensionApis.enableEnvoyPatchPolicy is not set.
            Run: make router-up" ;;
  *)    bad "ext_proc patch programmed" "status=$EPP; kubectl describe envoypatchpolicy semantic-router-extproc" ;;
esac

ROUTER_READY=$(kubectl get deploy semantic-router -n vllm-semantic-router-system \
  -o jsonpath='{.status.readyReplicas}' 2>/dev/null)
if [[ "${ROUTER_READY:-0}" -ge 1 ]]; then
  ok "semantic-router ready"
  if kubectl logs -n vllm-semantic-router-system deployment/semantic-router --tail=400 2>/dev/null \
     | grep -q "runtime_config_load_failed"; then
    bad "router config loaded" "runtime_config_load_failed in the log:
            $(kubectl logs -n vllm-semantic-router-system deployment/semantic-router --tail=400 2>/dev/null | grep -m1 runtime_config_load_failed | cut -c1-160)"
  else
    ok "router config loaded"
  fi
  if kubectl logs -n vllm-semantic-router-system deployment/semantic-router --tail=400 2>/dev/null \
     | grep -q "complexity_rule_scoring\|Complexity rule"; then
    ok "complexity signal declared"
  else
    warn "complexity signal declared" "no complexity scoring seen yet. Normal if no
            auto request has been made; otherwise routing.signals.complexity is missing
            and F2 can never fuse."
  fi
else
  POD=$(kubectl get pod -n vllm-semantic-router-system -l app.kubernetes.io/name=semantic-router -o jsonpath='{.items[0].metadata.name}' 2>/dev/null)
  REASON=$(kubectl get pod "$POD" -n vllm-semantic-router-system -o jsonpath='{.status.containerStatuses[0].lastState.terminated.reason}' 2>/dev/null)
  bad "semantic-router ready" "not ready${REASON:+ (last exit: $REASON -- OOMKilled means raise resources.limits.memory)}.
            The startup probe allows 60 min, so a wedged pod never looks failed.
            Run: make router-up"
fi

if kubectl get backend baseline-14b -n default >/dev/null 2>&1; then
  for backend in baseline-14b panel-a panel-b judge-7b; do
    host=$(kubectl get backend "$backend" -n default \
      -o jsonpath='{.spec.endpoints[0].ip.address}' 2>/dev/null)
    port=$(kubectl get backend "$backend" -n default \
      -o jsonpath='{.spec.endpoints[0].ip.port}' 2>/dev/null)

    if [[ -z "$host" || -z "$port" ]]; then
      bad "GPU backend $backend configured" \
        "missing IP/port; re-run: make gpu-manifests && make install-gpu"
      continue
    fi

    if docker exec fusion-control-plane bash -c \
      "timeout 3 bash -c '</dev/tcp/$host/$port'" >/dev/null 2>&1; then
      ok "GPU backend $backend reachable ($host:$port)"
    else
      bad "GPU backend $backend reachable" \
        "$host:$port is not reachable from kind; confirm serve_all.py is running
            on 0.0.0.0 and re-run: make gpu-manifests && make install-gpu"
    fi
  done
else
  for app in panel-a panel-b; do
    ready=$(kubectl get deploy "$app" -n default -o jsonpath='{.status.readyReplicas}' 2>/dev/null)
    [[ "${ready:-0}" -ge 1 ]] && ok "backend $app ready" \
      || bad "backend $app ready" "run: make stub-up (local) or make install-gpu (GPU)"
  done
fi

MSG_TIMEOUT=$(kubectl get envoypatchpolicy semantic-router-extproc -n default \
  -o jsonpath='{.spec.jsonPatches[0].operation.value.typed_config.message_timeout}' 2>/dev/null)
if [[ -n "$MSG_TIMEOUT" ]]; then
  ok "ext_proc message_timeout set ($MSG_TIMEOUT)"
else
  bad "ext_proc message_timeout set" "unset -> Envoy defaults to 200ms and any
            non-trivial prompt 504s near-instantly. Add message_timeout: 300s to
            manifests/patch-policy.yaml and: kubectl apply -f manifests/patch-policy.yaml"
fi

if kubectl get envoyproxy fusion-proxy -n default >/dev/null 2>&1; then
  ok "EnvoyProxy access-log override applied"
else
  bad "EnvoyProxy access-log override applied" \
    "per-stage cost will be unmeasurable. Run:
              kubectl apply -f manifests/envoy-proxy.yaml -f manifests/gateway.yaml"
fi

echo
if [[ $FAIL -eq 0 ]]; then
  echo "all layers healthy -- testing a request through the gateway"
  pkill -f "port-forward.*${PORT}" 2>/dev/null
  sleep 1
  kubectl port-forward -n envoy-gateway-system "svc/$SVC" "${PORT}:80" >/tmp/pf-doctor.log 2>&1 &
  PF=$!
  trap 'kill $PF 2>/dev/null' EXIT
  for _ in $(seq 1 20); do curl -s -m 2 -o /dev/null "http://127.0.0.1:${PORT}/" && break; sleep 1; done
  CODE=$(curl -s -m 60 -o /tmp/doctor-resp.json -w '%{http_code}' \
    -X POST "http://127.0.0.1:${PORT}/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d '{"model":"panel-a","messages":[{"role":"user","content":"hi"}],"max_tokens":8}')
  if [[ "$CODE" == "200" ]]; then
    echo "  PASS  single-model request through the gateway (HTTP 200)"
    echo
    echo "Stack is healthy. Next: make trace"
  else
    echo "  FAIL  single-model request returned HTTP $CODE"
    head -c 400 /tmp/doctor-resp.json 2>/dev/null; echo
    echo

    if [[ "$CODE" == "504" ]]; then
      echo "  504 = Envoy timed out upstream. Because ext_proc runs on every"
      echo "  request, a wedged Semantic Router 504s single-model traffic too."
      echo
      echo "  router pod:"
      kubectl get pod -n vllm-semantic-router-system \
        -l app.kubernetes.io/name=semantic-router \
        -o custom-columns='NAME:.metadata.name,READY:.status.containerStatuses[0].ready,RESTARTS:.status.containerStatuses[0].restartCount,LASTEXIT:.status.containerStatuses[0].lastState.terminated.reason' \
        2>/dev/null | sed 's/^/    /'
      echo
      echo "  last router log lines:"
      kubectl logs -n vllm-semantic-router-system deployment/semantic-router \
        --tail=6 2>/dev/null | cut -c1-150 | sed 's/^/    /'
      echo
      echo "  backend pods:"
      kubectl get pod -n default -o custom-columns='NAME:.metadata.name,READY:.status.containerStatuses[0].ready,STATUS:.status.phase' 2>/dev/null | sed 's/^/    /'
      echo
      echo "  Most likely, in order:"
      echo "    1. router still loading models (probe allows 60 min; not 'failed')"
      echo "    2. router OOMKilled -- LASTEXIT above says OOMKilled, raise memory"
      echo "    3. backends absent -- run: make stub-up"
    fi
  fi
else
  echo "Fix the failures above, in order -- each layer depends on the ones before it."
fi
