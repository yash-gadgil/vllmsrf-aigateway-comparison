.PHONY: test prompts cluster-up cluster-down gateway-up gateway-down router-up router-down \
        install stub-up stub-down recon trace forward doctor

test:
	uv run python -m unittest discover -s tests -p 'test_*.py'

prompts:
	uv run python prompts/build_prompts.py

stub-up:
	bash scripts/dev/stub_up.sh

stub-down:
	KUBECONFIG=$(PWD)/kubeconfig kubectl delete -f manifests/stub-sim.yaml --ignore-not-found
	KUBECONFIG=$(PWD)/kubeconfig kubectl delete configmap stub-openai --ignore-not-found

trace:
	bash scripts/dev/show_trace.sh

forward:
	bash scripts/dev/forward.sh

doctor:
	bash scripts/dev/doctor.sh

recon:
	uv run python scripts/recon.py

cluster-up:
	bash scripts/setup/cluster_up.sh

cluster-down:
	bash scripts/setup/cluster_down.sh

gateway-up:
	bash scripts/setup/gateway_up.sh

gateway-down:
	bash scripts/setup/gateway_down.sh

router-up:
	bash scripts/setup/router_up.sh

router-down:
	bash scripts/setup/router_down.sh

install:
	bash scripts/setup/install_gateway.sh
	bash scripts/setup/install_router.sh
