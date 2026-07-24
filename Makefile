.PHONY: test prompts cluster-up cluster-down gateway-up gateway-down router-up router-down \
        install stub-up stub-down recon trace forward doctor synthetic rehearse \
        pin gpu-manifests install-gpu install-quality-judge report \
        preflight preflight-local install-host-tools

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

synthetic:
	uv run python scripts/dev/synthetic_run.py --out runs/synthetic
	uv run python -m analysis.report runs/synthetic \
	  --rates runs/synthetic/rates.json --quality runs/synthetic/quality.json

rehearse:
	bash scripts/dev/rehearse.sh

pin:
	uv run python scripts/setup/pin_models.py

install-quality-judge:
	uv run python scripts/setup/install_quality_judge.py

gpu-manifests:
	uv run python scripts/setup/gen_gpu_manifests.py

install-gpu:
	ROUTER_VALUES=manifests/gpu/router-values.yaml bash scripts/setup/install_router.sh
	KUBECONFIG=$(PWD)/kubeconfig kubectl apply -f manifests/gpu/ai-gateway.yaml
	bash scripts/setup/router_up.sh

report:
	uv run python -m analysis.report $(RUN)

preflight:
	uv run python scripts/runpod/preflight.py

preflight-local:
	uv run python scripts/runpod/preflight.py --topology all-on-pod

install-host-tools:
	bash scripts/setup/install_host_tools.sh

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
