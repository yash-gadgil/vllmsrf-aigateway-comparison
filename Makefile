.PHONY: test prompts cluster-up cluster-down gateway-up gateway-down router-up router-down install

test:
	uv run python -m unittest discover -s tests -p 'test_*.py'

prompts:
	uv run python prompts/build_prompts.py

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
