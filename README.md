# vLLM Semantic Router Fusion + Envoy AI Gateway

This repo benchmarks the vLLM Semantic Router's Fusion API (a panel of models plus a judge plus a synthesis step) running behind Envoy AI Gateway, against a plain single-model baseline. It compares cost, token accounting, latency, and answer quality across three policies on the same fixed prompt set:

- **F0**, baseline: one model answers directly.
- **F1**, fusion always on: a panel of models answers the prompt, a judge model scores the responses, and a synthesis model writes the final answer from that.
- **F2**, fusion auto: the router decides per prompt, using a complexity signal, whether to run the panel or just answer with the baseline model.

The stack is a kind cluster running Envoy Gateway, Envoy AI Gateway, and the vLLM Semantic Router, in front of vLLM servers, one per model. Envoy's access log is the source of truth for per-stage token counts and latency. Every request is joined by request id across the log, the router's own trace, and the harness output, and reconciled against the router's aggregate usage numbers so the pieces don't silently drift apart.