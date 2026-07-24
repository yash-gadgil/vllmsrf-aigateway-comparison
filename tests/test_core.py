import json
import time
import unittest

from analysis.validate import (
    check_arms_match,
    check_coverage,
    check_rates_environment,
    check_stage_join_coverage,
)
from quality.judge import JudgeError, outcome, parse_verdict
from quality.score import win_rate
from src.analyze import latency_decomposition, request_cost, summarize_policy
from src.models import MAX_MODEL_LEN, fits_in_vram, total_memory_fraction
from src.rates import RatesError, validate_rates
from src.request import Policy, build_request
from src.stage_cost import compose_stage_cost, reconciles, stage_costs_from_envoy
from src.streaming import parse_stream
from telemetry.gpu import busy_samples, is_throttled
from telemetry.access_log import (
    AccessLogError,
    calls_by_request,
    label_stages,
    parse_entries,
)
from telemetry.schemas import (
    ANALYSIS_KEYS,
    SCHEMA_VERSION,
    SchemaError,
    validate_fusion_trace,
)

RATES = {
    "panel-a": {
        "prefill_gpu_seconds_per_token": 0.00002,
        "decode_gpu_seconds_per_token": 0.00025
    },
    "panel-b": {
        "prefill_gpu_seconds_per_token": 0.000022,
        "decode_gpu_seconds_per_token": 0.00027
    }
}


def panel(model: str):

    return {"model": model, "content": f"an answer from {model}"}


def analysis(**overrides):

    record = {key: [f"a {key} note"] for key in ANALYSIS_KEYS}
    record.update(overrides)
    return record


def trace(**overrides):

    record = {
        "schema_version": SCHEMA_VERSION,
        "prompt_id": "abc123",
        "policy": "F1",
        "served_model": "panel-a",
        "responses": [panel("panel-a"), panel("panel-b")],
        "analysis": analysis(),
        "judge_model": "panel-a",
        "analysis_models": ["panel-a", "panel-b"],
        "prompt_version": "fusion-v1",
        "aggregated_usage": {"prompt_tokens": 1500, "completion_tokens": 1028},
        "final_response": "an answer",
        "client_latency_s": 12.5
    }
    record.update(overrides)
    return record


def envoy_calls():

    return [
        {"stage": "panel", "model": "panel-a", "duration_s": 2.0,
         "prompt_tokens": 100, "completion_tokens": 250},
        {"stage": "panel", "model": "panel-b", "duration_s": 5.0,
         "prompt_tokens": 100, "completion_tokens": 250},
        {"stage": "judge", "model": "panel-a", "duration_s": 3.0,
         "prompt_tokens": 600, "completion_tokens": 128},
        {"stage": "synthesis", "model": "panel-a", "duration_s": 4.0,
         "prompt_tokens": 700, "completion_tokens": 400}
    ]


class TestZeroLatencyGuard(unittest.TestCase):

    def test_untimed_trace_reports_none_not_zero(self):
        result = latency_decomposition(trace(), calls=None)
        self.assertFalse(result["timed"])
        self.assertIsNone(result["total_s"])

    def test_summary_reports_none_latency_when_nothing_is_timed(self):
        summary = summarize_policy([trace(), trace()], RATES)
        self.assertIsNone(summary["mean_fusion_latency_s"])
        self.assertEqual(summary["timed_fraction"], 0.0)

    def test_panel_latency_uses_max_not_sum(self):
        result = latency_decomposition(trace(), envoy_calls())
        self.assertEqual(result["panel_concurrent_s"], 5.0)
        self.assertEqual(result["total_s"], 12.0)

    def test_partially_timed_batch_reports_coverage(self):
        rows = [trace(envoy_request_id="req-1"), trace(envoy_request_id="req-2")]
        summary = summarize_policy(rows, RATES, {"req-1": envoy_calls()})
        self.assertEqual(summary["timed_fraction"], 0.5)

    def test_calls_are_keyed_by_request_not_prompt(self):
        rows = [trace(envoy_request_id="req-1"), trace(envoy_request_id="req-2")]
        summary = summarize_policy(rows, RATES, {"abc123": envoy_calls()})
        self.assertEqual(summary["timed_fraction"], 0.0)

    def test_asymmetric_fusion_cost_is_unknown_without_stage_calls(self):
        self.assertIsNone(request_cost(trace(), RATES))


class TestRunValidation(unittest.TestCase):

    def test_missing_stage_join_is_rejected(self):
        problems = check_stage_join_coverage({"F1": [trace()]}, {})
        self.assertTrue(any("missing" in p for p in problems))

    def test_duplicate_prompt_rows_are_rejected(self):
        row = {"prompt_id": "same"}
        problems = check_arms_match({
            "F0": [row, row], "F1": [row], "F2": [row]
        })
        self.assertTrue(any("duplicate" in p for p in problems))

    def test_coverage_must_be_exact(self):
        problems = check_coverage(
            {"F0": [{}, {}], "F1": [{}, {}], "F2": [{}, {}]}, 1
        )
        self.assertEqual(len(problems), 3)

    def test_missing_serving_gpu_is_rejected(self):
        problems = check_rates_environment(
            {"environment": {"gpu_name": "NVIDIA A100"}}, {}
        )
        self.assertTrue(problems)


class TestGpuConfiguration(unittest.TestCase):

    def test_four_model_layout_fits_declared_a100(self):
        self.assertAlmostEqual(total_memory_fraction(), 0.92)
        self.assertEqual(fits_in_vram(80e9), [])

    def test_generated_router_keeps_gpu_resources_and_context_in_sync(self):
        from scripts.setup.gen_gpu_manifests import render_router_values

        rendered = render_router_values("172.18.0.1", "envoy-gateway")
        self.assertIn('    cpu: "8"', rendered)
        self.assertEqual(
            rendered.count(f"context_window_size: {MAX_MODEL_LEN}"), 4
        )


class TestTraceValidation(unittest.TestCase):

    def test_valid_trace_passes(self):
        validate_fusion_trace(trace())

    def test_partial_panel_is_rejected(self):
        with self.assertRaises(SchemaError):
            validate_fusion_trace(trace(responses=[panel("panel-a")]))

    def test_parse_failed_analysis_is_rejected(self):
        record = trace(analysis={"raw": "As an AI assistant...", "parse_failed": True})
        with self.assertRaises(SchemaError):
            validate_fusion_trace(record)

    def test_analysis_missing_judge_keys_is_accepted(self):
        broken = analysis()
        del broken["blind_spots"]
        validate_fusion_trace(trace(analysis=broken))

    def test_analysis_with_no_judge_keys_is_rejected(self):
        with self.assertRaises(SchemaError):
            validate_fusion_trace(trace(analysis={"something_else": 1}))

    def test_missing_client_latency_is_rejected(self):
        record = trace()
        del record["client_latency_s"]
        with self.assertRaises(SchemaError):
            validate_fusion_trace(record)

    def test_analysis_rejects_no_known_keys(self):
        with self.assertRaises(SchemaError):
            validate_fusion_trace({"analysis": {"something_else": 1}})


class TestStageCost(unittest.TestCase):

    def test_four_stages_from_a_two_member_panel(self):
        result = stage_costs_from_envoy(trace(), envoy_calls(), RATES)
        self.assertEqual(
            [s["stage"] for s in result["stages"]],
            ["panel", "panel", "judge", "synthesis"]
        )

    def test_total_equals_sum_of_stages(self):
        result = stage_costs_from_envoy(trace(), envoy_calls(), RATES)
        self.assertAlmostEqual(
            result["total_gpu_seconds"],
            sum(s["gpu_seconds"] for s in result["stages"])
        )

    def test_call_count_mismatch_refuses_to_guess(self):
        with self.assertRaises(ValueError):
            stage_costs_from_envoy(trace(), envoy_calls()[:3], RATES)

    def test_reconciles_against_the_reported_aggregate(self):
        self.assertTrue(reconciles(envoy_calls(),
                                   {"prompt_tokens": 1500, "completion_tokens": 1028}))

    def test_reconcile_fails_when_the_join_picked_up_a_stray_call(self):
        self.assertFalse(reconciles(envoy_calls(),
                                    {"prompt_tokens": 300, "completion_tokens": 200}))

    def test_reconcile_handles_missing_token_metadata(self):
        calls = envoy_calls()
        calls[0]["prompt_tokens"] = None
        self.assertFalse(reconciles(
            calls, {"prompt_tokens": 1500, "completion_tokens": 1028}
        ))

    def test_unknown_model_error_names_the_model(self):
        with self.assertRaises(ValueError) as caught:
            compose_stage_cost(
                [{"stage": "judge", "model": "panel-z",
                  "prompt_tokens": 1, "completion_tokens": 1}],
                RATES,
            )
        self.assertIn("panel-z", str(caught.exception))


class TestAccessLog(unittest.TestCase):

    def log(self, *, with_tokens: bool = True):
        def entry(t, ms, model, ua, rid, tin, tout):
            return json.dumps({
                "start_time": f"2026-07-25T15:19:28.{t}Z",
                "duration_ms": ms, "model": model, "user_agent": ua,
                "request_id": rid, "response_code": 200,
                "authority": f"{model}.default.svc.cluster.local",
                "input_tokens": tin if with_tokens else "-",
                "output_tokens": tout if with_tokens else "-"
            })

        go, curl = "Go-http-client/1.1", "curl/8.7.1"
        return [
            entry("679", 66, "vllm-sr/fusion", curl, "client-1", "-", "-"),
            entry("686", 5, "panel-a", go, "call-1", 3, 113),
            entry("686", 6, "panel-b", go, "call-2", 3, 113),
            entry("693", 4, "panel-a", go, "call-3", 293, 28),
            entry("698", 46, "panel-a", go, "call-4", 366, 113),
        ]

    def calls(self):
        return calls_by_request(parse_entries(self.log()))["client-1"]

    def test_four_upstream_calls_join_to_the_client_request(self):
        self.assertEqual(len(self.calls()), 4)

    def test_stages_are_labelled_in_execution_order(self):
        self.assertEqual(
            [c["stage"] for c in label_stages(self.calls())],
            ["panel", "panel", "judge", "synthesis"]
        )

    def test_recovered_tokens_reconcile_with_the_reported_aggregate(self):
        self.assertTrue(reconciles(
            self.calls(), {"prompt_tokens": 665, "completion_tokens": 367}
        ))

    def test_missing_metadata_reads_as_absent_not_zero(self):
        calls = calls_by_request(parse_entries(self.log(with_tokens=False)))["client-1"]
        self.assertTrue(all(c["prompt_tokens"] is None for c in calls))

    def test_overlapping_client_requests_are_refused(self):
        lines = self.log() + [json.dumps({
            "start_time": "2026-07-25T15:19:28.700Z", "duration_ms": 50,
            "model": "vllm-sr/fusion", "user_agent": "curl/8.7.1",
            "request_id": "client-2", "input_tokens": "-", "output_tokens": "-"
        })]
        with self.assertRaises(AccessLogError):
            calls_by_request(parse_entries(lines))


class TestJudgeResolution(unittest.TestCase):

    def test_agreement_across_the_swap_is_decisive(self):
        self.assertEqual(outcome("B", "A"), "candidate")
        self.assertEqual(outcome("A", "B"), "baseline")

    def test_same_position_twice_is_position_bias_not_a_win(self):
        self.assertEqual(outcome("A", "A"), "tie")
        self.assertEqual(outcome("B", "B"), "tie")

    def test_a_random_judge_produces_ties_not_wins(self):
        import itertools
        verdicts = ["A", "B", "tie"]
        decisive = [
            (first, swapped)
            for first, swapped in itertools.product(verdicts, verdicts)
            if outcome(first, swapped) != "tie"
        ]
        self.assertEqual(sorted(decisive), [("A", "B"), ("B", "A")])

    def test_code_fenced_json_is_accepted(self):
        self.assertEqual(parse_verdict('```json\n{"winner": "B"}\n```'), "B")

    def test_unparseable_reply_raises_rather_than_defaulting(self):
        with self.assertRaises(JudgeError):
            parse_verdict("I think the first one is better.")

    def test_unknown_winner_is_rejected(self):
        with self.assertRaises(JudgeError):
            parse_verdict('{"winner": "both"}')

    def test_ties_count_as_half_to_each_side(self):
        result = win_rate(["tie"] * 10)
        self.assertEqual(result["win_rate"], 0.5)
        self.assertEqual(result["ties"], 10)

    def test_small_n_is_not_called_non_inferior(self):
        self.assertFalse(win_rate(["candidate", "baseline"])["not_worse_than_baseline"])


class TestThrottleDetection(unittest.TestCase):

    def sample(self, utilisation: int, current: int):
        return {"gpus": [{"utilization.gpu": utilisation,
                          "clocks.current.sm": current,
                          "clocks.max.sm": 1410}]}

    def test_idle_downclock_is_not_throttling(self):
        self.assertFalse(is_throttled(self.sample(0, 300)))

    def test_busy_at_full_clocks_is_not_throttling(self):
        self.assertFalse(is_throttled(self.sample(95, 1400)))

    def test_busy_at_low_clocks_is_throttling(self):
        self.assertTrue(is_throttled(self.sample(95, 800)))

    def test_busy_samples_excludes_idle(self):
        samples = [self.sample(0, 300), self.sample(95, 1400), self.sample(95, 800)]
        self.assertEqual(len(busy_samples(samples)), 2)


class TestStreaming(unittest.TestCase):

    def stream(self, *lines):
        return parse_stream(iter(lines), time.perf_counter())

    def test_reassembles_text_and_records_ttft(self):
        result = self.stream(
            b'data: {"choices":[{"delta":{"content":"Hello"}}]}',
            b'data: {"choices":[{"delta":{"content":" world"}}]}',
            b"data: [DONE]",
        )
        self.assertEqual(result["text"], "Hello world")
        self.assertIsNotNone(result["ttft_s"])
        self.assertEqual(result["chunk_count"], 2)

    def test_role_only_delta_does_not_count_as_first_token(self):
        result = self.stream(
            b'data: {"choices":[{"delta":{"role":"assistant"}}]}',
            b"data: [DONE]",
        )
        self.assertIsNone(result["ttft_s"])
        self.assertEqual(result["chunk_count"], 0)

    def test_no_content_yields_none_ttft(self):
        self.assertIsNone(self.stream(b"data: [DONE]")["ttft_s"])


class TestRates(unittest.TestCase):

    def document(self):
        return {
            "schema_version": 1,
            "environment": {
                "gpu_name": "SYNTHETIC", "gpu_count": 2,
                "driver_version": "SYNTHETIC", "vllm_version": "SYNTHETIC"
            },
            "models": RATES
        }

    def test_zero_rate_is_rejected(self):
        document = self.document()
        document["models"]["panel-a"]["decode_gpu_seconds_per_token"] = 0.0
        with self.assertRaises(RatesError):
            validate_rates(document)

    def test_missing_environment_is_rejected(self):
        document = self.document()
        del document["environment"]["gpu_name"]
        with self.assertRaises(RatesError):
            validate_rates(document)


class TestRequest(unittest.TestCase):

    def build(self, policy: Policy) -> dict:
        return build_request(
            policy=policy, single_model="panel-a",
            prompt="q", max_tokens=512,
        )

    def test_policies_map_to_distinct_model_fields(self):
        self.assertEqual(self.build(Policy.F0)["model"], "panel-a")
        self.assertEqual(self.build(Policy.F1)["model"], "vllm-sr/fusion")
        self.assertEqual(self.build(Policy.F2)["model"], "vllm-sr/auto")

    def test_streaming_is_off_by_default(self):
        self.assertFalse(self.build(Policy.F1)["stream"])


if __name__ == "__main__":
    unittest.main()
