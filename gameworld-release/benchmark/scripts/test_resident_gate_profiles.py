"""Threshold profiles must change decisions without leaking settings between jobs."""
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = ROOT.parent / 'gameworld-harness-rt-official/results/harness_rt_parallel_preparation/livestar_snapshot'
sys.path[:0] = [str(ROOT), str(SNAPSHOT), str(SNAPSHOT / 'inference')]

from benchmark.scripts.harness_rt_worker import signature, with_gate_theta
from run_harness_rt import parser
from streaming_config import GateConfig, StreamingConfig
from streaming_gate import ScoreResult, StreamingGate


class ResidentGateProfilesTests(unittest.TestCase):
    def test_threshold_changes_gate_decision_without_mutating_resident_bundle(self):
        gate = GateConfig(alpha=1.03, k=1, theta=2.0, exclude_special=True,
                          num_runs=1, recall_in_context=False)
        config = StreamingConfig(memory=None, gate=gate, spec_oracle=None,
                                 spec_decode=None, trace=False, dump_rise=None)
        engine = object()
        original = (engine, NS(gate_theta=2.0), config)
        for theta, expected in [(2.0, False), (0.5, True), (1.0, False), (2.0, False)]:
            bundle = with_gate_theta(original, theta)
            self.assertIs(bundle[0], engine)
            self.assertEqual(bundle[1].gate_theta, theta)
            decider = StreamingGate(bundle[2].gate, {10}, set())
            decider.arm(0, ScoreResult(1.1, (10,), (0.1,)))
            self.assertEqual(decider.decide(ScoreResult(2.3, (10,), (0.85,))).fired, expected)
            self.assertEqual(original[1].gate_theta, 2.0)
            self.assertEqual(original[2].gate.theta, 2.0)

    def test_worker_reuses_model_for_threshold_only_but_rejects_engine_changes(self):
        argv = ['--config', '29_tetris+29_01+qwen3-vl-8b-instruct',
                '--harness', 'livestar-top1-revise', '--seed', '7', '--out-dir', '/tmp/gate-test']
        high = parser().parse_args(argv + ['--gate-theta', '2'])
        low = parser().parse_args(argv + ['--gate-theta', '0.5'])
        self.assertEqual(signature(high), signature(low))
        low.model_endpoint = 'http://different-service'
        self.assertNotEqual(signature(high), signature(low))


if __name__ == '__main__':
    unittest.main()
