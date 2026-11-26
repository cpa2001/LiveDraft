"""Fixed per-harness budgets and completion times include result publication."""
import asyncio
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch
from run_harness_rt_parallel import make_runs, settle_active
from runtime.realtime_supervisor import RealtimeSupervisor

class TaskTimingTests(unittest.TestCase):
    def test_candidate_budget_override_never_reduces_native_budget(self):
        suite=dict(cases=[dict(game="game",task="task")], seeds=[1,2],
            harnesses=["gameworld","livestar-stream-action"],
            harness_parameters={"livestar-stream-action":{"wall_budget_sec":45}})
        rows=make_runs(suite)
        self.assertEqual(len(rows),4)
        for row in rows:
            budget=row.get("parameters",{}).get("wall_budget_sec",60)
            self.assertEqual(budget,45 if row["harness"]=="livestar-stream-action" else 60)
    def test_task_ends_when_parent_reads_complete_result(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/"status.json").write_text(json.dumps(dict(job="id",phase="done",monotonic=106.5)))
            (root/"summary.json").write_text(json.dumps(dict(status="completed",success=False)))
            row=dict(run_id="id",output=str(root))
            slot=dict(active=row,control=root)
            with patch("run_harness_rt_parallel.time.monotonic",return_value=107):
                self.assertTrue(settle_active(slot))
            self.assertEqual(row["completion_observed_monotonic"],107)
            self.assertIsNone(slot["active"])

class ResetBudgetTests(unittest.IsolatedAsyncioTestCase):
    def supervisor(self, decisions):
        s = object.__new__(RealtimeSupervisor)
        s.args = SimpleNamespace(action_budget=400, wall_budget_sec=0)
        s.decisions = decisions
        s.stop = asyncio.Event()
        s.resetting = False
        s.episode = 0
        s.resets = 0
        s.log = SimpleNamespace(now=Mock(return_value=12.5), append=Mock())
        s.env = SimpleNamespace(reset_game=AsyncMock(return_value=True))
        s.agent = SimpleNamespace(eval_metrics={'progress': .25})
        s.evaluator = SimpleNamespace(reset_metrics=Mock(return_value={'progress': 0}))
        s.frames = asyncio.Queue()
        s.policy_jobs = []
        s.start_policy = Mock()
        s.capture = AsyncMock()
        return s

    async def test_cancelled_last_decision_stops_before_resetting_metrics_or_game(self):
        s = self.supervisor(399)
        entered = asyncio.Event()
        cancelled = asyncio.Event()
        async def final_decision():
            s.decisions += 1
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()
        s.policy_jobs = [asyncio.create_task(final_decision())]
        await entered.wait()
        await s.reset()
        self.assertTrue(cancelled.is_set())
        self.assertTrue(s.stop.is_set())
        self.assertEqual(s.reason, 'action_budget')
        self.assertEqual(s.agent.eval_metrics, {'progress': .25})
        s.env.reset_game.assert_not_awaited()
        s.evaluator.reset_metrics.assert_not_called()
        s.start_policy.assert_not_called()

    async def test_reset_with_remaining_budget_still_starts_next_episode(self):
        s = self.supervisor(399)
        await s.reset()
        self.assertFalse(s.stop.is_set())
        self.assertFalse(s.resetting)
        self.assertEqual((s.episode, s.resets), (1, 1))
        s.env.reset_game.assert_awaited_once()
        s.start_policy.assert_called_once()

    async def test_exhausted_budget_act_stops_without_sampling_new_state(self):
        s = self.supervisor(400)
        result = await s.act(None, 0, 'livestar_native_step')
        self.assertIsNone(result)
        self.assertTrue(s.stop.is_set())
        self.assertEqual(s.reason, 'action_budget')
        s.capture.assert_not_awaited()

    async def test_stale_episode_cannot_finish_current_episode(self):
        s = self.supervisor(400)
        await s.act(None, -1, 'livestar_native_step')
        self.assertFalse(s.stop.is_set())
        s.capture.assert_not_awaited()

if __name__=="__main__":
    unittest.main()
