"""Counterbalanced profiles and selection independent of held-out outcomes."""
import unittest
from run_harness_rt_parallel import make_runs
from harness_rt_tuning import validation_suite


class TuningTests(unittest.TestCase):
    def suite(self):
        return dict(cases=[dict(game='g',task='01_01'),dict(game='h',task='02_01')],seeds=[7],
            harnesses=['livestar-stream-action'],profiles={'legacy':{},'short':{'stream_history_frames':2},
            'feedback':{'stream_context':'feedback','stream_history_frames':3}},
            validation=dict(reference_profile='legacy',cases=[dict(game='g',task='01_05')]))

    def test_profile_order_rotates_and_ids_do_not_collide(self):
        rows=make_runs(self.suite())
        self.assertEqual(len({r['run_id'] for r in rows}),6)
        self.assertEqual([r['profile'] for r in rows[:3]],['legacy','short','feedback'])
        self.assertEqual([r['profile'] for r in rows[3:]],['short','feedback','legacy'])
        self.assertEqual(rows[1]['parameters'],{'stream_history_frames':2})

    def test_selection_uses_tuning_progress_and_excludes_heldout_tasks(self):
        suite=self.suite()
        result=dict(stages=dict(tuning=dict(paired_tasks=2,profiles={
            'legacy':dict(PG=.5,successes=0,age_p95=.2),
            'short':dict(PG=.6,successes=1,age_p95=.2),
            'feedback':dict(PG=.7,successes=0,age_p95=.3)})))
        followup,selection=validation_suite(suite,result)
        self.assertEqual(selection['profile'],'feedback')
        self.assertEqual(set(followup['profiles']),{'legacy','feedback'})
        self.assertEqual({r['stage'] for r in make_runs(followup)},{'validation'})
        suite['validation']['cases']=[suite['cases'][0]]
        with self.assertRaises(AssertionError):validation_suite(suite,result)


if __name__=='__main__':unittest.main()
