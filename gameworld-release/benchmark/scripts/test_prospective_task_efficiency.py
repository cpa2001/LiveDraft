"""Prospective admission uses success and complete task time, never request speed."""
import copy
import unittest

from prospective_task_efficiency import choose_primary, development_suite, study_alpha
from run_harness_rt_parallel import make_runs


class ProspectiveDevelopmentTests(unittest.TestCase):
    def groups(self, native=5, shorter=5, equal=5, shorter_time=49, count=28):
        return {name:[dict(success=index<successes,progress=float(index<successes),budget=budget,
            actual_task_seconds=seconds,penalized_task_seconds=seconds) for index in range(count)]
            for name,budget,successes,seconds in [('native60',60,native,65),
                ('png45',45,shorter,shorter_time),('png60',60,equal,65)]}

    def test_alpha_spending_leaves_family_total_at_most_five_percent(self):
        self.assertEqual(study_alpha(1),.0125)
        self.assertEqual(study_alpha(2),.00625)
        self.assertLess(.025+sum(study_alpha(i) for i in range(1,30)),.05)

    def test_invalid_ordinal_rejected(self):
        for ordinal in (0,-1,True,1.5):
            with self.subTest(ordinal=ordinal),self.assertRaises(ValueError):
                study_alpha(ordinal)

    def test_actual_shorter_budget_and_same_success_can_enter_confirmation(self):
        selection=choose_primary(self.groups())
        self.assertEqual(selection['chosen_profile'],'png45')
        self.assertEqual(selection['primary_route'],'time45')
        self.assertFalse(selection['confirmatory'])

    def test_success_loss_cannot_be_hidden_by_very_short_tasks(self):
        self.assertIsNone(choose_primary(self.groups(shorter=4,shorter_time=1))['chosen_profile'])

    def test_zero_success_is_not_a_time_candidate(self):
        self.assertIsNone(choose_primary(self.groups(native=0,shorter=0,equal=0,shorter_time=1))['chosen_profile'])

    def test_small_total_time_gain_does_not_admit_request_speed_only(self):
        self.assertIsNone(choose_primary(self.groups(shorter_time=64))['chosen_profile'])

    def test_more_equal_budget_success_can_enter_success_route(self):
        selection=choose_primary(self.groups(shorter=4,equal=6))
        self.assertEqual(selection['chosen_profile'],'png60')
        self.assertEqual(selection['primary_route'],'success60')

    def test_more_successful_admitted_candidate_has_priority(self):
        self.assertEqual(choose_primary(self.groups(equal=20))['chosen_profile'],'png60')

    def test_equal_success_admitted_candidates_prefer_shorter_complete_time(self):
        self.assertEqual(choose_primary(self.groups(shorter=6,equal=6))['chosen_profile'],'png45')

    def test_sixty_second_truncation_cannot_masquerade_as_actual45(self):
        groups=self.groups()
        groups['png45'][0]['budget']=60
        with self.assertRaises(AssertionError):
            choose_primary(groups)

    def test_suite_has84_fresh_jobs_without_native_encoding_leak(self):
        cases=[dict(game=f'g{i}',task=f't{i}') for i in range(14)]
        suite=development_suite(dict(wall_budget_sec=60,action_budget=400),cases,'model')
        self.assertEqual(suite['seeds'],[151,167])
        rows=make_runs(copy.deepcopy(suite))
        self.assertEqual(len(rows),84)
        self.assertEqual(sum(row['harness']=='gameworld' for row in rows),28)
        for row in rows:
            if row['harness']=='gameworld':
                self.assertEqual(row['parameters'],dict(wall_budget_sec=60,png_encoding='default'))


if __name__ == '__main__':
    unittest.main()
