"""A development profile must only run on its declared controller."""
import ast
import copy
from pathlib import Path
import re
import unittest

from run_harness_rt_parallel import make_runs

ROOT = Path(__file__).resolve().parents[2]


class ProfileMaskTests(unittest.TestCase):
    def suite(self):
        return dict(cases=[dict(game='fixture', task='fixture')], seeds=[151, 167],
            harnesses=['gameworld', 'livestar-stream-action'],
            parameters=dict(wall_budget_sec=60), profiles={
                'native60': dict(wall_budget_sec=60, png_encoding='default'),
                'png60': dict(wall_budget_sec=60, png_encoding='speed'),
                'png45': dict(wall_budget_sec=45, png_encoding='speed')},
            profile_harnesses={'native60': ['gameworld'], 'png60': ['livestar-stream-action'],
                               'png45': ['livestar-stream-action']})

    def test_native_reference_and_two_candidates_generate_only_three_arms(self):
        rows = make_runs(self.suite())
        self.assertEqual(len(rows), 6)
        self.assertEqual(len({r['run_id'] for r in rows}), 6)
        for seed in (151, 167):
            group = [r for r in rows if r['seed'] == seed]
            self.assertEqual({(r['harness'], r['profile']) for r in group}, {
                ('gameworld', 'native60'), ('livestar-stream-action', 'png60'),
                ('livestar-stream-action', 'png45')})
            native = next(r for r in group if r['harness'] == 'gameworld')
            self.assertEqual(native['parameters'], dict(wall_budget_sec=60, png_encoding='default'))

    def test_missing_profile_or_unknown_harness_is_rejected(self):
        for change in ('missing', 'unknown', 'empty'):
            suite = self.suite()
            if change == 'missing':
                del suite['profile_harnesses']['native60']
            else:
                suite['profile_harnesses']['native60'] = ['unknown'] if change == 'unknown' else []
            with self.subTest(change=change), self.assertRaises(AssertionError):
                make_runs(suite)

    def test_unmasked_generation_matches_original_frozen_function(self):
        reference = ROOT / 'results/fast_png_preparation/reference/benchmark/scripts/run_harness_rt_parallel.py'
        function = next(n for n in ast.parse(reference.read_text()).body
                        if isinstance(n, ast.FunctionDef) and n.name == 'make_runs')
        namespace = dict(re=re)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])), str(reference), 'exec'), namespace)
        suite = self.suite()
        del suite['profile_harnesses']
        self.assertEqual(make_runs(copy.deepcopy(suite)), namespace['make_runs'](copy.deepcopy(suite)))


if __name__ == '__main__':
    unittest.main()
