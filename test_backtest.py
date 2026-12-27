"""Offline tests for the revised tune/holdout backtest."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import backtest as bt
from Predictions import f1_scoring as fs
import test_scoring as fixtures


def forecast(drivers=('AAA', 'BBB', 'CCC', 'DDD'), scores=(4., 3., 2., 1.)):
    return pd.DataFrame({'Driver': list(drivers), 'PredictionScore': list(scores)})


class BacktestTests(unittest.TestCase):
    def test_primary_metrics_include_retirement(self):
        actual = fixtures.example_results().rename(columns={'Position': 'ActualPosition'})
        # DDD retires, but the model puts DDD first.
        metrics = bt.evaluate(forecast(scores=(3., 2., 1., 4.)), actual)
        self.assertEqual(metrics['n'], 4)
        self.assertEqual(metrics['n_finishers'], 3)
        self.assertAlmostEqual(metrics['mae'], 1.5)
        self.assertAlmostEqual(metrics['finishers_mae'], 1.)

    def test_missing_and_extra_drivers_rejected(self):
        actual = fixtures.example_results().rename(columns={'Position': 'ActualPosition'})
        with self.assertRaisesRegex(ValueError, 'Roster mismatch'):
            bt.evaluate(forecast().iloc[:3], actual)
        with self.assertRaisesRegex(ValueError, 'Roster mismatch'):
            bt.evaluate(forecast(drivers=('AAA', 'BBB', 'CCC', 'NEW')), actual)

    def test_invalid_actual_positions_rejected(self):
        actual = fixtures.example_results().rename(columns={'Position': 'ActualPosition'})
        for bad in [np.nan, 0., 2., 1.5, np.inf]:
            data = actual.copy()
            data.loc[0, 'ActualPosition'] = bad
            with self.assertRaises(ValueError):
                bt.evaluate(forecast(), data)

    def test_duplicate_predictions_rejected(self):
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            bt.evaluate(forecast(drivers=('AAA', 'AAA', 'CCC', 'DDD')), fixtures.example_results())

    def test_ties_invariant_to_row_order(self):
        actual = fixtures.example_results()
        prediction = forecast(scores=(1., 1., 1., 1.))
        a = bt.evaluate(prediction, actual)
        b = bt.evaluate(prediction.iloc[::-1], actual.iloc[::-1])
        self.assertEqual(a['mae'], b['mae'])
        self.assertEqual(a['podium_hits'], 2.25)
        self.assertEqual(a['top5_overlap'], 4.)
        self.assertTrue(np.isnan(a['spearman']))

    def test_no_ties_overlap_is_integer(self):
        actual = fixtures.example_results()
        metrics = bt.evaluate(forecast(), actual)
        self.assertEqual(metrics['podium_hits'], 3.)

    def test_baseline_preserves_entire_field_and_retirees(self):
        roster = pd.DataFrame({'Driver': ['AAA', 'BBB', 'NEW']})
        history = fixtures.example_results()
        out = bt.position_baseline(roster, history, 'Position')
        self.assertEqual(set(out['Driver']), {'AAA', 'BBB', 'NEW'})
        self.assertTrue(np.isfinite(out['PredictionScore']).all())
        self.assertEqual(out.set_index('Driver').loc['NEW', 'PredictionScore'], -2.)
        full = bt.position_baseline(history[['Driver']], history, 'Position')
        self.assertEqual(full.set_index('Driver').loc['DDD', 'PredictionScore'], -4.)

    def test_ablation_does_not_rescale(self):
        weights = {'a': .5, 'b': .3, 'c': .2}
        self.assertEqual(bt.make_ablated(weights, 'b'), {'a': .5, 'b': 0., 'c': .2})
        self.assertEqual(weights['b'], .3)

    def test_splits_reject_overlap_duplicates_and_interleaving(self):
        for tune, holdout in [([2, 3], [3, 4]), ([2, 2], [3]), ([2, 4], [3, 5]),
                              ([], [3]), ([1], [3])]:
            with self.assertRaises(ValueError):
                bt.validate_splits(tune, holdout)
        self.assertEqual(bt.validate_splits([3, 2], [5, 4]), ([2, 3], [4, 5]))

    def test_disabled_feature_not_ablated_again(self):
        race, _ = bt.build_variants()
        if fs.RACE_WEIGHTS['position_change'] == 0:
            self.assertNotIn('No position_change', race)

    def test_summary_rejects_unequal_event_coverage(self):
        metric = bt.evaluate(forecast(), fixtures.example_results())
        rows = [dict(label='A', round=2, **metric), dict(label='B', round=2, **metric),
                dict(label='A', round=3, **metric)]
        with self.assertRaisesRegex(ValueError, 'different rounds'):
            bt.summary_table(rows, ['A', 'B'])

    def test_event_only_loads_target_after_predictions(self):
        race, _ = fixtures.ScoringTests()._components()
        sequence = []
        def build(*args, **kwargs):
            sequence.append('features')
            return race, {}
        def results(year, round_num):
            sequence.append('truth' if round_num == 3 else 'previous')
            return fixtures.example_results()
        with patch.object(fs, 'build_race_components', side_effect=build), \
             patch.object(fs, 'get_race_results', side_effect=results):
            rows = bt.run_event(2026, 3, 'race', 'holdout')
        self.assertEqual(sequence, ['features', 'previous', 'truth'])
        self.assertTrue(all(r['n'] == 4 for r in rows))

    def test_main_end_to_end_synthetic(self):
        race, quali = fixtures.ScoringTests()._components()
        fake_fastf1 = types.SimpleNamespace(Cache=types.SimpleNamespace(enable_cache=lambda *a: None))
        with tempfile.TemporaryDirectory() as directory:
            with patch('sys.argv', ['backtest.py', '--year', '2026', '--tune-rounds', '2',
                                    '--holdout-rounds', '3', '--no-show', '--output-dir', directory]), \
                 patch.object(fs, 'fastf1', fake_fastf1), \
                 patch.object(fs, 'build_race_components', return_value=(race, {})), \
                 patch.object(fs, 'build_quali_components', return_value=(quali, {})), \
                 patch.object(fs, 'get_race_results', return_value=fixtures.example_results()), \
                 patch.object(fs, 'get_quali_results', return_value=fixtures.example_results()), redirect_stdout(StringIO()):
                bt.main()
            for kind in ['race', 'quali']:
                summary = pd.read_csv(Path(directory) / f'backtest_{kind}_summary.csv')
                self.assertEqual(set(summary['split']), {'tune', 'holdout', 'all'})
                self.assertTrue(summary['complete'].all())
                self.assertTrue((Path(directory) / f'backtest_{kind}.png').is_file())
            self.assertTrue(pd.read_csv(Path(directory) / 'backtest_failures.csv').empty)

    def test_failure_drops_entire_event_and_logs_it(self):
        race, quali = fixtures.ScoringTests()._components()
        fake_fastf1 = types.SimpleNamespace(Cache=types.SimpleNamespace(enable_cache=lambda *a: None))
        wrong = fixtures.example_results()
        wrong.loc[3, 'Driver'] = 'NEW'
        def results(year, r):
            return wrong if r == 3 else fixtures.example_results()
        with tempfile.TemporaryDirectory() as directory:
            with patch('sys.argv', ['backtest.py', '--tune-rounds', '2', '--holdout-rounds', '3',
                                    '--no-show', '--output-dir', directory]), \
                 patch.object(fs, 'fastf1', fake_fastf1), \
                 patch.object(fs, 'build_race_components', return_value=(race, {})), \
                 patch.object(fs, 'build_quali_components', return_value=(quali, {})), \
                 patch.object(fs, 'get_race_results', side_effect=results), \
                 patch.object(fs, 'get_quali_results', side_effect=results), redirect_stdout(StringIO()):
                with self.assertRaisesRegex(SystemExit, 'Backtest incomplete'):
                    bt.main()
            for kind in ['race', 'quali']:
                rows = pd.read_csv(Path(directory) / f'backtest_{kind}_results.csv')
                self.assertEqual(set(rows['round']), {2})
                self.assertFalse((Path(directory) / f'backtest_{kind}.png').exists())
            failures = pd.read_csv(Path(directory) / 'backtest_failures.csv')
            self.assertEqual(len(failures), 2)
            self.assertTrue(failures['error'].str.contains('Roster mismatch').all())


if __name__ == '__main__':
    unittest.main()
