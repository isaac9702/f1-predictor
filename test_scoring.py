"""Offline regression tests: python -m unittest -v test_scoring.
Synthetic data/mocks test behaviour; these tests do not measure forecast accuracy.
"""
import importlib
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from Predictions import f1_scoring as fs


def example_results():
    return fs.classify_results(pd.DataFrame({
        'Driver': ['AAA', 'BBB', 'CCC', 'DDD'],
        'Team': ['One', 'One', 'Two', 'Two'],
        'Position': [1., 3., 2., 4.], 'GridPosition': [2., 1., 4., 3.],
        'Status': ['Finished', '+1 Lap', 'Finished', 'Engine'],
        'Laps': [30, 29, 30, 3],
    }))


def example_laps():
    rows = []
    for lap in range(1, 25):
        for driver, team, time in [('AAA', 'One', 90.), ('BBB', 'One', 91.),
                                   ('CCC', 'Two', 92.), ('DDD', 'Two', 93.)]:
            rows.append(dict(Driver=driver, Team=team, LapTime=pd.Timedelta(seconds=time - .02 * lap),
                             LapNumber=lap, Compound='MEDIUM', TyreLife=float(lap),
                             IsAccurate=True, TrackStatus='1', PitInTime=pd.NaT,
                             PitOutTime=pd.NaT, Deleted=False))
    return pd.DataFrame(rows)


class ScoringTests(unittest.TestCase):
    def test_zscore_missing_and_constant(self):
        for values in [[np.nan, np.nan], [3., 3.], [np.inf, 1.]]:
            self.assertTrue(np.isfinite(fs.zscore(pd.Series(values))).all())
        self.assertEqual(fs.zscore(pd.Series([1., np.nan, 3.])).iloc[1], 0.)

    def test_statuses(self):
        statuses = ['Finished', '+1 Lap', '+2 Laps', 'Lapped', 'Engine',
                    'Did not start', 'Withdrawn', 'Disqualified', '', 'Retired']
        frame = fs.classify_results(pd.DataFrame({'Status': statuses,
                   'Laps': [60, 59, 58, 59, 20, 0, 0, 40, np.nan, 0]}))
        self.assertEqual(frame['Finished'].sum(), 4)
        self.assertEqual(frame['Retired'].sum(), 2)
        self.assertFalse(frame.loc[5, 'Started'])
        self.assertTrue(frame.loc[7, 'Started'])
        self.assertFalse(frame.loc[7, 'ReliabilityObserved'])
        self.assertFalse(frame.loc[8, 'ReliabilityObserved'])
        self.assertTrue(frame.loc[9, 'Retired'])  # First-lap retirement, not DNS.

    def test_actual_grid_and_pit_lane(self):
        data = example_results()
        data.loc[data['Driver'].eq('CCC'), 'GridPosition'] = 0.
        with patch.object(fs, 'get_race_results', return_value=data):
            out = fs.get_round_grid_and_finish(2026, 1).set_index('Driver')
        self.assertEqual(out.loc['AAA', 'PositionChange'], 1.)
        self.assertNotIn('CCC', out.index)
        self.assertNotIn('DDD', out.index)

    def test_smoothed_reliability(self):
        with patch.object(fs, 'get_race_results', return_value=example_results()):
            dnf = fs.load_dnf_history(2026, 2, 10).set_index('Driver')
        self.assertGreater(dnf.loc['AAA', 'DNFRate'], 0.)
        self.assertLess(dnf.loc['DDD', 'DNFRate'], 1.)
        self.assertIn('field_dnf_rate', dnf.attrs)

    def test_dns_not_in_reliability_denominator(self):
        data = example_results()
        data.loc[3, ['Status', 'Laps']] = ['Did not start', 0]
        data = fs.classify_results(data)
        with patch.object(fs, 'get_race_results', return_value=data):
            dnf = fs.load_dnf_history(2026, 2, 10).set_index('Driver')
        self.assertEqual(dnf.loc['DDD', 'RoundsStarted'], 0)
        self.assertEqual(dnf.loc['DDD', 'DNFCount'], 0)

    def test_roster_latest_result_not_pace(self):
        with patch.object(fs, 'get_race_results', return_value=example_results()):
            with self.assertWarns(UserWarning):
                roster = fs.resolve_roster(2026, 3)
        self.assertIn('DDD', set(roster['Driver']))

    def test_roster_duplicate_and_third_seat_rejected(self):
        with self.assertRaises(ValueError):
            fs.validate_roster(pd.DataFrame({'Driver': ['AAA', 'AAA'], 'Team': ['A', 'B']}))
        with self.assertRaises(ValueError):
            fs.validate_roster(pd.DataFrame({'Driver': ['A', 'B', 'C'], 'Team': ['T'] * 3}))

    def test_override_date_scope(self):
        roster = example_results()[['Driver', 'Team']]
        override = dict(year=2026, start_round=3, end_round=4,
                        remove=['BBB'], team_reassignments={'NEW': 'One'})
        self.assertIn('BBB', fs.apply_roster_overrides(roster, override, 2, year=2026)['Driver'].values)
        self.assertIn('BBB', fs.apply_roster_overrides(roster, override, 3, year=2025)['Driver'].values)
        changed = fs.apply_roster_overrides(roster, override, 3, verbose=False, year=2026)
        self.assertEqual(set(changed['Driver']), {'AAA', 'NEW', 'CCC', 'DDD'})

    def test_race_matched_pace(self):
        team, driver = fs.race_pace_from_laps(example_laps())
        self.assertGreater(team.set_index('Team').loc['One', 'Race_Pace_Pct'],
                           team.set_index('Team').loc['Two', 'Race_Pace_Pct'])
        driver = driver.set_index('Driver')
        self.assertGreater(driver.loc['AAA', 'SameCar_Race_Pct'], driver.loc['BBB', 'SameCar_Race_Pct'])

    def test_pace_excludes_deleted_and_unsafe_laps(self):
        laps = example_laps()
        laps['Deleted'] = True
        teams, drivers = fs.race_pace_from_laps(laps)
        self.assertTrue(teams.empty and drivers.empty)
        laps = example_laps()
        laps['TrackStatus'] = '14'
        teams, drivers = fs.race_pace_from_laps(laps)
        self.assertTrue(teams.empty and drivers.empty)

    def test_teammates_require_similar_tyre_age(self):
        laps = example_laps()
        laps.loc[laps['Driver'].isin(['BBB', 'DDD']), 'TyreLife'] += 10
        _, driver = fs.race_pace_from_laps(laps)
        self.assertTrue(driver.empty)

    def test_first_round_requires_roster(self):
        with self.assertRaisesRegex(ValueError, 'roster CSV'):
            fs.resolve_roster(2026, 1)

    def test_round1_neutral_and_no_future_reads(self):
        roster = example_results()[['Driver', 'Team']]
        with patch.object(fs, 'get_target_category', return_value=('Test GP', None)), \
             patch.object(fs, 'get_race_results', side_effect=AssertionError('Future read')), \
             patch.object(fs, 'get_quali_results', side_effect=AssertionError('Future read')):
            race, _ = fs.build_race_components(2026, 1, target_roster=roster)
            quali, _ = fs.build_quali_components(2026, 1, target_roster=roster)
        for scored in [fs.score_race(race, fs.RACE_WEIGHTS), fs.score_quali(quali, fs.QUALI_WEIGHTS)]:
            self.assertEqual(len(scored), 4)
            self.assertTrue(scored['PredictionScore'].eq(0.).all())
            self.assertTrue(scored['PredictedRank'].eq(2.5).all())

    def _components(self):
        roster = example_results()[['Driver', 'Team']]
        team, driver = fs.race_pace_from_laps(example_laps())
        qteam = team.rename(columns={'Race_Pace_Pct': 'Quali_Pace_Pct'})
        qdriver = driver.rename(columns={'SameCar_Race_Pct': 'SameCar_Quali_Pct'})
        def race_results(year, r):
            self.assertLess(r, 3)
            return example_results()
        def quali_results(year, r):
            self.assertLess(r, 3)
            return example_results()
        with patch.object(fs, 'get_target_category', return_value=('Test GP', 'Balanced')), \
             patch.object(fs, 'get_event_name', return_value='British Grand Prix'), \
             patch.object(fs, 'get_race_results', side_effect=race_results), \
             patch.object(fs, 'get_quali_results', side_effect=quali_results), \
             patch.object(fs, 'compute_round_race_pace', return_value=(team, driver)), \
             patch.object(fs, 'compute_round_quali_pace', return_value=(qteam, qdriver)):
            race, _ = fs.build_race_components(2026, 3, target_roster=roster)
            quali, _ = fs.build_quali_components(2026, 3, target_roster=roster)
        return race, quali

    def test_builders_horizon_and_finite_scoring(self):
        race, quali = self._components()
        for score in [fs.score_race(race, fs.RACE_WEIGHTS), fs.score_quali(quali, fs.QUALI_WEIGHTS)]:
            self.assertEqual(len(score), 4)
            self.assertTrue(np.isfinite(score['PredictionScore']).all())

    def test_no_input_mutation(self):
        race, _ = self._components()
        before = race.copy(deep=True)
        fs.score_race(race, fs.RACE_WEIGHTS)
        pd.testing.assert_frame_equal(before, race)

    def test_track_evidence_after_standardisation(self):
        race, _ = self._components()
        race['RelativeFit'] = [-.001, -.001, .001, .001]
        race['TrackFitRounds'] = 1
        low = fs.score_race(race, fs.RACE_WEIGHTS).set_index('Driver')['Z_track_fit'].sort_index()
        race['TrackFitRounds'] = 10
        high = fs.score_race(race, fs.RACE_WEIGHTS).set_index('Driver')['Z_track_fit'].sort_index()
        self.assertTrue((low.abs() < high.abs()).all())
        self.assertAlmostEqual(low.abs().max(), 1 / 6)

    def test_invalid_weights_fail(self):
        race, _ = self._components()
        for weights in [{}, {'nonsense': 1.}, {'recent_finish': -1.}, {'recent_finish': np.nan}]:
            with self.assertRaises(ValueError):
                fs.score_race(race, weights)

    def test_unknown_driver_kept_and_given_reliability_prior(self):
        roster = pd.DataFrame({'Driver': ['AAA', 'NEW'], 'Team': ['One', 'One']})
        with patch.object(fs, 'get_target_category', return_value=('Test GP', None)), \
             patch.object(fs, 'get_race_results', return_value=example_results()), \
             patch.object(fs, 'compute_round_race_pace', return_value=fs._empty_pace('Race')):
            race, _ = fs.build_race_components(2026, 2, target_roster=roster)
        new = race.set_index('Driver').loc['NEW']
        self.assertGreater(new['DNFRate'], 0.)
        self.assertEqual(len(fs.score_race(race, fs.RACE_WEIGHTS)), 2)

    def test_target_detection_future_and_failed_history(self):
        with patch.dict(sys.modules, {'fastf1': types.ModuleType('fastf1')}):
            predictor = importlib.import_module('predictor')
        now = pd.Timestamp.now(tz='UTC')
        schedule = pd.DataFrame([dict(RoundNumber=1, EventName='Past', Session5='Race',
                                      Session5DateUtc=now - pd.Timedelta(days=10)),
                                 dict(RoundNumber=2, EventName='Next', Session5='Race',
                                      Session5DateUtc=now + pd.Timedelta(days=10))])
        results = example_results().rename(columns={'Driver': 'Abbreviation', 'Team': 'TeamName'})
        session = types.SimpleNamespace(results=results, load=lambda **kwargs: None)
        fake = types.SimpleNamespace(get_event_schedule=lambda *a, **k: schedule,
                                     get_session=lambda *a, **k: session)
        with patch.object(predictor, 'fastf1', fake):
            self.assertEqual(predictor.detect_next_target_round(2026), (2, 'Next'))
        fake.get_session = lambda *a, **k: (_ for _ in ()).throw(OSError('network failure'))
        with patch.object(predictor, 'fastf1', fake), self.assertRaisesRegex(RuntimeError, 'historical R1'):
            predictor.detect_next_target_round(2026)

    def test_quali_uses_q1_and_excludes_deleted(self):
        q1 = example_laps()
        # Fabricate an impossibly quick deleted lap; it must never be selected.
        bad = q1.iloc[[0]].copy()
        bad['LapTime'] = pd.Timedelta(seconds=1)
        bad['Deleted'] = True
        q1 = pd.concat([q1, bad], ignore_index=True)
        class Laps:
            def split_qualifying_sessions(self):
                return [q1, example_laps(), example_laps()]
        session = types.SimpleNamespace(laps=Laps())
        fs.compute_round_quali_pace.cache_clear()
        with patch.object(fs, '_session', return_value=session):
            team, drivers = fs.compute_round_quali_pace(2026, 1)
        self.assertTrue(team['Quali_Pace_Pct'].between(95, 105).all())
        self.assertGreater(drivers.set_index('Driver').loc['AAA', 'SameCar_Quali_Pct'], 100.)
        fs.compute_round_quali_pace.cache_clear()

    def test_entry_list_without_classification_rejected(self):
        session = types.SimpleNamespace(results=pd.DataFrame({'Abbreviation': ['AAA'], 'TeamName': ['One'], 'Position': [0], 'Status': ['']}))
        with self.assertRaises(ValueError):
            fs._results(session, True)

    def test_backtest_roster_validation_and_ties(self):
        with patch.dict(sys.modules, {'fastf1': types.ModuleType('fastf1')}):
            bt = importlib.import_module('backtest')
        actual = example_results()
        pred = fs._finish(pd.DataFrame({'Driver': actual['Driver'], 'PredictionScore': [0., 0., 0., 0.]}))
        metrics = bt.evaluate(pred, actual)
        self.assertAlmostEqual(metrics['top3_recall'], .75)
        self.assertTrue(np.isnan(metrics['spearman']))
        with self.assertRaisesRegex(ValueError, 'Roster mismatch'):
            bt.evaluate(pred.iloc[:3], actual)


if __name__ == '__main__':
    unittest.main()
