"""Backtest with separate tune/holdout reports and comparison charts.

Run: python backtest.py
Optional: python backtest.py --year 2025 --tune-rounds 3 4 5 6 7 8 \
                            --holdout-rounds 9 10 11 12 13 14 --no-show
Requires the revised Predictions/f1_scoring.py supplied with this project.
This evaluates configured weights; it does not automatically tune them.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from Predictions import f1_scoring as fs

YEAR = 2026
TUNE_ROUNDS = list(range(3, 9))
HOLDOUT_ROUNDS = list(range(9, 15))
ALL_ROUNDS = TUNE_ROUNDS + HOLDOUT_ROUNDS
ROSTER_DIRECTORY = None
SHOW_FIGURES = True


def validate_splits(tune_rounds, holdout_rounds):
    if not tune_rounds or not holdout_rounds:
        raise ValueError('Supply nonempty tune and holdout round lists.')
    for name, rounds in [('tune', tune_rounds), ('holdout', holdout_rounds)]:
        if any(not isinstance(r, int) or isinstance(r, bool) or r < 2 for r in rounds):
            raise ValueError(f'{name} rounds must be integers of at least 2.')
        if len(rounds) != len(set(rounds)):
            raise ValueError(f'Duplicate rounds in {name} split.')
    if set(tune_rounds) & set(holdout_rounds):
        raise ValueError('Tune and holdout rounds must not overlap.')
    if max(tune_rounds) >= min(holdout_rounds):
        raise ValueError('Every tune round must precede every holdout round.')
    return sorted(tune_rounds), sorted(holdout_rounds)


def make_ablated(weights, remove_key):
    """Remove one term without changing the other terms or DNF penalty."""
    if remove_key not in weights:
        raise ValueError(f'Unknown component: {remove_key}')
    out = dict(weights)
    out[remove_key] = 0.
    if sum(out.values()) <= 0:
        raise ValueError('Ablation would leave no positive weights.')
    return out


def actual_race_result(year, round_num):
    results = fs.get_race_results(year, round_num)
    return results[['Driver', 'Position', 'Finished']].rename(
        columns={'Position': 'ActualPosition'}).copy()


def actual_quali_result(year, round_num):
    return fs.get_quali_results(year, round_num)[['Driver', 'Position']].rename(
        columns={'Position': 'ActualPosition'}).copy()


def _check_drivers(frame, label):
    if frame.empty or 'Driver' not in frame:
        raise ValueError(f'{label} is empty or lacks Driver.')
    if frame['Driver'].isna().any() or frame['Driver'].duplicated().any():
        raise ValueError(f'{label} has missing or duplicate drivers.')


def _rank_prediction(prediction):
    """Reconstruct average tied rank from scores, not display-row numbers."""
    _check_drivers(prediction, 'Prediction')
    if 'PredictionScore' not in prediction:
        raise ValueError('Pass full scored predictions, including PredictionScore, to preserve ties.')
    out = prediction[['Driver', 'PredictionScore']].copy()
    out['PredictionScore'] = pd.to_numeric(out['PredictionScore'], errors='coerce')
    if not np.isfinite(out['PredictionScore']).all():
        raise ValueError('Prediction scores must all be finite.')
    out['PredictedRank'] = out['PredictionScore'].rank(ascending=False, method='average')
    return out


def _rank_correlation(rank, actual):
    if len(rank) < 2 or rank.nunique() < 2 or actual.nunique() < 2:
        return np.nan
    return float(rank.rank(method='average').corr(actual.rank(method='average')))


def _top_k_hits(merged, k):
    """Expected overlap count under uniform ordering within equal-score ties.

    Without ties this is the original integer overlap metric. A boundary tie
    gets fractional credit rather than an arbitrary alphabetical advantage.
    """
    k = min(k, len(merged))
    actual_top = set(merged.nsmallest(k, 'ActualPosition')['Driver'])
    hits = 0.
    for score, tied in merged.groupby('PredictionScore'):
        ahead = int(merged['PredictionScore'].gt(score).sum())
        inclusion_probability = np.clip((k - ahead) / len(tied), 0., 1.)
        hits += inclusion_probability * tied['Driver'].isin(actual_top).sum()
    return float(hits)


def evaluate(predicted_df, actual_df):
    """Primary metrics cover all supplied official positions, including DNFs.

    Finishers-only MAE/correlation are separately named diagnostics. Missing
    official positions fail the event instead of silently changing its field.
    """
    predicted = _rank_prediction(predicted_df)
    actual = actual_df.copy()
    if 'ActualPosition' not in actual and 'Position' in actual:
        actual = actual.rename(columns={'Position': 'ActualPosition'})
    _check_drivers(actual, 'Actual results')
    if 'ActualPosition' not in actual:
        raise ValueError('Actual results lack ActualPosition.')
    actual['ActualPosition'] = pd.to_numeric(actual['ActualPosition'], errors='coerce')
    positions = actual['ActualPosition']
    if (not np.isfinite(positions).all() or not positions.gt(0).all()
            or not positions.mod(1).eq(0).all() or positions.duplicated().any()):
        raise ValueError('Official positions are missing, nonpositive, fractional or duplicated. '
                         'Resolve the classification rather than dropping entrants.')
    expected, supplied = set(actual['Driver']), set(predicted['Driver'])
    if expected != supplied:
        raise ValueError(f'Roster mismatch: missing predictions={sorted(expected - supplied)}, '
                         f'extra predictions={sorted(supplied - expected)}. Supply a dated roster CSV.')
    # Retain actual columns only; prevent conflicts with the model's own features.
    actual_cols = ['Driver', 'ActualPosition'] + (['Finished'] if 'Finished' in actual else [])
    merged = predicted.merge(actual[actual_cols], on='Driver', validate='one_to_one')
    rank, target = merged['PredictedRank'], merged['ActualPosition']
    metrics = dict(mae=float((rank - target).abs().mean()),
                   spearman=_rank_correlation(rank, target),
                   podium_hits=_top_k_hits(merged, 3),
                   top5_overlap=_top_k_hits(merged, 5), n=len(merged),
                   finishers_mae=np.nan, finishers_spearman=np.nan, n_finishers=np.nan)
    metrics['top3_recall'] = metrics['podium_hits'] / min(3, len(merged))
    if 'Finished' in merged:
        finishers = merged[merged['Finished'].fillna(False).astype(bool)]
        metrics['n_finishers'] = len(finishers)
        if not finishers.empty:
            metrics['finishers_mae'] = float((finishers['PredictedRank'] - finishers['ActualPosition']).abs().mean())
            metrics['finishers_spearman'] = _rank_correlation(finishers['PredictedRank'], finishers['ActualPosition'])
    return metrics


def position_baseline(roster, history, column):
    """Predict the entire target field, including drivers absent from history."""
    _check_drivers(roster, 'Baseline roster')
    _check_drivers(history, 'Baseline history')
    if column not in history:
        raise ValueError(f'Baseline history lacks {column}.')
    out = roster[['Driver']].merge(history[['Driver', column]], on='Driver', how='left', validate='one_to_one')
    value = pd.to_numeric(out[column], errors='coerce').replace([np.inf, -np.inf], np.nan)
    # Unknown drivers have a neutral midfield prior, not an invented last place.
    value = value.where(value.gt(0)).fillna((len(roster) + 1) / 2)
    out['PredictionScore'] = -value
    out['PredictedRank'] = out['PredictionScore'].rank(ascending=False, method='average')
    out = out.sort_values(['PredictionScore', 'Driver'], ascending=[False, True]).reset_index(drop=True)
    out['PredictedPosition'] = out.index + 1
    return out


def build_variants():
    race = {'Full model': (dict(fs.RACE_WEIGHTS), fs.DNF_PENALTY_MAX_Z)}
    for key, value in fs.RACE_WEIGHTS.items():
        if value > 0:  # An already-disabled term is not a useful ablation.
            race[f'No {key}'] = (make_ablated(fs.RACE_WEIGHTS, key), fs.DNF_PENALTY_MAX_Z)
    race['No DNF penalty'] = (dict(fs.RACE_WEIGHTS), 0.)
    quali = {'Full model': dict(fs.QUALI_WEIGHTS)}
    for key, value in fs.QUALI_WEIGHTS.items():
        if value > 0:
            quali[f'No {key}'] = make_ablated(fs.QUALI_WEIGHTS, key)
    return race, quali


def run_event(year, target_round, kind, split, supplied_roster=None):
    """Build every variant first, then evaluate; commit an event atomically."""
    race_variants, quali_variants = build_variants()
    if kind == 'race':
        components, _ = fs.build_race_components(year, target_round, target_roster=supplied_roster)
        predictions = {label: fs.score_race(components, weights, penalty)
                       for label, (weights, penalty) in race_variants.items()}
        recent_col = 'RecentFinishPosition'
        recent_label = 'Baseline: recent median finish'
        previous_loader = fs.get_race_results
        actual_loader = actual_race_result
        previous_label = 'Baseline: repeat last race'
    elif kind == 'quali':
        components, _ = fs.build_quali_components(year, target_round, target_roster=supplied_roster)
        predictions = {label: fs.score_quali(components, weights)
                       for label, weights in quali_variants.items()}
        recent_col = 'RecentQualiPosition'
        recent_label = 'Baseline: recent median quali'
        previous_loader = fs.get_quali_results
        actual_loader = actual_quali_result
        previous_label = 'Baseline: repeat last quali'
    else:
        raise ValueError('kind must be race or quali.')
    roster = components[['Driver', 'Team']]
    predictions[recent_label] = position_baseline(roster, components, recent_col)
    previous = previous_loader(year, target_round - 1)
    predictions[previous_label] = position_baseline(roster, previous, 'Position')
    # Target results are ground truth only; they never populate features/roster.
    actual = actual_loader(year, target_round)
    return [dict(label=label, round=target_round, split=split,
                 **evaluate(prediction, actual)) for label, prediction in predictions.items()]


def summary_table(rows, order):
    """Require each variant/baseline to cover exactly the same rounds."""
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame()
    if df.duplicated(['label', 'round']).any():
        raise ValueError('Duplicate model/round results in summary.')
    if set(df['label']) != set(order):
        raise ValueError('A comparison model is missing from the summary.')
    coverage = df.groupby('label')['round'].agg(lambda x: frozenset(x))
    if len(set(coverage)) != 1:
        raise ValueError('Models cover different rounds; refusing an unfair comparison.')
    table = df.groupby('label').agg(
        AvgMAE=('mae', 'mean'), AvgSpearman=('spearman', 'mean'),
        AvgPodiumHits=('podium_hits', 'mean'), AvgTop5Overlap=('top5_overlap', 'mean'),
        AvgFinishersMAE=('finishers_mae', 'mean'),
        AvgFinishersSpearman=('finishers_spearman', 'mean'),
        AvgDrivers=('n', 'mean'), AvgFinishers=('n_finishers', 'mean'),
        Rounds=('round', 'nunique'), CorrelationRounds=('spearman', 'count'))
    return table.reindex(order)


def summarise(rows, order, title, figure_path, tune_rounds=None, holdout_rounds=None,
              show=False, summary_path=None):
    tune_rounds = TUNE_ROUNDS if tune_rounds is None else tune_rounds
    holdout_rounds = HOLDOUT_ROUNDS if holdout_rounds is None else holdout_rounds
    if not rows:
        Path(figure_path).unlink(missing_ok=True)
        if summary_path is not None:
            pd.DataFrame(columns=['label', 'split', 'Rounds', 'complete']).to_csv(summary_path, index=False)
        print(f'\nNo {title} results to summarise.')
        return
    df = pd.DataFrame(rows)
    saved_tables = []
    for split, requested in [('tune', tune_rounds), ('holdout', holdout_rounds),
                             ('all', tune_rounds + holdout_rounds)]:
        sub = df if split == 'all' else df[df['split'].eq(split)]
        if sub.empty:
            print(f'\n{title}: no successful {split} rounds out of {len(requested)} requested.')
            continue
        table = summary_table(sub.to_dict('records'), order)
        completed = sorted(sub['round'].unique())
        incomplete = len(completed) != len(requested)
        status = 'INCOMPLETE subset' if incomplete else 'complete'
        print(f'\n{title} — {split.upper()}: {len(completed)}/{len(requested)} rounds ({status})')
        print(f'Included rounds: {completed}')
        print(table.to_string(float_format=lambda x: f'{x:.3f}'))
        if split == 'all':
            print('ALL is descriptive only; do not select weights using combined tune/holdout results.')
        saved_tables.append(table.reset_index().assign(split=split, requested_rounds=len(requested), complete=not incomplete))
    if summary_path is not None:
        pd.concat(saved_tables, ignore_index=True).to_csv(summary_path, index=False)
    holdout = df[df['split'].eq('holdout')]
    if holdout.empty:
        Path(figure_path).unlink(missing_ok=True)
        return
    table = summary_table(holdout.to_dict('records'), order)
    colors = ['mediumseagreen' if label == 'Full model' else
              'lightcoral' if label.startswith('Baseline') else 'steelblue' for label in table.index]
    fig, axes = plt.subplots(1, 2, figsize=(max(16, len(table) * 1.35), 8))
    axes[0].bar(table.index, table['AvgMAE'], color=colors)
    axes[0].set_ylabel('Average position error (lower is better)')
    axes[0].set_title('MAE — all official result positions')
    axes[1].bar(table.index, table['AvgSpearman'], color=colors)
    axes[1].set_ylabel('Average rank correlation (higher is better)')
    axes[1].set_title('Spearman correlation (undefined for all-tied forecasts)')
    axes[1].set_ylim(-1, 1)
    for axis in axes:
        axis.tick_params(axis='x', rotation=45)
        for label in axis.get_xticklabels():
            label.set_ha('right')
    completed = holdout['round'].nunique()
    incomplete = completed != len(holdout_rounds)
    fig.suptitle(f'{title} — HOLDOUT: {completed}/{len(holdout_rounds)} requested rounds'
                 + (' — INCOMPLETE SUBSET' if incomplete else '')
                 + '\nGreen = full model; blue = component removed; red = baselines')
    fig.tight_layout()
    fig.savefig(figure_path, dpi=200, bbox_inches='tight')
    if not show:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--year', type=int, default=YEAR)
    parser.add_argument('--tune-rounds', type=int, nargs='+', default=TUNE_ROUNDS)
    parser.add_argument('--holdout-rounds', type=int, nargs='+', default=HOLDOUT_ROUNDS)
    parser.add_argument('--rosters', type=Path, default=ROSTER_DIRECTORY,
                        help='Optional dated CSVs: DIRECTORY/YEAR_roundN.csv, columns Driver,Team')
    parser.add_argument('--output-dir', type=Path, default=Path('figures'))
    parser.add_argument('--no-show', action='store_true')
    args = parser.parse_args()
    try:
        tune, holdout = validate_splits(args.tune_rounds, args.holdout_rounds)
    except ValueError as exc:
        parser.error(str(exc))
    if fs.fastf1 is None:
        raise SystemExit('Install dependencies first: python -m pip install -r requirements.txt')
    Path('f1_cache').mkdir(exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fs.fastf1.Cache.enable_cache('f1_cache')
    fs.clear_session_caches()
    print('Evaluating configured weights; no automatic weight optimisation is performed.')
    print('Primary race metrics include retirements; finishers-only metrics are separate diagnostics.')
    print('Top-three/top-five hits use fractional credit for tied-score boundaries.')
    print('Freeze weights after tune evaluation before treating holdout performance as a final test.')
    rows = {'race': [], 'quali': []}
    failures = []
    for target in tune + holdout:
        split = 'tune' if target in tune else 'holdout'
        supplied_roster = None
        roster_error = None
        if args.rosters is not None:
            try:
                supplied_roster = fs.validate_roster(pd.read_csv(args.rosters / f'{args.year}_round{target}.csv'))
            except Exception as exc:
                roster_error = exc
        print(f'\n=== {args.year} Round {target} ({split}) ===')
        for kind in ['race', 'quali']:
            try:
                if roster_error is not None:
                    raise ValueError(f'Cannot load dated roster: {roster_error}')
                event_rows = run_event(args.year, target, kind, split, supplied_roster)
                rows[kind].extend(event_rows)  # Only after every comparison succeeded.
                print(f'  {kind}: all variants/baselines evaluated.')
            except Exception as exc:
                failures.append(dict(year=args.year, round=target, split=split, kind=kind, error=str(exc)))
                print(f'  {kind} FAILED (whole event excluded): {exc}')
    failure_path = args.output_dir / 'backtest_failures.csv'
    pd.DataFrame(failures, columns=['year', 'round', 'split', 'kind', 'error']).to_csv(failure_path, index=False)
    race_variants, quali_variants = build_variants()
    orders = {'race': list(race_variants) + ['Baseline: recent median finish', 'Baseline: repeat last race'],
              'quali': list(quali_variants) + ['Baseline: recent median quali', 'Baseline: repeat last quali']}
    show = SHOW_FIGURES and not args.no_show
    for kind, title in [('race', 'RACE MODEL'), ('quali', 'QUALIFYING MODEL')]:
        columns = ['label', 'round', 'split', 'mae', 'spearman', 'podium_hits', 'top5_overlap',
                   'n', 'finishers_mae', 'finishers_spearman', 'n_finishers', 'top3_recall']
        pd.DataFrame(rows[kind], columns=columns).assign(year=args.year).to_csv(
            args.output_dir / f'backtest_{kind}_results.csv', index=False)
        summarise(rows[kind], orders[kind], title, args.output_dir / f'backtest_{kind}.png',
                  tune, holdout, show, args.output_dir / f'backtest_{kind}_summary.csv')
    print(f'\nSaved results, summaries, failure log and available charts under {args.output_dir}.')
    if show:
        plt.show()
        plt.close('all')
    if failures:
        raise SystemExit(f'Backtest incomplete: {len(failures)} event-types failed. '
                         f'See {failure_path}; summaries are labelled as subsets.')


if __name__ == '__main__':
    main()
