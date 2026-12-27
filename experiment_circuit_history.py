"""Controlled 0/.02/.05 historical circuit-fit experiment for the revised project.

Default: python experiment_circuit_history.py --no-show
Tune rounds 3-8 select separate race/quali coefficients. Those selections are
written BEFORE holdout rounds 9-14 are loaded. All holdout grid comparisons are
descriptive; the primary comparison is frozen selection versus coefficient 0.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import backtest as bt
from Predictions import f1_scoring as fs
from circuit_history import CircuitHistory, HistoryConfig, add_circuit_score


def weight_label(weight):
    return f'Circuit coefficient {weight:.2f}'


def experiment_spec(args, config, circuit_config):
    """Holdout-only runs refuse changed model/configuration after selection."""
    return dict(year=args.year, tune_rounds=args.tune_rounds, holdout_rounds=args.holdout_rounds,
                coefficients=args.weights, history=asdict(config), circuits=circuit_config,
                race_weights=fs.RACE_WEIGHTS, quali_weights=fs.QUALI_WEIGHTS,
                dnf_penalty=fs.DNF_PENALTY_MAX_Z,
                scoring_sha256=hashlib.sha256(Path(fs.__file__).read_bytes()).hexdigest(),
                evaluator_sha256=hashlib.sha256(Path(bt.__file__).read_bytes()).hexdigest(),
                history_sha256=hashlib.sha256(Path(__file__).with_name('circuit_history.py').read_bytes()).hexdigest(),
                roster_directory=str(args.rosters.resolve()) if args.rosters else None)


def collect_event(engine, year, round_num, kind, split, coefficients, roster):
    builder, scorer, weights = ((fs.build_race_components, fs.score_race, fs.RACE_WEIGHTS)
                               if kind == 'race' else
                               (fs.build_quali_components, fs.score_quali, fs.QUALI_WEIGHTS))
    components, _ = builder(year, round_num, target_roster=roster)
    baseline = scorer(components, weights)
    feature, details = engine.feature(year, round_num, roster, kind)
    predictions = {w: add_circuit_score(baseline, feature, w) for w in coefficients}
    # Nothing from this target's classification is used above this point.
    actual = (bt.actual_race_result if kind == 'race' else bt.actual_quali_result)(year, round_num)
    metrics = [dict(year=year, round=round_num, kind=kind, split=split,
                    coefficient=w, label=weight_label(w),
                    feature_drivers=int(feature['HistoryEditions'].gt(0).sum()),
                    mean_history_editions=float(feature['HistoryEditions'].mean()),
                    **bt.evaluate(prediction, actual)) for w, prediction in predictions.items()]
    tags = dict(TargetYear=year, TargetRound=round_num, Kind=kind, Split=split)
    prediction_rows = pd.concat([prediction.assign(Coefficient=w, **tags)
                                 for w, prediction in predictions.items()], ignore_index=True)
    return metrics, feature.assign(**tags), details.assign(**tags), prediction_rows


def validate_coverage(rows, coefficients, expected_rounds):
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError('No valid events for coefficient comparison.')
    if frame.duplicated(['round', 'coefficient']).any():
        raise ValueError('Duplicate round/coefficient comparison.')
    for w in coefficients:
        observed = set(frame.loc[frame['coefficient'].eq(w), 'round'])
        if observed != set(expected_rounds):
            raise ValueError(f'Incomplete coverage for coefficient {w}: {sorted(observed)}; expected {expected_rounds}.')
    return frame


def select_on_tune(rows, coefficients, tune_rounds):
    selected = {}
    for kind in ['race', 'quali']:
        subset = [r for r in rows if r['kind'] == kind and r['split'] == 'tune']
        data = validate_coverage(subset, coefficients, tune_rounds)
        scores = data.groupby('coefficient')['mae'].mean()
        best = scores.min()
        # Prefer no/smaller added feature when MAE ties to numerical precision.
        selected[kind] = float(min(w for w, value in scores.items() if abs(value - best) <= 1e-10))
    return selected


def comparison_summary(rows):
    frame = pd.DataFrame(rows)
    if frame.empty:
        return pd.DataFrame()
    output = []
    for (kind, split), group in frame.groupby(['kind', 'split']):
        reference = group[group['coefficient'].eq(0.)][['round', 'mae']].rename(columns={'mae': 'baseline_mae'})
        for w, variant in group.groupby('coefficient'):
            paired = variant.merge(reference, on='round', validate='one_to_one')
            difference = paired['mae'] - paired['baseline_mae']
            output.append(dict(kind=kind, split=split, coefficient=w,
                               rounds=len(paired), mae=paired['mae'].mean(),
                               delta_mae=difference.mean(),
                               spearman=paired['spearman'].mean(),
                               correlation_rounds=paired['spearman'].count(),
                               podium_hits=paired['podium_hits'].mean(),
                               top5_overlap=paired['top5_overlap'].mean(),
                               improved_rounds=int(difference.lt(-1e-10).sum()),
                               worsened_rounds=int(difference.gt(1e-10).sum()),
                               tied_rounds=int(difference.abs().le(1e-10).sum()),
                               mean_feature_drivers=paired['feature_drivers'].mean()))
    return pd.DataFrame(output)


def save_outputs(output_dir, metrics, features, details, predictions, failures, audit):
    columns = ['year', 'round', 'kind', 'split', 'coefficient', 'label', 'feature_drivers',
               'mean_history_editions', 'mae', 'spearman', 'podium_hits', 'top5_overlap', 'n',
               'finishers_mae', 'finishers_spearman', 'n_finishers', 'top3_recall']
    pd.DataFrame(metrics, columns=columns).to_csv(output_dir / 'round_metrics.csv', index=False)
    for frames, filename in [(features, 'driver_features.csv'), (details, 'historical_observations.csv'),
                              (predictions, 'predictions.csv')]:
        (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=['Status'])).to_csv(output_dir / filename, index=False)
    pd.DataFrame(failures, columns=['year', 'round', 'kind', 'split', 'error']).to_csv(output_dir / 'failures.csv', index=False)
    pd.DataFrame(audit, columns=['HistoryYear', 'HistoryRound', 'Kind', 'Status', 'Detail']).to_csv(output_dir / 'history_audit.csv', index=False)
    comparison_summary(metrics).to_csv(output_dir / 'coefficient_summary.csv', index=False)


def plot_comparison(summary, selection, path, show=False):
    holdout = summary[summary['split'].eq('holdout')]
    if holdout.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, kind in zip(axes, ['race', 'quali']):
        data = holdout[holdout['kind'].eq(kind)].sort_values('coefficient')
        chosen = selection[kind]
        colors = ['mediumseagreen' if abs(w - chosen) < 1e-10 else 'steelblue' for w in data['coefficient']]
        ax.bar([f'{w:.2f}' for w in data['coefficient']], data['delta_mae'], color=colors)
        ax.axhline(0, color='black', linewidth=.8)
        ax.set_title(f'{kind.upper()} — frozen tune choice: {chosen:.2f}')
        ax.set_xlabel('Additive circuit coefficient')
        ax.set_ylabel('Holdout MAE minus baseline (negative = better)')
    fig.suptitle('Historical circuit-fit experiment — green selected using tune rounds only')
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches='tight')
    if not show:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--year', type=int, default=2026)
    parser.add_argument('--tune-rounds', nargs='+', type=int, default=list(range(3, 9)))
    parser.add_argument('--holdout-rounds', nargs='+', type=int, default=list(range(9, 15)))
    parser.add_argument('--weights', nargs='+', type=float, default=[0., .02, .05])
    parser.add_argument('--phase', choices=['all', 'tune', 'holdout'], default='all')
    parser.add_argument('--years', type=int, default=3)
    parser.add_argument('--decay', type=float, default=.7)
    parser.add_argument('--rosters', type=Path)
    parser.add_argument('--circuit-config', type=Path,
                        help='Optional JSON with aliases and layout_start_year maps')
    parser.add_argument('--cache', type=Path, default=Path('f1_cache'))
    parser.add_argument('--output-dir', type=Path, default=Path('figures/circuit_experiment'))
    parser.add_argument('--no-show', action='store_true')
    args = parser.parse_args()
    try:
        args.tune_rounds, args.holdout_rounds = bt.validate_splits(args.tune_rounds, args.holdout_rounds)
        args.weights = sorted(set(args.weights))
        if not args.weights or 0. not in args.weights or any(not np.isfinite(w) or not 0 <= w <= 1 for w in args.weights):
            raise ValueError('Weights must include 0 and be finite numbers between 0 and 1.')
        config = HistoryConfig(years=args.years, decay=args.decay).validate()
        circuits = json.loads(args.circuit_config.read_text()) if args.circuit_config else {}
        if set(circuits) - {'aliases', 'layout_start_year'}:
            raise ValueError('Circuit JSON accepts only aliases and layout_start_year.')
        if not all(isinstance(v, dict) for v in circuits.values()):
            raise ValueError('Circuit configuration values must be maps.')
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if not all(hasattr(fs, name) for name in ['race_pace_from_laps', 'resolve_roster']) or not hasattr(bt, 'validate_splits'):
        raise SystemExit('This experiment requires the revised f1_scoring.py and tune/holdout backtest.py supplied earlier.')
    if fs.fastf1 is None:
        raise SystemExit('Activate your working project environment and install its requirements first.')
    args.cache.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Separate phase output directories avoid overwriting tune diagnostics when
    # holdout-only mode is run later. The frozen selection lives in their parent.
    output = args.output_dir / args.phase
    output.mkdir(exist_ok=True)
    fs.fastf1.Cache.enable_cache(str(args.cache.resolve()))
    fs.clear_session_caches()
    engine = CircuitHistory(config, **circuits)
    spec = experiment_spec(args, config, circuits)
    selection_file = args.output_dir / 'frozen_selection.json'
    metrics, features, details, predictions, failures = [], [], [], [], []
    selection = None
    (output / 'holdout_comparison.png').unlink(missing_ok=True)
    if args.phase in ['all', 'tune']:
        selection_file.unlink(missing_ok=True)  # Never reuse a stale choice after a failed retune.
    if args.phase == 'holdout':
        if not selection_file.is_file():
            raise SystemExit('Run --phase tune first to create frozen_selection.json.')
        saved = json.loads(selection_file.read_text())
        if saved.get('spec') != spec:
            raise SystemExit('Model/config changed since selection. Use a new experiment directory and retune.')
        selection = saved['selected_coefficients']
    print('Cache:', args.cache.resolve())
    print('Circuit matching uses Country|Location. Review aliases/layout boundaries in README before interpreting results.')
    print('First run may load laps for three complete historical seasons, separately for race and qualifying.')
    phases = ['tune', 'holdout'] if args.phase == 'all' else [args.phase]
    for split in phases:
        rounds = args.tune_rounds if split == 'tune' else args.holdout_rounds
        if split == 'holdout':
            print('FROZEN coefficients selected from tune only:', selection)
        for r in rounds:
            roster_error = None
            try:
                supplied = pd.read_csv(args.rosters / f'{args.year}_round{r}.csv') if args.rosters else None
                roster = fs.resolve_roster(args.year, r, supplied)
            except Exception as exc:
                roster_error = exc
            for kind in ['race', 'quali']:
                print(f'[{split}] {args.year} R{r} {kind}', flush=True)
                try:
                    if roster_error is not None:
                        raise ValueError(f'Roster unavailable: {roster_error}')
                    event, feature, detail, prediction = collect_event(engine, args.year, r, kind, split, args.weights, roster)
                    metrics.extend(event)
                    features.append(feature)
                    details.append(detail)
                    predictions.append(prediction)
                except Exception as exc:
                    failures.append(dict(year=args.year, round=r, kind=kind, split=split, error=str(exc)))
                    print('FAILED; no coefficients scored for this event:', exc, flush=True)
                save_outputs(output, metrics, features, details, predictions, failures, engine.audit)
        if any(f['split'] == split for f in failures):
            raise SystemExit(f'{split} incomplete; diagnostics saved under {output}. Resolve failures before drawing conclusions.')
        if split == 'tune':
            selection = select_on_tune(metrics, args.weights, args.tune_rounds)
            selection_file.write_text(json.dumps(dict(spec=spec, selected_coefficients=selection,
                selection_rule='Lowest mean tune MAE; smallest coefficient breaks ties.'), indent=2))
            print('Saved frozen selection before loading any holdout classifications:', selection)
    summary = comparison_summary(metrics)
    print('\nNegative delta_mae = improvement over coefficient 0; coefficients are not literal influence percentages.')
    print(summary.round(4).to_string(index=False))
    if args.phase in ['all', 'holdout']:
        for kind in ['race', 'quali']:
            validate_coverage([r for r in metrics if r['kind'] == kind and r['split'] == 'holdout'],
                              args.weights, args.holdout_rounds)
            primary = summary[(summary['kind'].eq(kind)) & summary['split'].eq('holdout')
                              & summary['coefficient'].eq(selection[kind])]
            print(f'\nPRIMARY {kind}: frozen coefficient {selection[kind]:.2f}\n{primary.to_string(index=False)}')
        plot_comparison(summary, selection, output / 'holdout_comparison.png', show=not args.no_show)
        if not args.no_show:
            plt.show()
            plt.close('all')
    print('\nResults:', output.resolve())
    print('Do not reselect the coefficient using holdout results. No production model weights were changed.')


if __name__ == '__main__':
    main()
