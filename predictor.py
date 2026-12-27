"""Run from the project folder: python predictor.py --year 2026 --round 15.
Use --roster entries.csv to supply the lineup known before the target weekend.
"""
import argparse
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import fastf1
from Predictions import f1_scoring as fs

YEAR = 2026
AUTO_DETECT_TARGET_ROUND = True
TARGET_ROUND_OVERRIDE = 15
ROSTER_CSV = None
SHOW_FIGURES = True
# Example only: {"year": 2026, "start_round": 15, "end_round": 15,
#                "remove": ["OUT"], "team_reassignments": {"NEW": "Team name"}}
# Do not apply the old TSU/LAW/HAD changes to every historical round.
MANUAL_ROSTER_OVERRIDES = {}


def detect_next_target_round(year):
    schedule = fastf1.get_event_schedule(year, include_testing=False)
    schedule = schedule[schedule['RoundNumber'].gt(0)].sort_values('RoundNumber')
    if schedule.empty:
        raise ValueError(f'No race schedule available for {year}.')
    now = pd.Timestamp.now(tz='UTC')
    for _, event in schedule.iterrows():
        round_num = int(event['RoundNumber'])
        race_dates = [event.get(f'Session{i}DateUtc') for i in range(1, 6)
                      if event.get(f'Session{i}') == 'Race']
        if not race_dates or pd.isna(race_dates[0]):
            raise ValueError(f'Round {round_num} has no scheduled UTC race time; select --round manually.')
        start = pd.to_datetime(race_dates[0], utc=True)
        if now < start:
            return round_num, event['EventName']
        try:
            # May be an entry list rather than published results during a race.
            session = fastf1.get_session(year, round_num, 'R')
            session.load(telemetry=False, weather=False, laps=False)
            fs._results(session, True)
        except Exception as exc:
            # A short publication window is not evidence of a failed old event.
            # Beyond it, fail visibly rather than silently choosing an old race.
            if now <= start + pd.Timedelta(hours=6):
                warnings.warn('Race may be underway or awaiting results. This is no longer a pre-weekend run.')
                return round_num, event['EventName']
            raise RuntimeError(f'Cannot verify historical R{round_num}: {exc}. Retry or select --round explicitly.') from exc
    return None, None


def check_results_completeness(year, round_num):
    if round_num < 1:
        return
    session = fastf1.get_session(year, round_num, 'R')
    session.load(telemetry=False, weather=False, laps=False)
    results = fs._results(session, True)
    numbers = {str(n) for n in session.drivers}
    listed = set(session.results['DriverNumber'].dropna().astype(str))
    missing = sorted(numbers - listed)
    if missing:
        raise ValueError(f'Round {round_num}: missing result rows for car numbers {missing}.')
    print(f'[CHECK] Round {round_num}: {len(results)} result rows. '
          'This compares two session sources; it cannot prove the official entry list is complete.')


def save_prediction_figure(prediction, title, filepath, color, show=False):
    scores = prediction['PredictionScore']
    low, high = min(0., scores.min()), max(0., scores.max())
    span = high - low or 1.
    positions = np.arange(len(prediction))
    fig, (ax, board) = plt.subplots(1, 2, figsize=(16, max(8, len(prediction) * .36)),
                                  gridspec_kw={'width_ratios': [3.2, 2.2]})
    ax.barh(positions, scores, color=color, height=.6)
    ax.axvline(0, color='gray', linewidth=.8)
    ax.set_yticks(positions, labels=prediction['Driver'])
    ax.invert_yaxis()
    ax.set_xlabel('Relative model score (higher = stronger prediction; not a probability)')
    ax.set_title(title)
    for i, row in enumerate(prediction.itertuples()):
        tied = prediction['PredictionScore'].eq(row.PredictionScore).sum() > 1
        label = f'P{row.PredictedPosition}' + (' (tied score)' if tied else '')
        ax.text(max(row.PredictionScore, 0) + .02 * span, i, label, va='center', fontsize=8)
    ax.set_xlim(low - .05 * span, high + .65 * span)
    board.axis('off')
    board.set_title('PREDICTED LEADERBOARD', fontweight='bold')
    for i, row in enumerate(prediction.itertuples()):
        board.text(.01, .96 - i * .9 / len(prediction),
                   f'{row.PredictedPosition:>2}. {row.Driver} ({row.Team})', va='top', fontsize=9)
    fig.tight_layout()
    fig.savefig(filepath, dpi=250, bbox_inches='tight')
    if not show:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--year', type=int, default=YEAR)
    parser.add_argument('--round', type=int, dest='target_round')
    parser.add_argument('--roster', default=ROSTER_CSV, help='CSV with Driver,Team columns')
    parser.add_argument('--no-show', action='store_true')
    args = parser.parse_args()
    Path('f1_cache').mkdir(exist_ok=True)
    Path('figures').mkdir(exist_ok=True)
    print("Cache folder:", Path("f1_cache").resolve())
    fastf1.Cache.enable_cache('f1_cache')
    fs.clear_session_caches()
    try:
        target = args.target_round
        if target is None:
            if AUTO_DETECT_TARGET_ROUND:
                target, _ = detect_next_target_round(args.year)
            else:
                target = TARGET_ROUND_OVERRIDE
        if target is None:
            raise ValueError(f'All scheduled rounds of {args.year} have results. Select --round to replay one.')
        if target < 1:
            raise ValueError('Target round must be at least 1.')
        check_results_completeness(args.year, target - 1)
        roster = pd.read_csv(args.roster) if args.roster else None
        def transform(frame):
            return fs.apply_roster_overrides(frame, MANUAL_ROSTER_OVERRIDES, target, year=args.year)
        # Resolve once so both programs use precisely the same field.
        roster = fs.resolve_roster(args.year, target, roster, transform)
        if target == 1:
            warnings.warn('No current-season history: all drivers receive neutral scores. '
                          'Alphabetical tie display is not an evidence-based ranking.')
        print(f'\n[ROSTER] {len(roster)} entrants:\n{roster.to_string(index=False)}')
        show = SHOW_FIGURES and not args.no_show
        for kind, builder, scorer, weights, color in [
            ('quali', fs.build_quali_components, fs.score_quali, fs.QUALI_WEIGHTS, 'cornflowerblue'),
            ('race', fs.build_race_components, fs.score_race, fs.RACE_WEIGHTS, 'mediumseagreen'),
        ]:
            components, diag = builder(args.year, target, target_roster=roster, verbose=True)
            if diag['category'] is None:
                warnings.warn(f"No category for {diag['event_name']}; track-fit contribution is zero.")
            prediction = scorer(components, weights)
            print(f"\n=== {kind.upper()} — {args.year} R{target} ({diag['event_name']}) ===")
            columns = ['PredictedPosition', 'PredictedRank', 'Driver', 'Team', 'PredictionScore']
            if kind == 'race':
                columns += ['DNFCount', 'RoundsStarted', 'RawDNFRate', 'DNFRate', 'ReliabilityPenalty']
            print(prediction[columns].to_string(index=False, float_format=lambda x: f'{x:.3f}'))
            print('\n[PACING DIAGNOSTICS] Missing cells mean unavailable comparable laps:')
            print(diag['pace_pivot'].round(3).to_string())
            prefix = Path('figures') / f'{args.year}_round{target}_{kind}_prediction'
            prediction.to_csv(prefix.with_suffix('.csv'), index=False)
            save_prediction_figure(prediction,
                f"{args.year} R{target}: {diag['event_name']}\nPre-weekend {kind} model",
                prefix.with_suffix('.png'), color, show)
            print(f'[SAVED] {prefix}.csv and .png')
        if show:
            plt.show()
            plt.close('all')
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        raise SystemExit(f'Prediction stopped: {exc}') from exc


if __name__ == '__main__':
    main()
