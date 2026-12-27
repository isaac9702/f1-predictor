"""Pre-weekend F1 features and scoring, shared by predictor and backtest.

Only rounds strictly before target_round are read. Cached frames are read-only
by convention; loaders and callers take copies before modifying them.
"""
from functools import lru_cache
import warnings

import numpy as np
import pandas as pd

# Lazy optional import allows offline scoring/tests without FastF1 installed.
try:
    import fastf1
except ImportError:
    fastf1 = None

LOOKBACK_ROUNDS = 5
DNF_LOOKBACK_ROUNDS = 10
SHRINKAGE_K = 5
MIN_LAPS_FOR_VALID_PACE_ROUND = 15
MIN_MATCHED_TEAMMATE_LAPS = 5
MAX_TEAMMATE_TYRE_AGE_DIFFERENCE = 3
DNF_GRACE_RATE = 0.2
DNF_PENALTY_MAX_Z = 1.5
DNF_PRIOR_RATE = 0.15  # Explicit configurable prior when no earlier starts exist.
DNF_PRIOR_STRENGTH = 5
TRACK_FIT_PRIOR_STRENGTH = 5

# Starting values, not fitted coefficients or literal shares of influence.
# Position change is disabled until it demonstrates out-of-sample benefit.
RACE_WEIGHTS = dict(recent_finish=.45, team_race_pace=.35,
                    driver_race_skill=.05, driver_race_pace=.05,
                    position_change=0., track_fit=.06)
QUALI_WEIGHTS = dict(recent_quali_position=.40, team_quali_pace=.40,
                     driver_quali_skill=.10, driver_quali_pace=.05,
                     track_fit=.05)
TEAM_NAME_ALIASES = {
    'AlphaTauri': 'AlphaTauri/RB/Racing Bulls',
    'RB': 'AlphaTauri/RB/Racing Bulls',
    'Racing Bulls': 'AlphaTauri/RB/Racing Bulls',
    'Alfa Romeo': 'Alfa Romeo/Kick Sauber',
    'Kick Sauber': 'Alfa Romeo/Kick Sauber',
}
# Review these subjective groupings when calendars/circuits change.
TRACK_CATEGORIES = {
    'Monaco Grand Prix': 'Street', 'Singapore Grand Prix': 'Street',
    'Azerbaijan Grand Prix': 'Street/Power', 'Las Vegas Grand Prix': 'Street/Power',
    'Saudi Arabian Grand Prix': 'Street/Power',
    'Hungarian Grand Prix': 'High-Downforce', 'Dutch Grand Prix': 'High-Downforce',
    'Japanese Grand Prix': 'High-Downforce', 'Qatar Grand Prix': 'High-Downforce',
    'Spanish Grand Prix': 'Hybrid', 'Italian Grand Prix': 'Power',
    'Belgian Grand Prix': 'Power',
    **dict.fromkeys(['Miami Grand Prix', 'Canadian Grand Prix', 'British Grand Prix',
                    'Austrian Grand Prix', 'United States Grand Prix',
                    'Mexico City Grand Prix', 'São Paulo Grand Prix',
                    'Abu Dhabi Grand Prix', 'Bahrain Grand Prix',
                    'Chinese Grand Prix', 'Australian Grand Prix',
                    'Emilia Romagna Grand Prix'], 'Balanced'),
}


def normalize_team_name(name):
    return TEAM_NAME_ALIASES.get(name, name)


def zscore(series):
    """Missing values contribute zero; all-missing/constant columns stay finite."""
    s = pd.to_numeric(series, errors='coerce').replace([np.inf, -np.inf], np.nan)
    sd = s.std(ddof=0)
    if pd.isna(sd) or sd < 1e-12:
        return pd.Series(0., index=s.index)
    return ((s - s.mean()) / sd).fillna(0.)


def finished_mask(results):
    s = results['Status'].fillna('').astype(str).str.strip().str.lower()
    return s.eq('finished') | s.str.match(r'^\+\d+\s+laps?$') | s.str.startswith('lapped')


def classify_results(results):
    """DNS/withdrawal/unknown/DSQ are not mechanical or driving retirements.

    Classified cars which retired late still count as retirements. This targets
    'running at the finish', not the separate official classified/not-classified rule.
    """
    out = results.copy()
    s = out['Status'].fillna('').astype(str).str.strip().str.lower()
    laps = pd.to_numeric(out.get('Laps', pd.Series(np.nan, index=out.index)), errors='coerce')
    nonstart = s.isin(['did not start', 'did not qualify', 'did not prequalify',
                       'withdrawn', 'withdrew', 'not started'])
    unknown = s.isin(['', 'nan', 'none', 'unknown'])
    dsq = s.str.contains('disqual|excluded', regex=True)
    out['Finished'] = finished_mask(out)
    # Zero laps can still mean a genuine first-lap retirement. Explicit DNS wins.
    out['Started'] = ~nonstart & (out['Finished'] | laps.gt(0) | (~unknown & ~dsq))
    out['ReliabilityObserved'] = out['Started'] & ~unknown & ~dsq
    out['Retired'] = out['ReliabilityObserved'] & ~out['Finished']
    return out


def shrink_to_field_mean(frame, group_col, value_col, k):
    agg = frame.groupby(group_col)[value_col].agg(RawMean='mean', n='count').reset_index()
    mean = agg['RawMean'].mean()
    w = agg['n'] / (agg['n'] + k)
    agg['Shrunk'] = w * agg['RawMean'] + (1 - w) * mean
    return agg


def validate_roster(roster):
    if not {'Driver', 'Team'}.issubset(roster.columns):
        raise ValueError('Roster needs Driver and Team columns.')
    roster = roster[['Driver', 'Team']].copy()
    if roster.isna().any().any():
        raise ValueError('Roster contains a missing Driver or Team.')
    roster['Driver'] = roster['Driver'].astype(str).str.strip().str.upper()
    roster['Team'] = roster['Team'].astype(str).str.strip().map(normalize_team_name)
    if roster.empty or roster.eq('').any().any() or roster['Driver'].duplicated().any():
        raise ValueError('Roster must be nonempty, with unique drivers and nonempty teams.')
    if roster.groupby('Team').size().gt(2).any():
        raise ValueError('Roster has more than two drivers in a team; check replacements.')
    return roster.reset_index(drop=True)


def apply_roster_overrides(roster_df, overrides, target_round, verbose=True, year=None):
    """Dated changes; remove outgoing drivers explicitly when adding a replacement.

    Legacy valid_for_round remains supported. Set year/start_round/end_round for
    historical use. A timeless override must never be reused blindly in backtests.
    """
    overrides = overrides or {}
    valid = overrides.get('valid_for_round')
    active = ((valid is None or valid == target_round)
              and overrides.get('start_round', 1) <= target_round
              and target_round <= overrides.get('end_round', float('inf'))
              and (overrides.get('year') is None or overrides['year'] == year))
    roster = validate_roster(roster_df)
    if not active:
        return roster
    roster = roster[~roster['Driver'].isin(overrides.get('remove', []))].copy()
    for driver, team in overrides.get('team_reassignments', {}).items():
        driver = driver.upper()
        roster = roster[roster['Driver'] != driver]
        roster = pd.concat([roster, pd.DataFrame([{'Driver': driver, 'Team': team}])], ignore_index=True)
    if verbose and overrides:
        print('[ROSTER] Applied configured changes; verify outgoing drivers were removed.')
    return validate_roster(roster)


def _session(year, round_num, kind, laps=False):
    if fastf1 is None:
        raise ImportError('Install dependencies: python -m pip install -r requirements.txt')
    if round_num < 1:
        raise ValueError('Round numbers start at 1.')
    session = fastf1.get_session(year, round_num, kind)
    session.load(telemetry=False, weather=False, laps=laps)
    return session


@lru_cache(maxsize=256)
def get_event_name(year, round_num):
    if fastf1 is None:
        raise ImportError('FastF1 is required to load events.')
    return fastf1.get_event(year, round_num)['EventName']


def get_target_category(year, target_round):
    name = get_event_name(year, target_round)
    return name, TRACK_CATEGORIES.get(name)


def _results(session, race):
    raw = session.results.copy()
    needed = ['Abbreviation', 'TeamName', 'Position'] + (['Status'] if race else [])
    if raw.empty or not set(needed).issubset(raw):
        raise ValueError('Missing session results or required result columns.')
    # A table of entrants alone is not completed-session result data.
    if not pd.to_numeric(raw['Position'], errors='coerce').gt(0).any():
        raise ValueError('Session has no published classification positions.')
    out = raw.rename(columns={'Abbreviation': 'Driver', 'TeamName': 'Team'})
    if out[['Driver', 'Team']].isna().any().any():
        raise ValueError('Results contain unidentified drivers/teams; refusing to omit result rows silently.')
    out = out.copy()
    out['Team'] = out['Team'].map(normalize_team_name)
    for col in ['Position', 'GridPosition', 'Laps']:
        if col not in out:
            out[col] = np.nan
        out[col] = pd.to_numeric(out[col], errors='coerce')
    if out['Driver'].duplicated().any():
        raise ValueError('Duplicate driver rows in session results.')
    return classify_results(out) if race else out


@lru_cache(maxsize=256)
def get_race_results(year, round_num):
    return _results(_session(year, round_num, 'R'), True)


@lru_cache(maxsize=256)
def get_quali_results(year, round_num):
    return _results(_session(year, round_num, 'Q'), False)


def resolve_roster(year, target_round, target_roster=None, roster_transform=None):
    if target_roster is not None:
        roster = validate_roster(target_roster)
    elif target_round == 1:
        raise ValueError('Round 1 requires an explicit current-season roster CSV (Driver,Team).')
    else:
        # Full latest results, never the union of drivers with usable pace laps.
        roster = validate_roster(get_race_results(year, target_round - 1)[['Driver', 'Team']])
        warnings.warn('Using previous-race entrants. Supply the target roster for lineup changes.', stacklevel=2)
    if roster_transform is not None:
        roster = validate_roster(roster_transform(roster.copy()))
    return roster


def _clean_laps(laps, dry_only=True):
    laps = laps.copy()
    required = ['Driver', 'Team', 'LapTime', 'IsAccurate', 'TrackStatus',
                'PitInTime', 'PitOutTime', 'Deleted']
    missing = set(required) - set(laps.columns)
    if missing:
        raise ValueError(f'Cannot safely select laps; missing {sorted(missing)}')
    mask = (laps['IsAccurate'].fillna(False).astype(bool)
            & laps['TrackStatus'].astype(str).eq('1')
            & laps['PitInTime'].isna() & laps['PitOutTime'].isna()
            & laps['Deleted'].eq(False))
    if dry_only:
        mask &= laps['Compound'].isin(['SOFT', 'MEDIUM', 'HARD'])
    laps = laps.loc[mask].copy()
    laps['Team'] = laps['Team'].map(normalize_team_name)
    laps['LapTimeSec'] = laps['LapTime'].dt.total_seconds()
    return laps[laps['LapTimeSec'].gt(0)].copy()


def _empty_pace(kind):
    return (pd.DataFrame(columns=['Team', f'{kind}_Pace_Pct']),
            pd.DataFrame(columns=['Driver', 'Team', f'SameCar_{kind}_Pct']))


def race_pace_from_laps(raw_laps):
    """Dry green-flag pace. Field comparisons match lap number and compound;
    teammate comparisons additionally match tyre age. Traffic/strategy remain.
    """
    laps = _clean_laps(raw_laps)
    if laps.empty:
        return _empty_pace('Race')
    # Adapt for short races while retaining a minimum evidence floor.
    race_length = pd.to_numeric(raw_laps['LapNumber'], errors='coerce').max()
    threshold = min(MIN_LAPS_FOR_VALID_PACE_ROUND, max(5, int(np.ceil(.25 * race_length))))
    keys = ['LapNumber', 'Compound']
    groups = laps.groupby(keys)['LapTimeSec']
    laps['Reference'] = groups.transform('median')
    laps['ComparisonCount'] = groups.transform('count')
    usable = laps[laps['ComparisonCount'].ge(3)].copy()
    usable['LogGap'] = np.log(usable['LapTimeSec'] / usable['Reference'])
    # Remove extreme slow/fast residuals without a field-fastest-lap cutoff.
    usable = usable[usable['LogGap'].abs().le(np.log(1.10))]
    per_driver = usable.groupby(['Team', 'Driver'])['LogGap'].agg(['median', 'count']).reset_index()
    per_driver = per_driver[per_driver['count'].ge(threshold)]
    teams = per_driver.groupby('Team')['median'].mean().reset_index()
    teams['Race_Pace_Pct'] = 100 * np.exp(-teams['median'])
    driver_rows = []
    for team, group in laps.groupby('Team'):
        drivers = sorted(group['Driver'].unique())
        if len(drivers) != 2:
            continue
        a, b = drivers
        pair = group[group['Driver'].eq(a)].merge(
            group[group['Driver'].eq(b)], on=keys, suffixes=('_a', '_b'))
        pair = pair[(pair['TyreLife_a'] - pair['TyreLife_b']).abs().le(MAX_TEAMMATE_TYRE_AGE_DIFFERENCE)]
        gap = np.log(pair['LapTimeSec_a'] / pair['LapTimeSec_b'])
        gap = gap[gap.abs().le(np.log(1.10))]
        if len(gap) < MIN_MATCHED_TEAMMATE_LAPS:
            continue
        half_gap = gap.median() / 2
        driver_rows.extend([{'Driver': a, 'Team': team, 'SameCar_Race_Pct': 100 * np.exp(-half_gap)},
                            {'Driver': b, 'Team': team, 'SameCar_Race_Pct': 100 * np.exp(half_gap)}])
    drivers = pd.DataFrame(driver_rows, columns=['Driver', 'Team', 'SameCar_Race_Pct'])
    return teams[['Team', 'Race_Pace_Pct']], drivers


@lru_cache(maxsize=256)
def compute_round_race_pace(year, round_num):
    return race_pace_from_laps(_session(year, round_num, 'R', laps=True).laps)


@lru_cache(maxsize=256)
def compute_round_quali_pace(year, round_num):
    session = _session(year, round_num, 'Q', laps=True)
    segments = session.laps.split_qualifying_sessions()
    if not segments or segments[0] is None:
        return _empty_pace('Quali')
    # Q1 gives every entrant the same segment opportunity. Still imperfect
    # when track conditions change within Q1; qualifying order adds Q2/Q3 info.
    laps = _clean_laps(segments[0])
    if laps.empty:
        return _empty_pace('Quali')
    best = laps.groupby(['Team', 'Driver'])['LapTimeSec'].min().reset_index()
    reference = best['LapTimeSec'].median()
    team = best.groupby('Team')['LapTimeSec'].mean().reset_index()
    team['Quali_Pace_Pct'] = 100 * reference / team['LapTimeSec']
    size = best.groupby('Team')['Driver'].transform('count')
    paired = best[size.eq(2)].copy()
    paired['SameCar_Quali_Pct'] = 100 * paired.groupby('Team')['LapTimeSec'].transform('mean') / paired['LapTimeSec']
    return team[['Team', 'Quali_Pace_Pct']], paired[['Driver', 'Team', 'SameCar_Quali_Pct']]


def get_round_grid_and_finish(year, round_num):
    race = get_race_results(year, round_num).copy()
    # 0/NaN denotes a pit-lane/unknown start: omit, never silently invent P20.
    valid = race['Finished'] & race['GridPosition'].gt(0) & race['Position'].notna()
    out = race.loc[valid, ['Driver', 'GridPosition', 'Position']].copy()
    out['PositionChange'] = out['GridPosition'] - out['Position']
    return out[['Driver', 'PositionChange']]


def _rounds(target_round, lookback=None):
    return range(max(1, target_round - lookback) if lookback else 1, target_round)


def load_recent_form(year, target_round, lookback_rounds, compute_fn,
                     team_col, driver_col, label, verbose=False):
    teams, drivers, loaded = [], [], []
    for r in _rounds(target_round, lookback_rounds):
        try:
            t, d = compute_fn(year, r)
        except Exception as exc:
            warnings.warn(f'{label}, round {r}: excluded pace data: {exc}', stacklevel=2)
            continue
        if not t.empty:
            teams.append(t.assign(Round=r))
        if not d.empty:
            drivers.append(d.assign(Round=r))
        if not t.empty or not d.empty:
            loaded.append(r)
    if verbose:
        print(f'[{label}] Usable pace rounds: {loaded}; requested {list(_rounds(target_round, lookback_rounds))}')
    all_team = pd.concat(teams, ignore_index=True) if teams else pd.DataFrame(columns=['Team', team_col, 'Round'])
    all_driver = pd.concat(drivers, ignore_index=True) if drivers else pd.DataFrame(columns=['Driver', 'Team', driver_col, 'Round'])
    team_med = all_team.groupby('Team')[team_col].median().reset_index().rename(columns={team_col: f'Recent{team_col}'})
    driver_med = all_driver.groupby('Driver')[driver_col].median().reset_index().rename(columns={driver_col: f'Recent{driver_col}'})
    pivot = all_driver.pivot(index='Driver', columns='Round', values=driver_col)
    # Kept for compatibility; component builders deliberately do NOT use this roster.
    roster = all_driver[['Driver', 'Team']].drop_duplicates('Driver', keep='last')
    return team_med, driver_med, pivot, roster


def _recent_positions(year, target_round, lookback, quali):
    records = []
    for r in _rounds(target_round, lookback):
        # Failed result loads abort: absence of pace is different from missing results.
        data = (get_quali_results if quali else get_race_results)(year, r).copy()
        if not quali:
            data = data[data['Finished']]
        records.append(data[['Driver', 'Position']].assign(Round=r).dropna())
    name = 'RecentQualiPosition' if quali else 'RecentFinishPosition'
    all_data = pd.concat(records, ignore_index=True) if records else pd.DataFrame(columns=['Driver', 'Position', 'Round'])
    means = all_data.groupby('Driver')['Position'].median().reset_index().rename(columns={'Position': name})
    return means, all_data.pivot(index='Driver', columns='Round', values='Position')


def load_recent_finish_positions(year, target_round, lookback_rounds, verbose=False):
    return _recent_positions(year, target_round, lookback_rounds, False)


def load_recent_quali_positions(year, target_round, lookback_rounds, verbose=False):
    return _recent_positions(year, target_round, lookback_rounds, True)[0]


def load_dnf_history(year, target_round, lookback_rounds, verbose=False):
    cols = ['Driver', 'RoundsStarted', 'ReliabilityStarts', 'DNFCount', 'DNFRate', 'RawDNFRate']
    records = [get_race_results(year, r).copy() for r in _rounds(target_round, lookback_rounds)]
    if not records:
        out = pd.DataFrame(columns=cols)
        out.attrs['field_dnf_rate'] = DNF_PRIOR_RATE
        return out
    all_data = pd.concat(records, ignore_index=True)
    out = all_data.groupby('Driver').agg(RoundsStarted=('Started', 'sum'),
            ReliabilityStarts=('ReliabilityObserved', 'sum'), DNFCount=('Retired', 'sum')).reset_index()
    observed = out['ReliabilityStarts'].sum()
    # Also smooth the field prior so an unusually clean first race isn't certainty.
    prior = (out['DNFCount'].sum() + DNF_PRIOR_STRENGTH * DNF_PRIOR_RATE) / (observed + DNF_PRIOR_STRENGTH)
    out['RawDNFRate'] = out['DNFCount'] / out['ReliabilityStarts'].replace(0, np.nan)
    out['DNFRate'] = (out['DNFCount'] + DNF_PRIOR_STRENGTH * prior) / (out['ReliabilityStarts'] + DNF_PRIOR_STRENGTH)
    out.attrs['field_dnf_rate'] = float(prior)
    out = out[cols].copy()
    out.attrs['field_dnf_rate'] = float(prior)
    return out


def load_season_track_fit(year, target_round, target_category, team_pace_fn,
                          pace_col, label, verbose=False):
    columns = ['Team', 'RelativeFit', 'TrackFitRounds']
    if target_category is None:
        return pd.DataFrame(columns=columns)
    records = []
    for r in _rounds(target_round):
        category = TRACK_CATEGORIES.get(get_event_name(year, r))
        if category is None:
            continue
        try:
            team = team_pace_fn(year, r)[0].copy()
        except Exception as exc:
            if verbose:
                print(f'[{label} track fit] Skipping R{r}: {exc}')
            continue
        if not team.empty:
            records.append(team.assign(Category=category))
    if not records:
        return pd.DataFrame(columns=columns)
    season = pd.concat(records, ignore_index=True)
    overall = season.groupby('Team')[pace_col].mean()
    cat = season[season['Category'].eq(target_category)].groupby('Team')[pace_col].agg(['mean', 'count']).reset_index()
    cat['RelativeFit'] = cat['mean'] - cat['Team'].map(overall)
    cat['TrackFitRounds'] = cat['count']
    return cat[columns]


def _season_driver_skill(year, target_round, pace_fn, value_col, out_col, label, verbose):
    records = []
    for r in _rounds(target_round):
        try:
            data = pace_fn(year, r)[1]
        except Exception as exc:
            if verbose:
                print(f'[{label} skill] Skipping R{r}: {exc}')
            continue
        if not data.empty:
            records.append(data)
    if not records:
        return pd.DataFrame(columns=['Driver', out_col, out_col + 'Rounds'])
    agg = pd.concat(records, ignore_index=True).groupby('Driver')[value_col].agg(['mean', 'count']).reset_index()
    # Evidence attenuation is applied AFTER z-scoring; otherwise equal-n
    # shrinkage is undone by standardisation.
    return agg.rename(columns={'mean': out_col, 'count': out_col + 'Rounds'})


def load_season_race_skill(year, target_round, verbose=False):
    return _season_driver_skill(year, target_round, compute_round_race_pace, 'SameCar_Race_Pct', 'RaceSkill', 'race', verbose)


def load_season_quali_skill(year, target_round, verbose=False):
    return _season_driver_skill(year, target_round, compute_round_quali_pace, 'SameCar_Quali_Pct', 'QualiSkill', 'quali', verbose)


def load_season_position_change_skill(year, target_round, verbose=False):
    frames = [get_round_grid_and_finish(year, r) for r in _rounds(target_round)]
    if not frames or all(f.empty for f in frames):
        return pd.DataFrame(columns=['Driver', 'PositionChangeSkill', 'PositionChangeRounds'])
    agg = pd.concat(frames, ignore_index=True).groupby('Driver')['PositionChange'].agg(['mean', 'count']).reset_index()
    return agg.rename(columns={'mean': 'PositionChangeSkill', 'count': 'PositionChangeRounds'})


def _numeric_features(df, names):
    for col in names:
        df[col] = pd.to_numeric(df[col], errors='coerce').replace([np.inf, -np.inf], np.nan)
    return df


def build_race_components(year, target_round, roster_transform=None, verbose=False, target_roster=None):
    name, category = get_target_category(year, target_round)
    roster = resolve_roster(year, target_round, target_roster, roster_transform)
    t, d, pivot, _ = load_recent_form(year, target_round, LOOKBACK_ROUNDS, compute_round_race_pace,
                                     'Race_Pace_Pct', 'SameCar_Race_Pct', 'RACE', verbose)
    finish, finish_pivot = load_recent_finish_positions(year, target_round, LOOKBACK_ROUNDS)
    dnf = load_dnf_history(year, target_round, DNF_LOOKBACK_ROUNDS)
    fit = load_season_track_fit(year, target_round, category, compute_round_race_pace, 'Race_Pace_Pct', 'RACE', verbose)
    df = roster.merge(t, on='Team', how='left').merge(d, on='Driver', how='left').merge(finish, on='Driver', how='left')
    df = df.merge(dnf, on='Driver', how='left').merge(fit, on='Team', how='left')
    df = df.merge(load_season_race_skill(year, target_round, verbose), on='Driver', how='left')
    df = df.merge(load_season_position_change_skill(year, target_round), on='Driver', how='left')
    numeric = list(df.columns.difference(['Driver', 'Team']))
    _numeric_features(df, numeric)
    # Keep missing performance values as NaN: zscore supplies a neutral zero
    # without changing the observed field's distribution.
    for col in ['DNFCount', 'RoundsStarted', 'ReliabilityStarts', 'TrackFitRounds', 'RaceSkillRounds', 'PositionChangeRounds']:
        df[col] = df[col].fillna(0.)
    df['DNFRate'] = df['DNFRate'].fillna(dnf.attrs.get('field_dnf_rate', DNF_PRIOR_RATE))
    diag = dict(event_name=name, category=category, pace_pivot=pivot, finish_pivot=finish_pivot, dnf=dnf, track_fit=fit)
    return df, diag


def build_quali_components(year, target_round, roster_transform=None, verbose=False, target_roster=None):
    name, category = get_target_category(year, target_round)
    roster = resolve_roster(year, target_round, target_roster, roster_transform)
    t, d, pivot, _ = load_recent_form(year, target_round, LOOKBACK_ROUNDS, compute_round_quali_pace,
                                     'Quali_Pace_Pct', 'SameCar_Quali_Pct', 'QUALI', verbose)
    fit = load_season_track_fit(year, target_round, category, compute_round_quali_pace, 'Quali_Pace_Pct', 'QUALI', verbose)
    fit = fit.rename(columns={'RelativeFit': 'QualiRelativeFit'})
    df = roster.merge(t, on='Team', how='left').merge(d, on='Driver', how='left')
    df = df.merge(load_recent_quali_positions(year, target_round, LOOKBACK_ROUNDS), on='Driver', how='left')
    df = df.merge(fit, on='Team', how='left').merge(load_season_quali_skill(year, target_round, verbose), on='Driver', how='left')
    _numeric_features(df, list(df.columns.difference(['Driver', 'Team'])))
    for col in ['TrackFitRounds', 'QualiSkillRounds']:
        df[col] = df[col].fillna(0.)
    return df, dict(event_name=name, category=category, pace_pivot=pivot, track_fit=fit)


def _evidence(df, col, k):
    # Old callers without evidence counts get conservative zero contribution.
    n = pd.to_numeric(df.get(col, pd.Series(0., index=df.index)), errors='coerce').fillna(0.).clip(lower=0.)
    return n / (n + k)


def _weighted_score(terms, weights):
    unknown = set(weights) - set(terms)
    if unknown or not weights:
        raise ValueError(f'Empty weights or unknown weight names: {sorted(unknown)}')
    if any(not np.isfinite(v) or v < 0 for v in weights.values()) or sum(weights.values()) <= 0:
        raise ValueError('Weights must be finite, nonnegative and have a positive total.')
    # Deliberately do not renormalise: ablations remove a term without making
    # the unchanged reliability penalty weaker relative to every other term.
    return sum(float(w) * terms[key] for key, w in weights.items())


def _finish(df):
    if df.empty or not np.isfinite(df['PredictionScore']).all():
        raise ValueError('Prediction is empty or contains a non-finite score.')
    # Average rank explicitly records ties; alphabetical ordering is display only.
    df['PredictedRank'] = df['PredictionScore'].rank(ascending=False, method='average')
    df = df.sort_values(['PredictionScore', 'Driver'], ascending=[False, True]).reset_index(drop=True)
    df['PredictedPosition'] = df.index + 1
    return df


def score_race(components, weights, dnf_penalty_max_z=DNF_PENALTY_MAX_Z):
    if not np.isfinite(dnf_penalty_max_z) or dnf_penalty_max_z < 0:
        raise ValueError('Reliability penalty must be finite and nonnegative.')
    df = components.copy()
    terms = dict(recent_finish=zscore(-df['RecentFinishPosition']),
                 team_race_pace=zscore(df['RecentRace_Pace_Pct']),
                 driver_race_pace=zscore(df['RecentSameCar_Race_Pct']),
                 driver_race_skill=zscore(df['RaceSkill']) * _evidence(df, 'RaceSkillRounds', SHRINKAGE_K),
                 position_change=zscore(df['PositionChangeSkill']) * _evidence(df, 'PositionChangeRounds', SHRINKAGE_K),
                 track_fit=zscore(df['RelativeFit']) * _evidence(df, 'TrackFitRounds', TRACK_FIT_PRIOR_STRENGTH))
    for key, value in terms.items():
        df['Z_' + key] = value
    rate = pd.to_numeric(df['DNFRate'], errors='coerce').fillna(DNF_PRIOR_RATE)
    if not rate.between(0, 1).all():
        raise ValueError('DNFRate must be between 0 and 1.')
    df['ReliabilityPenalty'] = (rate - DNF_GRACE_RATE).clip(lower=0) / (1 - DNF_GRACE_RATE) * dnf_penalty_max_z
    df['PredictionScore'] = _weighted_score(terms, weights) - df['ReliabilityPenalty']
    return _finish(df)


def score_quali(components, weights):
    df = components.copy()
    terms = dict(recent_quali_position=zscore(-df['RecentQualiPosition']),
                 team_quali_pace=zscore(df['RecentQuali_Pace_Pct']),
                 driver_quali_pace=zscore(df['RecentSameCar_Quali_Pct']),
                 driver_quali_skill=zscore(df['QualiSkill']) * _evidence(df, 'QualiSkillRounds', SHRINKAGE_K),
                 track_fit=zscore(df['QualiRelativeFit']) * _evidence(df, 'TrackFitRounds', TRACK_FIT_PRIOR_STRENGTH))
    for key, value in terms.items():
        df['Z_' + key] = value
    df['PredictionScore'] = _weighted_score(terms, weights)
    return _finish(df)


def clear_session_caches():
    """Call before refreshing results in a long-running process."""
    for fn in [get_event_name, get_race_results, get_quali_results,
               compute_round_race_pace, compute_round_quali_pace]:
        fn.cache_clear()
