"""Optional historical driver circuit-fit feature for the revised F1 project.

No changes to Predictions/f1_scoring.py are required. Model assumptions are
explicit in HistoryConfig. A feature value is an experimental score, not a
calibrated probability or a claim of pure driver ability.
"""
from dataclasses import asdict, dataclass
from functools import lru_cache
import re
import unicodedata

import numpy as np
import pandas as pd
from Predictions import f1_scoring as fs


@dataclass(frozen=True)
class HistoryConfig:
    years: int = 3
    max_editions: int = 3
    decay: float = .7
    prior_editions: float = 3.
    min_reference_rounds: int = 3
    reference_prior_rounds: float = 5.
    scale_pct: float = .30
    max_abs_z: float = 3.

    def validate(self):
        if not 1 <= self.years <= 8 or not 1 <= self.max_editions <= 8:
            raise ValueError('History years/editions must be between 1 and 8.')
        values = [self.decay, self.prior_editions, self.reference_prior_rounds,
                  self.scale_pct, self.max_abs_z]
        if not all(np.isfinite(v) and v > 0 for v in values) or self.decay > 1:
            raise ValueError('History parameters must be positive and finite; decay <= 1.')
        if self.min_reference_rounds < 1:
            raise ValueError('Need at least one reference round.')
        return self

    def to_dict(self):
        return asdict(self)


def _normalise(value):
    text = unicodedata.normalize('NFKD', str(value)).encode('ascii', 'ignore').decode()
    return re.sub(r'[^a-z0-9]+', ' ', text.lower()).strip()


def circuit_key(event, aliases=None):
    """Country + location, not GP name: a renamed race can keep its circuit;
    a GP moved to another city must not inherit the old circuit's history.
    Location remains a proxy; explicit aliases/layout boundaries need review.
    """
    values = [event.get('Country'), event.get('Location')]
    if any(pd.isna(v) or not str(v).strip() for v in values):
        raise ValueError('Event lacks Country/Location; refuse a guessed circuit match.')
    key = '|'.join(_normalise(v) for v in values)
    return (aliases or {}).get(key, key)


def teammate_advantage(pace, kind):
    """Convert the existing module's paired pace index to log-percent advantage.

    Positive means faster than the paired teammate. For race, the existing
    index is 100*sqrt(teammate_time/driver_time). For qualifying it is
    100*(driver_time+teammate_time)/(2*driver_time).
    """
    column = 'SameCar_Race_Pct' if kind == 'race' else 'SameCar_Quali_Pct'
    if kind not in ['race', 'quali']:
        raise ValueError('kind must be race or quali.')
    out = pace[['Driver', 'Team', column]].copy()
    value = pd.to_numeric(out[column], errors='coerce') / 100.
    ratio = value ** 2 if kind == 'race' else 2 * value - 1
    out['AdvantagePct'] = 100 * np.log(ratio.where(ratio > 0))
    out = out.replace([np.inf, -np.inf], np.nan).dropna(subset=['AdvantagePct'])
    if out['Driver'].duplicated().any():
        raise ValueError('Duplicate driver pace rows in a historical event.')
    return out[['Driver', 'Team', 'AdvantagePct']]


class CircuitHistory:
    def __init__(self, config=None, aliases=None, layout_start_year=None):
        self.config = (config or HistoryConfig()).validate()
        self.aliases = dict(aliases or {})
        self.layout_start_year = dict(layout_start_year or {})
        self.audit = []

    @lru_cache(maxsize=32)
    def schedule(self, year):
        if fs.fastf1 is None:
            raise ImportError('FastF1 is required for historical session loading.')
        schedule = fs.fastf1.get_event_schedule(year, include_testing=False).copy()
        schedule = schedule[schedule['RoundNumber'].gt(0)].copy()
        if schedule.empty:
            raise ValueError(f'No event schedule for {year}.')
        schedule['CircuitKey'] = schedule.apply(lambda e: circuit_key(e, self.aliases), axis=1)
        return schedule

    @lru_cache(maxsize=256)
    def event_pace(self, year, round_num, kind):
        fn = fs.compute_round_race_pace if kind == 'race' else fs.compute_round_quali_pace
        # Failures are not silently converted into a neutral feature. An empty
        # result (e.g. no comparable dry laps) is a legitimate missing observation.
        pace = fn(year, round_num)[1]
        return teammate_advantage(pace, kind)

    @lru_cache(maxsize=24)
    def season_pace(self, year, kind):
        records = []
        for _, event in self.schedule(year).iterrows():
            r = int(event['RoundNumber'])
            try:
                data = self.event_pace(year, r, kind)
            except Exception as exc:
                self.audit.append(dict(HistoryYear=year, HistoryRound=r, Kind=kind,
                                       Status='failed', Detail=str(exc)))
                raise RuntimeError(f'Historical {year} R{r} {kind} failed: {exc}') from exc
            if data.empty:
                self.audit.append(dict(HistoryYear=year, HistoryRound=r, Kind=kind,
                                       Status='no_comparable_laps', Detail='No valid teammate comparisons'))
                continue
            records.append(data.assign(HistoryYear=year, HistoryRound=r,
                                       CircuitKey=event['CircuitKey']))
        columns = ['Driver', 'Team', 'AdvantagePct', 'HistoryYear', 'HistoryRound', 'CircuitKey']
        return pd.concat(records, ignore_index=True) if records else pd.DataFrame(columns=columns)

    def feature(self, year, target_round, roster, kind):
        roster = fs.validate_roster(roster)
        schedule = self.schedule(year)
        target = schedule[schedule['RoundNumber'].eq(target_round)]
        if len(target) != 1:
            raise ValueError(f'Target round {target_round} not uniquely found in {year}.')
        key = target.iloc[0]['CircuitKey']
        # Only earlier calendar years are used. A complete earlier season was
        # already known before ANY target weekend in year. No current-season
        # end-of-year statistics or target results can leak into this feature.
        earliest = max(year - self.config.years, int(self.layout_start_year.get(key, 0)))
        candidates = []
        for old_year in range(year - 1, earliest - 1, -1):
            old = self.schedule(old_year)
            for _, event in old[old['CircuitKey'].eq(key)].sort_values('RoundNumber', ascending=False).iterrows():
                candidates.append((old_year, int(event['RoundNumber'])))
        candidates = candidates[:self.config.max_editions]
        details = []
        wanted = set(roster['Driver'])
        for old_year, old_round in candidates:
            season = self.season_pace(old_year, kind)
            event = season[season['HistoryRound'].eq(old_round)]
            for row in event.itertuples(index=False):
                if row.Driver not in wanted:
                    continue
                # Exclude ALL editions at this circuit from that driver's
                # seasonal reference; use the same team stint to reduce
                # midseason transfer/teammate-context effects.
                reference = season[(season['Driver'].eq(row.Driver)) & (season['Team'].eq(row.Team))
                                   & ~season['CircuitKey'].eq(key)]
                count = reference['HistoryRound'].nunique()
                if count < self.config.min_reference_rounds:
                    self.audit.append(dict(HistoryYear=old_year, HistoryRound=old_round,
                                           Kind=kind, Status='insufficient_reference',
                                           Detail=f'{row.Driver}: {count} other same-team rounds'))
                    continue
                baseline = float(reference['AdvantagePct'].median())
                raw = float(row.AdvantagePct - baseline)
                reference_confidence = count / (count + self.config.reference_prior_rounds)
                details.append(dict(Driver=row.Driver, HistoricalTeam=row.Team, CircuitKey=key,
                                    HistoryYear=old_year, HistoryRound=old_round,
                                    AdvantagePct=float(row.AdvantagePct), ReferencePct=baseline,
                                    ReferenceRounds=count, UpliftPct=raw,
                                    AdjustedUpliftPct=raw * reference_confidence,
                                    RecencyWeight=self.config.decay ** (year - old_year - 1)))
        detail_columns = ['Driver', 'HistoricalTeam', 'CircuitKey', 'HistoryYear', 'HistoryRound',
                          'AdvantagePct', 'ReferencePct', 'ReferenceRounds', 'UpliftPct',
                          'AdjustedUpliftPct', 'RecencyWeight']
        details = pd.DataFrame(details, columns=detail_columns)
        return aggregate_feature(roster, details, key, self.config), details


def aggregate_feature(roster, details, key, config):
    """Fixed scale avoids amplifying tiny field differences into a full z-score.
    Confidence is applied AFTER scaling/clipping and is based on editions, not laps.
    """
    rows = []
    for driver in roster['Driver']:
        data = details[details['Driver'].eq(driver)]
        if data.empty:
            rows.append(dict(Driver=driver, CircuitKey=key, HistoryEditions=0,
                             WeightedEditions=0., HistoricalUpliftPct=0., Evidence=0., CircuitFitZ=0.))
            continue
        w = data['RecencyWeight'].to_numpy(float)
        uplift = float(np.average(data['AdjustedUpliftPct'], weights=w))
        evidence = float(w.sum() / (w.sum() + config.prior_editions))
        score = np.clip(uplift / config.scale_pct, -config.max_abs_z, config.max_abs_z) * evidence
        rows.append(dict(Driver=driver, CircuitKey=key, HistoryEditions=len(data),
                         WeightedEditions=float(w.sum()), HistoricalUpliftPct=uplift,
                         Evidence=evidence, CircuitFitZ=float(score)))
    return pd.DataFrame(rows)


def add_circuit_score(base_prediction, feature, weight):
    """weight is an additive z-score coefficient, not a literal share of influence.

    Base terms and DNF penalty stay fixed. At weight 0 the baseline scores are
    exactly unchanged. The '2%'/'5%' labels mean coefficients .02/.05 only.
    """
    if not np.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError('Circuit weight must be between 0 and 1.')
    if set(base_prediction['Driver']) != set(feature['Driver']):
        raise ValueError('Circuit feature and prediction roster differ.')
    out = base_prediction.drop(columns=['PredictedRank', 'PredictedPosition'], errors='ignore').copy()
    out = out.rename(columns={'PredictionScore': 'BasePredictionScore'})
    out = out.merge(feature, on='Driver', how='left', validate='one_to_one')
    if not np.isfinite(out['CircuitFitZ']).all():
        raise ValueError('Non-finite circuit feature.')
    out['CircuitContribution'] = float(weight) * out['CircuitFitZ']
    out['PredictionScore'] = out['BasePredictionScore'] + out['CircuitContribution']
    return fs._finish(out)
