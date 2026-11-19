"""Retrospective analysis of saved forecasts; no training or model selection.

Settings are constants here. Outputs are separate from the original experiment.
"""
from pathlib import Path
import json
import math
import os
import tempfile

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'river_stage_matplotlib'))
import numpy as np
import pandas as pd

import experiment_config as cfg
from experiment_common import digest, load_inputs, write_csv, write_json
from compare_forecasts import validate_predictions

MODELS = ('persistence', 'sarima', 'lstm', 'timesfm')
COMPARATORS = ('lstm', 'sarima', 'seasonal_naive')
DESTINATION = cfg.RESULTS_DIR / 'robustness'
BLOCK_LENGTHS = (7, 13, 26)
PRIMARY_BLOCK = 13
BOOTSTRAP_REPLICATES = 20000
BOOTSTRAP_SEED = 2026
ALPHA = 0.05
# Family is all 3 stations x 5 horizons x 3 TimesFM comparator contrasts.
FAMILY_SIZE = len(cfg.STATIONS) * len(cfg.HORIZONS) * len(COMPARATORS)


def seasonal_source_dates(target_dates):
    """Same calendar day one year earlier; Feb 29 maps to Feb 28."""
    return pd.DatetimeIndex(target_dates) - pd.DateOffset(years=1)


def seasonal_forecasts(frame, series_by_station):
    base = frame[(frame.model == 'timesfm') & (frame.seed == 0)].copy()
    source = seasonal_source_dates(base.target_date)
    if not (source <= pd.DatetimeIndex(base.origin)).all():
        raise ValueError('Seasonal baseline uses values after a forecast origin')
    base['source_date'] = source
    for station, run in base.groupby('station'):
        values = series_by_station[station].reindex(pd.DatetimeIndex(run.source_date))
        if values.isna().any():
            raise ValueError(f'Missing seasonal history for {station}')
        base.loc[run.index, 'y_pred'] = values.to_numpy()
    base['model'] = 'seasonal_naive'
    return base


def classify_training_climatology(series):
    """Smooth a 365-day, training-only climatology and establish fixed thresholds."""
    train = series.loc[:cfg.VALIDATION_END]
    no_leap = train[~((train.index.month == 2) & (train.index.day == 29))]
    day = pd.to_datetime({'year': np.full(len(no_leap), 2001),
                          'month': no_leap.index.month, 'day': no_leap.index.day}).dt.dayofyear
    clim = no_leap.groupby(np.asarray(day)).mean().reindex(range(1, 366)).to_numpy()
    smooth = np.mean([np.roll(clim, shift) for shift in range(-15, 16)], axis=0)
    low, high = np.quantile(smooth, [0.25, 0.75])
    tendency = np.roll(smooth, -1) - np.roll(smooth, 1)
    phase = np.where(smooth <= low, 'low', np.where(smooth >= high, 'high',
                     np.where(tendency >= 0, 'rising', 'falling')))
    q10, q90 = train.quantile([0.10, 0.90])
    return phase, float(q10), float(q90)


def classify_targets(frame, series_by_station):
    result = frame.copy()
    result['year'] = result.target_date.dt.year
    rules = {}
    for station, run in result.groupby('station'):
        phase, q10, q90 = classify_training_climatology(series_by_station[station])
        dates = run.target_date.copy()
        # Evaluation uses non-leap years, but explicitly define Feb 29 as Feb 28.
        days = np.minimum(dates.dt.day.to_numpy(), np.where(dates.dt.month.to_numpy() == 2, 28, 31))
        mapped = pd.to_datetime({'year': np.full(len(run), 2001),
                                 'month': dates.dt.month.to_numpy(), 'day': days})
        result.loc[run.index, 'phase'] = phase[mapped.dt.dayofyear.to_numpy() - 1]
        result.loc[run.index, 'extreme'] = np.where(run.y_true <= q10, 'low_extreme',
                                            np.where(run.y_true >= q90, 'high_extreme', 'middle'))
        rules[station] = {'q10_cm': q10, 'q90_cm': q90,
                          'climatology_phase_days': {key: int((phase == key).sum())
                                                      for key in ('low','rising','high','falling')}}
    return result, rules


def bootstrap_indices(n, block, replicates=BOOTSTRAP_REPLICATES, seed=BOOTSTRAP_SEED):
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(replicates, math.ceil(n / block)))
    return ((starts[:, :, None] + np.arange(block)) % n).reshape(replicates, -1)[:, :n]


def paired_comparisons(losses):
    rows = []
    for block in BLOCK_LENGTHS:
        indices = bootstrap_indices(144, block)
        for (station, horizon), group in losses.groupby(['station', 'horizon'], sort=True):
            wide = group.pivot(index='origin', columns='model', values='absolute_error').sort_index()
            if len(wide) != 144 or wide.isna().any().any():
                raise ValueError('Paired origin coverage is incomplete')
            for comparator in COMPARATORS:
                diff = wide.timesfm.to_numpy() - wide[comparator].to_numpy()
                draws = diff[indices].mean(axis=1)
                lo, hi = np.quantile(draws, [ALPHA / 2, 1 - ALPHA / 2])
                adj_lo, adj_hi = np.quantile(draws, [ALPHA / (2 * FAMILY_SIZE), 1 - ALPHA / (2 * FAMILY_SIZE)])
                rows.append(dict(station=station, horizon=horizon, comparator=comparator,
                                 block_origins=block, n_origins=len(diff), difference_mae_cm=diff.mean(),
                                 pointwise_ci_low=lo, pointwise_ci_high=hi,
                                 bonferroni_ci_low=adj_lo, bonferroni_ci_high=adj_hi,
                                 family_size=FAMILY_SIZE, replicates=BOOTSTRAP_REPLICATES))
    return pd.DataFrame(rows)


def group_metrics(frame):
    rows = []
    for kind in ('year', 'phase', 'extreme'):
        # Mean each seed's metric, not a forecast ensemble.
        grouped = frame.groupby(['station', 'horizon', kind, 'model', 'seed'], observed=True)
        per_seed = grouped.apply(lambda x: pd.Series({'mae': np.abs(x.y_pred-x.y_true).mean(),
                                                       'rmse': np.sqrt(np.mean((x.y_pred-x.y_true)**2)),
                                                       'n': len(x)}), include_groups=False).reset_index()
        for key, group in per_seed.groupby(['station', 'horizon', kind, 'model'], observed=True):
            rows.append(dict(station=key[0], horizon=key[1], group_type=kind, group=str(key[2]),
                             model=key[3], n_origins=int(group.n.iloc[0]),
                             n_seeds=len(group), mae_cm=group.mae.mean(), rmse_cm=group.rmse.mean()))
    return pd.DataFrame(rows)


def main():
    series, protocol, protocol_id = load_inputs()
    frames, hashes = [], {}
    for model in MODELS:
        directory = cfg.RESULTS_DIR / model
        path = directory / 'test_predictions.csv'
        manifest = json.loads((directory / 'manifest.json').read_text())
        if digest(path) != manifest['predictions_sha256']:
            raise ValueError(f'{model}: prediction hash mismatch')
        frame = pd.read_csv(path, parse_dates=['origin', 'target_date'])
        validate_predictions(frame, model, manifest, series, protocol_id)
        frames.append(frame)
        hashes[model] = digest(path)
    all_forecasts = pd.concat(frames, ignore_index=True)
    seasonal = seasonal_forecasts(all_forecasts, series)
    DESTINATION.mkdir(parents=True, exist_ok=True)
    write_csv(DESTINATION / 'seasonal_test_predictions.csv', seasonal)
    all_forecasts = pd.concat([all_forecasts, seasonal.drop(columns='source_date')], ignore_index=True)
    point = all_forecasts[all_forecasts.horizon.isin(cfg.HORIZONS)].copy()
    point, rules = classify_targets(point, series)
    point['absolute_error'] = np.abs(point.y_true - point.y_pred)
    losses = point.groupby(['station','horizon','origin','model'], as_index=False).absolute_error.mean()
    paired = paired_comparisons(losses)
    groups = group_metrics(point)
    overall_seed = point.groupby(['station','horizon','model','seed'], as_index=False).agg(
        mae_cm=('absolute_error','mean'), rmse_cm=('absolute_error', lambda x: np.sqrt(np.mean(x*x))), n=('absolute_error','size'))
    overall = overall_seed.groupby(['station','horizon','model'], as_index=False).agg(
        mae_cm=('mae_cm','mean'), rmse_cm=('rmse_cm','mean'), n_origins=('n','first'), n_seeds=('seed','size'))
    write_csv(DESTINATION / 'overall_metrics.csv', overall)
    write_csv(DESTINATION / 'paired_mae_differences.csv', paired)
    write_csv(DESTINATION / 'stratified_metrics.csv', groups)
    write_csv(DESTINATION / 'point_forecasts_classified.csv', point)
    write_json(DESTINATION / 'analysis_manifest.json', {
        'protocol_id':protocol_id, 'analysis':'post-hoc exploratory analysis of already inspected test set',
        'prediction_sha256':hashes, 'series_sha256':protocol['input_sha256'],
        'script_sha256':digest(__file__), 'seasonal_source':'same calendar date in prior year; February 29 maps to February 28',
        'bootstrap':{'method':'paired circular block percentile; Bonferroni marginal intervals',
            'replicates':BOOTSTRAP_REPLICATES,'seed':BOOTSTRAP_SEED,'block_lengths_origins':BLOCK_LENGTHS,
            'primary_block':PRIMARY_BLOCK,'family_size':FAMILY_SIZE,'alpha':ALPHA,
            'lstm':'average absolute loss across seeds per origin; seed uncertainty not included'},
        'stratification':{'reference_period':f'{cfg.DATA_START} through {cfg.VALIDATION_END}',
            'phase':'calendar-day climatology (Feb 29 omitted), cyclic 31-day smoothing; low/high bottom/top quartile of 365 daily means; remaining days rising/falling by local slope',
            'extreme':'observed target <= training q10 or >= training q90; diagnostic, not an alert', 'rules':rules}})
    print(f'Saved exploratory analysis to {DESTINATION}; models were not retrained.')
    print(overall[overall.horizon==90].to_string(index=False))
    print('Primary adjusted intervals excluding zero:',sum((paired.block_origins==PRIMARY_BLOCK)&(paired.bonferroni_ci_high<0)), '/',FAMILY_SIZE)

if __name__ == '__main__':
    main()
