"""Testes com dados sintéticos: protocolo, baselines, SARIMA, LSTM e estatística."""

from __future__ import annotations

import textwrap

import numpy as np
import pandas as pd
import pytest

from madeira.config import load_config
from madeira.evaluation.metrics import crps_from_quantiles, probabilistic_metrics
from madeira.evaluation.stats import (diebold_mariano, friedman_nemenyi, holm, model_confidence_set,
                                      overlap_lag)
from madeira.models.baselines import Persistence, SeasonalNaive
from madeira.protocol import Protocol, horizon_mae

H = 30


@pytest.fixture()
def experiment(tmp_path):
    dates = pd.date_range("2000-01-01", "2009-12-31", freq="D")
    t = np.arange(len(dates))
    rng = np.random.default_rng(0)
    processed = tmp_path / "processed"
    processed.mkdir()
    for station in ("a", "b"):
        values = 1000 + 300 * np.sin(2 * np.pi * t / 365.25) + rng.normal(0, 5, len(t))
        source = np.where((dates >= "2005-03-01") & (dates <= "2005-03-05"), "donor", "observed")
        pd.DataFrame({"date": dates, "river_stage": values, "source": source}).to_csv(
            processed / f"{station}.csv", index=False)
    config = tmp_path / "exp.toml"
    config.write_text(textwrap.dedent(f"""
        [experiment]
        name = "t"
        results_dir = "{tmp_path / 'results'}"
        processed_dir = "{processed}"
        stations = {{ a = "1", b = "2" }}
        data_start = "2000-01-01"
        data_end = "2009-12-31"
        horizons = [7, 15, 30]
        max_horizon = {H}
        origin_step_days = 7
        quantiles = [0.1, 0.5, 0.9]
        [selection]
        fit_end = "2004-12-31"
        end = "2005-12-31"
        [test]
        fit_ends = ["2005-12-31", "2006-12-31", "2007-12-31"]
        end = "2008-12-31"
        [models.persistence]
        kind = "persistence"
        [models.seasonal_naive]
        kind = "seasonal_naive"
    """))
    return load_config(config)


def test_windows_cover_contiguous_origins_and_respect_fit_end(experiment):
    protocol = Protocol(experiment)
    windows = protocol.test_windows()
    origins = protocol.test_origins()
    assert sum(len(o) for _, _, o in windows) == len(origins)
    for _, fit_end, window_origins in windows:
        assert (window_origins >= fit_end).all()
    assert origins[-1] + pd.Timedelta(days=H) <= experiment.test_end
    assert [w for w, _, _ in windows] == [0, 1, 2]


def test_histories_end_at_origin_and_targets_follow(experiment):
    protocol = Protocol(experiment)
    origins = protocol.selection_origins()
    task = protocol.task("a", origins)
    series = protocol.series["a"]
    for origin, history, target in zip(origins, task.histories, task.targets):
        p = series.position(origin)
        assert len(history) == p + 1 and history[-1] == series.values[p]
        np.testing.assert_array_equal(target, series.values[p + 1:p + 1 + H])


def test_reconstructed_targets_are_masked_in_selection(experiment):
    protocol = Protocol(experiment)
    task = protocol.task("a", protocol.selection_origins())
    assert not task.observed.all()
    point = task.targets.copy()
    point[~task.observed] += 1e6            # erros enormes só em alvos mascarados
    assert horizon_mae(experiment, task, point) == pytest.approx(0.0)


def test_reconstructed_test_targets_are_rejected(experiment, tmp_path):
    frame = pd.read_csv(experiment.processed_dir / "b.csv")
    frame.loc[frame.date == "2007-06-01", "source"] = "interpolated"
    frame.to_csv(experiment.processed_dir / "b.csv", index=False)
    with pytest.raises(ValueError, match="reconstruídos"):
        Protocol(experiment)


def test_naive_baselines_and_empirical_quantiles():
    train = np.arange(1000, dtype=float)
    persistence = Persistence({}, 0, {}, (0.1, 0.5, 0.9), 5)
    persistence.fit(train)
    forecast = persistence.predict([train])
    np.testing.assert_array_equal(forecast.point[0], np.full(5, 999.0))
    np.testing.assert_allclose(forecast.quantiles[0, :, 1], 999.0 + np.arange(1, 6))  # tendência linear
    seasonal = SeasonalNaive({}, 0, {}, (), 5)
    np.testing.assert_array_equal(seasonal.predict([train]).point[0], train[1000 - 365:1000 - 360])


def test_sarima_seasonal_inversion_recovers_periodic_signal():
    from madeira.models.sarima import SeasonalARIMA

    t = np.arange(365 * 6)
    rng = np.random.default_rng(1)
    y = 100 * np.sin(2 * np.pi * t / 365) + rng.normal(0, 1, len(t))
    model = SeasonalARIMA({"order": [1, 0, 0]}, 0, {"seasonal_period": 365}, (0.1, 0.5, 0.9), 30)
    model.fit(y[:365 * 5])
    forecast = model.predict([y[:365 * 5 + 10]])
    expected = 100 * np.sin(2 * np.pi * np.arange(365 * 5 + 10, 365 * 5 + 40) / 365)
    assert np.abs(forecast.point[0] - expected).mean() < 3
    assert (forecast.quantiles[0, :, 0] <= forecast.quantiles[0, :, 2]).all()


def test_lstm_pinball_produces_monotone_quantiles_and_uses_fixed_epochs():
    pytest.importorskip("torch")
    from madeira.models.lstm import LSTMForecaster

    y = np.sin(np.arange(800) / 20) * 100 + 1000
    settings = {"horizons": [5, 10], "loss": "pinball", "max_epochs": 2, "batch_size": 32, "threads": 1}
    model = LSTMForecaster({"context_length": 30, "hidden_size": 4}, 0, settings, (0.1, 0.5, 0.9), 10)
    model.fit(y, fixed_epochs=2)
    forecast = model.predict([y, y[:-3]]).check(2, 10, (0.1, 0.5, 0.9))
    assert model.metadata["epochs"] == 2
    np.testing.assert_array_equal(forecast.point, forecast.quantiles[:, :, 1])


def test_diebold_mariano_detects_difference_and_holm_is_monotone():
    rng = np.random.default_rng(3)
    base = rng.gamma(2, 1, 400)
    better = base * 0.8
    result = diebold_mariano(better, base, lag=overlap_lag(30, 7))
    assert result["dm_stat"] < 0 and result["p_value"] < 1e-6
    same = diebold_mariano(base + rng.normal(0, 0.01, 400), base, lag=4)
    assert same["p_value"] > 0.01
    adjusted = holm([0.01, 0.04, 0.03, 0.5])
    np.testing.assert_allclose(adjusted, [0.04, 0.09, 0.09, 0.5])


def test_mcs_keeps_best_and_drops_clearly_worse():
    rng = np.random.default_rng(4)
    good = rng.gamma(2, 1, 300)
    losses = np.column_stack([good, good * 1.01 + rng.normal(0, .01, 300), good * 3])
    p = model_confidence_set(losses, ["a", "b", "c"], block=5, alpha=0.1, replicates=500)
    assert p["a"] >= 0.1 and p["c"] < 0.1


def test_friedman_ranks():
    scores = np.array([[1, 2, 3], [1, 3, 2], [1, 2, 3], [1, 2, 3]], dtype=float)
    result = friedman_nemenyi(scores, ["x", "y", "z"])
    assert result["mean_rank"]["x"] == 1.0 and result["nemenyi_cd"] > 0


def test_crps_of_perfect_quantiles_is_zero_and_coverage():
    y = np.array([1.0, 2.0, 3.0])
    q = np.repeat(y[:, None], 3, axis=1)
    assert crps_from_quantiles(y, q, [0.1, 0.5, 0.9]).sum() == 0
    metrics = probabilistic_metrics(y, q + np.array([-1, 0, 1]), [0.1, 0.5, 0.9])
    assert metrics["coverage80"] == 1.0
