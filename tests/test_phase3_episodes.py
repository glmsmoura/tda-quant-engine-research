"""Feature: Phase 3 episode diagnostics, train-only alarms and lead/lag timing.

Covers episode search windows, event counts, first-chronological alarm
selection, positive-before-peak lead conventions, explicit misses, feature
argmax timing ties, train-only fold threshold refits that match primary OOS
predictions, and refit parity failures.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from tda_engine.data.splits import WalkForwardSplit
from tda_engine.evaluation.controls import _positive_probabilities, build_model
from tda_engine.evaluation.phase3 import (
    BASELINE_COLUMNS,
    PRIMARY_AUGMENTED_COLUMNS,
    PRIMARY_TDA_FEATURES,
    compute_fold_alarm_thresholds,
    evaluate_feature_sets,
    run_episode_diagnostics,
)

THRESHOLD_COLUMNS = (
    "logistic_B_top10",
    "logistic_B_top5",
    "logistic_BT_top10",
    "logistic_BT_top5",
    "h1_landscape_l2_norm_z_p90",
    "h1_wasserstein2_prev_z_p90",
)


def _synthetic_episode_inputs() -> tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame
]:
    dates = pd.bdate_range("2020-01-02", periods=400)
    features = pd.DataFrame(
        {
            "h1_landscape_l2_norm_z": np.full(400, 0.5),
            "h1_wasserstein2_prev_z": np.full(400, 0.5),
        },
        index=dates,
    )
    features.index.name = "date"
    features.loc[dates[290], "h1_landscape_l2_norm_z"] = 1.9
    features.loc[dates[[292, 293]], "h1_landscape_l2_norm_z"] = 3.0
    features.loc[dates[305], "h1_wasserstein2_prev_z"] = 2.5

    y_true = np.zeros(400)
    y_true[10] = 1.0
    y_true[299] = 1.0
    y_true[310] = 1.0
    scores_b = np.full(400, 0.1)
    scores_b[[295, 298]] = [0.85, 0.99]
    scores_bt = np.full(400, 0.05)
    predictions_b = pd.DataFrame(
        {
            "fold": np.zeros(400, dtype=int),
            "y_true": y_true,
            "score": scores_b,
        },
        index=dates,
    )
    predictions_bt = pd.DataFrame(
        {
            "fold": np.zeros(400, dtype=int),
            "y_true": y_true,
            "score": scores_bt,
        },
        index=dates,
    )
    # Deliberately shuffle row order to assert chronological handling.
    predictions_b = predictions_b.iloc[::-1]
    predictions_bt = pd.concat([predictions_bt.iloc[1::2], predictions_bt.iloc[0::2]])

    episodes = pd.DataFrame(
        [
            {
                "episode_id": 1,
                "name": "Synthetic episode",
                "shock_type": "test",
                "peak_date": dates[300],
                "trough_date": dates[320],
                "recovery_date": pd.NaT,
                "recovery_status": "unrecovered",
                "drawdown": -0.11,
            }
        ]
    )
    thresholds = pd.DataFrame(
        [
            {
                "logistic_B_top10": 0.8,
                "logistic_B_top5": 0.9,
                "logistic_BT_top10": 0.8,
                "logistic_BT_top5": 0.9,
                "h1_landscape_l2_norm_z_p90": 1.5,
                "h1_wasserstein2_prev_z_p90": 2.0,
            }
        ],
        index=pd.Index([0], name="fold"),
    )
    return features, episodes, predictions_b, predictions_bt, thresholds


def test_run_episode_diagnostics_window_events_alarms_and_leads() -> None:
    """Given one synthetic episode with shuffled prediction rows and fixed thresholds.
    When episode diagnostics run with a 252-session search window.
    Then the window starts 252 sessions before the peak, scored rows/events are
    counted, the first chronological alarm sets positive before-peak leads, and
    undetected rules are reported as misses with NaN leads.
    """
    features, episodes, predictions_b, predictions_bt, thresholds = _synthetic_episode_inputs()
    result = run_episode_diagnostics(
        features,
        episodes,
        predictions_b=predictions_b,
        predictions_bt=predictions_bt,
        thresholds=thresholds,
        search_sessions=252,
    )
    row = result.diagnostics.iloc[0]
    assert row["episode_id"] == 1
    assert row["window_start_date"] == str(features.index[48].date())
    assert row["window_end_date"] == str(features.index[320].date())
    assert row["scored_rows"] == 273
    assert row["events"] == 1
    assert row["events_in_search_window"] == 2

    assert bool(row["detected_B_top10"]) is True
    assert row["first_alarm_B_top10"] == str(features.index[295].date())
    assert row["lead_to_peak_B_top10"] == pytest.approx(5)
    assert row["lead_to_trough_B_top10"] == pytest.approx(25)

    assert bool(row["detected_B_top5"]) is True
    assert row["first_alarm_B_top5"] == str(features.index[298].date())
    assert row["lead_to_peak_B_top5"] == pytest.approx(2)

    for rule in ("B_T_top10", "B_T_top5", "feature_wasserstein_p90"):
        assert bool(row[f"detected_{rule}"]) is False
        assert row[f"first_alarm_{rule}"] is None
        assert np.isnan(row[f"lead_to_peak_{rule}"])
    assert 1 in result.missed_by_rule["B_T_top10"]

    assert bool(row["detected_feature_landscape_p90"]) is True
    assert row["first_alarm_feature_landscape_p90"] == str(features.index[290].date())
    assert row["lead_to_peak_feature_landscape_p90"] == pytest.approx(10)


def test_run_episode_diagnostics_feature_argmax_first_chronological_and_lag() -> None:
    """Given tied landscape maxima and an after-peak Wasserstein maximum.
    When feature timing is computed on the scored episode window.
    Then ties resolve to the earliest date and after-peak maxima produce
    negative lead-to-peak (lag) values.
    """
    features, episodes, predictions_b, predictions_bt, thresholds = _synthetic_episode_inputs()
    result = run_episode_diagnostics(
        features,
        episodes,
        predictions_b=predictions_b,
        predictions_bt=predictions_bt,
        thresholds=thresholds,
        search_sessions=252,
    )
    timing = result.feature_timing.set_index(["episode_id", "feature"])
    landscape = timing.loc[(1, "h1_landscape_l2_norm_z")]
    assert landscape["argmax_date"] == str(features.index[292].date())
    assert landscape["argmax_value_z"] == pytest.approx(3.0)
    assert landscape["lead_to_peak_sessions"] == pytest.approx(8)
    assert landscape["lead_to_trough_sessions"] == pytest.approx(28)

    wasserstein = timing.loc[(1, "h1_wasserstein2_prev_z")]
    assert wasserstein["argmax_date"] == str(features.index[305].date())
    assert wasserstein["lead_to_peak_sessions"] == pytest.approx(-5)
    assert wasserstein["lead_to_trough_sessions"] == pytest.approx(15)
    assert set(result.feature_timing["feature"]) == set(PRIMARY_TDA_FEATURES)


def test_run_episode_diagnostics_rejects_mismatched_prediction_targets() -> None:
    """Given B and B+T predictions with different y_true values on shared dates.
    When episode diagnostics are requested.
    Then ValueError is raised instead of mixing target definitions.
    """
    features, episodes, predictions_b, predictions_bt, thresholds = _synthetic_episode_inputs()
    tampered = predictions_bt.copy()
    tampered.loc[features.index[310], "y_true"] = 0.0
    with pytest.raises(ValueError, match="y_true"):
        run_episode_diagnostics(
            features,
            episodes,
            predictions_b=predictions_b,
            predictions_bt=tampered,
            thresholds=thresholds,
            search_sessions=252,
        )


def _threshold_panel() -> tuple[pd.DataFrame, pd.Series, WalkForwardSplit]:
    rng = np.random.default_rng(20261232)
    dates = pd.bdate_range("2018-01-01", periods=560)
    features = pd.DataFrame(index=dates)
    for column in PRIMARY_AUGMENTED_COLUMNS:
        features[column] = rng.normal(size=len(dates))
    features.index.name = "date"
    logits = -1.4 + 0.8 * features["rv20"] + 0.4 * features["h1_landscape_l2_norm_z"]
    labels = pd.Series(
        (rng.random(len(dates)) < expit(logits)).astype(float),
        index=dates,
        name="label",
    )
    labels.iloc[-5:] = np.nan
    splitter = WalkForwardSplit(
        train_years=1,
        test_months=4,
        embargo_days=5,
        horizon_days=5,
        expanding=True,
        min_train_days=100,
    )
    features["is_locked_test_row"] = False
    for fold in splitter.split(dates):
        features.iloc[fold.test_idx, features.columns.get_loc("is_locked_test_row")] = True
    return features, labels, splitter


def test_compute_fold_alarm_thresholds_is_train_only_and_matches_manual_quantiles() -> None:
    """Given a synthetic walk-forward panel and expected primary predictions.
    When fold alarm thresholds are computed and then test labels are mutated.
    Then thresholds equal manual training-score/feature quantiles and the first
    fold thresholds are unchanged by test-period label changes.
    """
    features, labels, splitter = _threshold_panel()
    comparison = evaluate_feature_sets(
        features,
        labels,
        BASELINE_COLUMNS,
        PRIMARY_AUGMENTED_COLUMNS,
        model="logistic",
        splitter=splitter,
    )
    expected = {
        "B": comparison.baseline.predictions,
        "B_T": comparison.augmented.predictions,
    }
    thresholds = compute_fold_alarm_thresholds(
        features,
        labels,
        splitter=splitter,
        expected_predictions=expected,
    )
    assert set(THRESHOLD_COLUMNS).issubset(thresholds.columns)
    assert thresholds.index.name == "fold"

    first_fold = next(iter(splitter.split(features.index)))
    required = list(dict.fromkeys([*BASELINE_COLUMNS, *PRIMARY_AUGMENTED_COLUMNS]))
    train_dates = features.index[first_fold.train_idx]
    x_train_all = features.loc[train_dates, required]
    y_train = labels.reindex(train_dates).astype("float64")
    train_mask = y_train.notna() & x_train_all.notna().all(axis=1)

    for _model_name, columns, prefix in (
        ("B", BASELINE_COLUMNS, "logistic_B"),
        ("B_T", PRIMARY_AUGMENTED_COLUMNS, "logistic_BT"),
    ):
        model = build_model("logistic")
        model.fit(features.loc[train_dates[train_mask], list(columns)], y_train.loc[train_mask])
        train_scores = _positive_probabilities(
            model, features.loc[train_dates[train_mask], list(columns)]
        )
        q90, q95 = np.quantile(train_scores, [0.90, 0.95], method="linear")
        assert thresholds.loc[first_fold.fold, f"{prefix}_top10"] == pytest.approx(q90)
        assert thresholds.loc[first_fold.fold, f"{prefix}_top5"] == pytest.approx(q95)

    for feature in PRIMARY_TDA_FEATURES:
        manual = np.quantile(
            features.loc[train_dates[train_mask], feature].to_numpy(dtype=float),
            0.90,
            method="linear",
        )
        assert thresholds.loc[first_fold.fold, f"{feature}_p90"] == pytest.approx(manual)

    mutated_labels = labels.copy()
    mutated_labels.iloc[first_fold.test_idx] = 1.0 - mutated_labels.iloc[first_fold.test_idx]
    updated = compute_fold_alarm_thresholds(
        features,
        mutated_labels,
        splitter=splitter,
    )
    for column in THRESHOLD_COLUMNS:
        assert updated.loc[first_fold.fold, column] == pytest.approx(
            thresholds.loc[first_fold.fold, column]
        )


def test_compute_fold_alarm_thresholds_rejects_refit_parity_mismatch() -> None:
    """Given expected predictions whose first-fold score is tampered.
    When fold thresholds are computed with refit parity checking.
    Then ValueError naming parity is raised.
    """
    features, labels, splitter = _threshold_panel()
    comparison = evaluate_feature_sets(
        features,
        labels,
        BASELINE_COLUMNS,
        PRIMARY_AUGMENTED_COLUMNS,
        model="logistic",
        splitter=splitter,
    )
    first_fold = next(iter(splitter.split(features.index)))
    tampered = comparison.baseline.predictions.copy()
    target_date = features.index[int(first_fold.test_idx[0])]
    tampered.loc[target_date, "score"] = tampered.loc[target_date, "score"] + 0.5
    with pytest.raises(ValueError, match="parity"):
        compute_fold_alarm_thresholds(
            features,
            labels,
            splitter=splitter,
            expected_predictions={
                "B": tampered,
                "B_T": comparison.augmented.predictions,
            },
        )
