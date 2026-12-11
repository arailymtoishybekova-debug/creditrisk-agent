import numpy as np

from creditrisk.data import (DAYS_EMPLOYED_ANOMALY, FEATURES, TARGET, build_features, make_synthetic, split)
from creditrisk.model import risk_band


def test_synthetic_has_home_credit_columns_and_realistic_default_rate():
    df = make_synthetic(5000, seed=1)
    assert {"SK_ID_CURR", "TARGET", "DAYS_BIRTH", "EXT_SOURCE_2"} <= set(df.columns)
    assert 0.04 < df[TARGET].mean() < 0.14


def test_features_handle_days_employed_anomaly():
    df = make_synthetic(500, seed=2)
    df.loc[0, "DAYS_EMPLOYED"] = DAYS_EMPLOYED_ANOMALY
    f = build_features(df)
    assert list(f.columns) == FEATURES
    assert f.loc[0, "EMPLOYED_ANOMALY"] == 1 and np.isnan(f.loc[0, "YEARS_EMPLOYED"])
    assert (f["AGE_YEARS"] > 18).all()


def test_gender_is_not_a_feature():
    assert "CODE_GENDER" not in FEATURES


def test_split_is_stratified_and_disjoint():
    df = make_synthetic(4000, seed=3)
    tr, te = split(df)
    assert len(te) == 800
    assert not set(tr.SK_ID_CURR) & set(te.SK_ID_CURR)
    assert abs(tr[TARGET].mean() - te[TARGET].mean()) < 0.01


def test_model_beats_random_and_reports_baseline(trained):
    model, _ = trained
    assert model.metrics["auc_lightgbm"] > 0.7
    assert "auc_baseline_logreg" in model.metrics


def test_shap_values_add_up_to_prediction(trained):
    model, test = trained
    rows = test.iloc[:20]
    contrib = model.contributions_raw(rows)
    logit = contrib.sum(axis=1).values
    p = 1 / (1 + np.exp(-logit))
    assert np.allclose(p, model.predict_proba_raw(rows), atol=1e-6)


def test_risk_bands():
    assert risk_band(0.01) == "low" and risk_band(0.10) == "medium" and risk_band(0.5) == "high"
