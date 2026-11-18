# ============================================================
# CHECK 2 - ARE THE SAVED RESULTS AND THE MODEL CONSISTENT?
# WHAT : Checks the hypothesis results, the model's inputs and the drift results.
# WHY  : Makes sure nothing was changed by accident and the model cannot "cheat".
# RUN  : venv\Scripts\python -m pytest
# ============================================================
import json

import settings
from step4_delay_model import load_saved_model


def read(name):
    return json.loads((settings.MODELS_FOLDER / f"{name}.json").read_text())


def test_h1_did_result():
    h1 = read("did_results")["H1_did"]
    assert h1["p_value"] < 0.05                         # the effect is real (significant) ...
    assert h1["beta3_minutes"] < 25 and not h1["supported"]   # ... but below the 25-minute claim
    assert 15 < h1["robustness_aircraft_day_fe"]["beta3_minutes"] < 25


def test_h2_psm_result():
    h2 = read("did_results")["H2_psm"]
    assert h2["supported"] and h2["reduction_pct"] >= 25
    assert h2["max_smd_after"] < 0.1                    # twins are well matched


def test_model_uses_only_pre_departure_inputs():
    model, _ = load_saved_model()
    assert model["features"] == settings.MODEL_INPUTS
    assert not set(model["features"]) & set(settings.FORBIDDEN_INPUTS)


def test_model_quality_and_shap():
    risk = read("risk_results")
    assert risk["Delay15"]["metrics"]["auc"] > 0.8
    for target in settings.TARGETS:
        assert risk[target]["metrics"]["shap_additivity_max_abs_err"] < 1e-6   # SHAP adds up exactly


def test_drift_results_present():
    drift = read("drift_results")
    assert drift["storm"]["days"] and drift["auc_drop_storm_vs_clear"] < 0.05
