# ============================================================
# STEP 4 - DELAY PREDICTION MODEL (LightGBM) + REASONS (SHAP)
# WHAT : Predicts for one flight:
#          - the chance it arrives more than 15 minutes late   (Delay15)
#          - the chance it arrives more than 3 hours late      (Delay180, compensation level)
#        and explains each prediction with SHAP: which inputs pushed the
#        chance UP and which pushed it DOWN.
# WHY  : The operations team needs a warning BEFORE departure, and the claims
#        team needs to see WHY a flight was late (plane arrived late? weather?).
# INPUT: data/ssot.parquet, models/lgbm.pkl, models/explainer.pkl (saved, trained model)
# OUTPUT: printed test-week scores, reports/shap_top_reasons.png
# RUN  : python step4_delay_model.py            -> uses the SAVED model (no training)
#        python step4_delay_model.py --retrain  -> trains the model again from scratch
#                                                  (overwrites the saved model - not needed
#                                                   for the demo; the saved model is final)
# STEPS: Part A (used by the app): load saved model, prepare inputs, predict + reasons
#        Part B: check the saved model on the test week (July 25-31), draw the SHAP chart
#        Part C: the training recipe (only with --retrain)
# ============================================================
import json
import pickle
import sys

import settings          # first: it also switches off an MLflow start-up message

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, roc_auc_score

MODEL_FILE = settings.MODELS_FOLDER / "lgbm.pkl"
EXPLAINER_FILE = settings.MODELS_FOLDER / "explainer.pkl"
RESULTS_FILE = settings.MODELS_FOLDER / "risk_results.json"


# ============================================================
# PART A - USE THE SAVED MODEL (this is what the app calls)
# ============================================================
def load_saved_model():
    """Read the trained model and its SHAP explainers from the models folder."""
    with open(MODEL_FILE, "rb") as file:
        model = pickle.load(file)          # dict: categories + one model per target
    with open(EXPLAINER_FILE, "rb") as file:
        explainers = pickle.load(file)     # dict: one SHAP explainer per target
    return model, explainers


def prepare_model_input(flights, categories):
    """
    Turn flight rows into the 25 model inputs, in the fixed order from settings.py.
    Text columns (airports, airline) become "categories" with the same list of
    possible values the model saw in training; every other input becomes a number.
    """
    X = flights[settings.MODEL_INPUTS].copy()
    for column in settings.TEXT_INPUTS:
        X[column] = pd.Categorical(X[column], categories=categories[column])
    for column in settings.NUMBER_INPUTS:
        X[column] = X[column].astype(float)
    return X


def predict_flight(flight, model, explainers, number_of_reasons=6):
    """
    flight: one flight as a dict (one row of the SSOT).
    Returns, for Delay15 and Delay180: the chance (0-1) and the top reasons.
    A reason's "shap" value > 0 pushed the chance UP, < 0 pushed it DOWN.
    """
    X = prepare_model_input(pd.DataFrame([flight]), model["categories"])
    answer = {}
    for target in settings.TARGETS:
        chance = float(model[target]["calibrator"].predict_proba(X)[0, 1])

        shap_values = explainers[target].shap_values(X)
        shap_values = (shap_values[1] if isinstance(shap_values, list) else shap_values)[0]
        base = explainers[target].expected_value                      # the average starting point
        base = float(base[1] if np.ndim(base) else base)

        biggest_first = np.argsort(-np.abs(shap_values))[:number_of_reasons]
        reasons = []
        for i in biggest_first:
            value = X.iloc[0, i]
            reasons.append({"feature": model["features"][i],
                            "value": None if pd.isna(value) else (value.item() if hasattr(value, "item") else value),
                            "shap": float(shap_values[i])})

        answer[target] = {"risk": chance, "threshold": model[target]["threshold"],
                          "flag": chance >= model[target]["threshold"],
                          "shap_base_logodds": base, "reasons": reasons}
    return answer


# ============================================================
# PART B - CHECK THE SAVED MODEL ON THE TEST WEEK + SHAP CHART
# ============================================================
def load_flights_that_arrived():
    ssot = pd.read_parquet(settings.SSOT_FILE)
    return ssot[(ssot.is_cancelled == 0) & ssot.ArrDelay.notna()].copy()


def check_on_test_week(model):
    """Score every flight of July 25-31 (never used in training) with the saved model."""
    flights = load_flights_that_arrived()
    test_week = flights[flights.DayOfMonth > settings.LAST_CALIBRATION_DAY]
    X = prepare_model_input(test_week, model["categories"])
    scores = {}
    for target in settings.TARGETS:
        actual = test_week[target].astype(int).to_numpy()
        chance = model[target]["calibrator"].predict_proba(X)[:, 1]
        threshold = model[target]["threshold"]
        scores[target] = {
            "auc": roc_auc_score(actual, chance),                     # 1.0 = perfect ranking, 0.5 = coin toss
            "accuracy@0.5": accuracy_score(actual, chance >= 0.5),
            "f1@best_thr": f1_score(actual, chance >= threshold),
            "brier": brier_score_loss(actual, chance),                 # 0 = perfect probabilities
            "n_test": int(len(actual)),
        }
        print(f"  {target}: AUC {scores[target]['auc']:.3f} | accuracy {scores[target]['accuracy@0.5']:.3f} | "
              f"F1 {scores[target]['f1@best_thr']:.3f} at threshold {threshold:.2f} | "
              f"Brier {scores[target]['brier']:.4f} | {len(actual):,} test flights")
    return scores


# plain names for the inputs, used on charts and in the app
PLAIN_NAMES = {
    "Prev_Flight_ArrDelay": "How late the incoming plane landed",
    "Turnaround_Buffer_Mins": "Planned time between flights",
    "DepHourLocal": "Departure hour",
    "Dest": "Destination airport",
    "Origin": "Departure airport",
    "Reporting_Airline": "Airline",
    "relh": "Humidity",
    "tmpf": "Temperature",
    "dwpf": "Dew point",
    "Leg_Number": "Which flight of the plane's day",
    "Distance": "Flight distance",
    "CRSElapsedTime": "Scheduled flight time",
    "DayOfWeek": "Day of week",
    "vsby": "Visibility",
    "p01i": "Rain in the last hour",
    "gust": "Wind gusts",
    "sknt": "Wind speed",
    "drct": "Wind direction",
    "alti": "Air pressure",
    "sky_cover": "Cloud cover",
    "wx_severe": "Severe-weather hour",
    "Is_First_Leg": "First flight of the plane's day",
    "Negative_Sched_Buffer": "Plane swapped that day",
    "Rotation_Chain_OK": "Plane came from this airport",
    "Dest_Is_Hub": "Destination is a hub",
}


def draw_shap_chart():
    """Top 10 reasons overall (average size of the SHAP push), from the saved results file."""
    results = json.loads(RESULTS_FILE.read_text())
    importance = pd.Series(results["Delay15"]["shap_importance"]).sort_values(ascending=False).head(10)
    importance = importance.iloc[::-1]                       # biggest at the top of a horizontal chart
    labels = [PLAIN_NAMES.get(name, name) for name in importance.index]

    fig, ax = plt.subplots(figsize=(8, 4.8), facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    ax.barh(labels, importance.values, color="#2a78d6", height=0.6)
    for y, value in enumerate(importance.values):
        ax.annotate(f"{value:.2f}", (value, y), xytext=(4, 0), textcoords="offset points",
                    va="center", color="#52514e")
    ax.set_xlabel("Average push on the delay prediction (mean |SHAP|, log-odds)", color="#52514e")
    ax.set_title("What drives the delay prediction most? (SHAP, > 15 min model)", loc="right", fontsize=12)
    ax.grid(axis="x", color="#e1e0d9"); ax.set_axisbelow(True)
    for side in ["top", "right", "bottom"]:
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(settings.REPORTS_FOLDER / "shap_top_reasons.png", dpi=150)
    plt.close(fig)
    print("  saved reports/shap_top_reasons.png")


# ============================================================
# PART C - THE TRAINING RECIPE (only runs with --retrain)
# ============================================================
LIGHTGBM_SETTINGS = dict(
    n_estimators=600,        # up to 600 small trees ...
    learning_rate=0.05,      # ... each correcting the previous ones a little
    num_leaves=63, min_child_samples=50,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8,   # each tree sees 80% of rows/inputs
    reg_lambda=1.0, random_state=settings.SEED, verbose=-1)


def calibration_error(actual, chance, bins=10):
    """Average gap between predicted chance and real frequency (0 = perfectly honest probabilities)."""
    edges = np.linspace(0, 1, bins + 1)
    bin_of = np.clip(np.digitize(chance, edges) - 1, 0, bins - 1)
    total = 0.0
    for b in range(bins):
        inside = bin_of == b
        if inside.any():
            total += abs(actual[inside].mean() - chance[inside].mean()) * inside.mean()
    return float(total)


def best_threshold(actual, chance):
    """The cut-off (0.05 ... 0.95) that gives the best F1 score."""
    candidates = np.linspace(0.05, 0.95, 91)
    f1_scores = [f1_score(actual, chance >= t) for t in candidates]
    return float(candidates[np.argmax(f1_scores)])


def reliability_chart(actual, raw_chance, calibrated_chance, target):
    """Predicted chance vs what really happened - points on the diagonal = honest probabilities."""
    from sklearn.calibration import calibration_curve
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "--", color="grey", label="perfect")
    for chance, label in [(raw_chance, "LightGBM raw"), (calibrated_chance, "isotonic-calibrated")]:
        observed, predicted = calibration_curve(actual, chance, n_bins=10, strategy="quantile")
        ax.plot(predicted, observed, "o-", label=label)
    ax.set_xlabel("predicted probability"); ax.set_ylabel("observed frequency")
    ax.set_title(f"Reliability diagram - {target} (test 25-31 Jul)")
    ax.legend()
    file = settings.REPORTS_FOLDER / f"reliability_{target}.png"
    fig.tight_layout(); fig.savefig(file, dpi=120); plt.close(fig)
    return file


def train_one_target(flights, target, categories):
    import lightgbm as lgb
    import shap
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.frozen import FrozenEstimator

    # 1) split by date: train 1-21, calibrate 22-24, test 25-31
    day = flights.DayOfMonth
    train = flights[day <= settings.LAST_TRAIN_DAY]
    calibrate = flights[(day > settings.LAST_TRAIN_DAY) & (day <= settings.LAST_CALIBRATION_DAY)]
    test = flights[day > settings.LAST_CALIBRATION_DAY]
    X_train, X_cal, X_test = (prepare_model_input(part, categories) for part in (train, calibrate, test))
    y_train, y_cal, y_test = (part[target].astype(int).to_numpy() for part in (train, calibrate, test))

    # 2) rare targets (3 h+ delays are ~3%) get extra weight so the model does not ignore them
    positive_weight = 1.0 if y_train.mean() > 0.1 else float((1 - y_train.mean()) / y_train.mean()) ** 0.5

    # 3) train LightGBM; stop adding trees when the calibration-days AUC stops improving
    lightgbm = lgb.LGBMClassifier(**LIGHTGBM_SETTINGS, scale_pos_weight=positive_weight)
    lightgbm.fit(X_train, y_train, eval_set=[(X_cal, y_cal)], eval_metric="auc",
                 callbacks=[lgb.early_stopping(100, first_metric_only=True, verbose=False)])

    # 4) calibrate: isotonic regression maps raw scores to honest probabilities
    calibrator = CalibratedClassifierCV(FrozenEstimator(lightgbm), method="isotonic").fit(X_cal, y_cal)

    # 5) test-week scores
    raw_chance = lightgbm.predict_proba(X_test)[:, 1]
    chance = calibrator.predict_proba(X_test)[:, 1]
    threshold = best_threshold(y_cal, calibrator.predict_proba(X_cal)[:, 1])
    metrics = {
        "auc": roc_auc_score(y_test, chance), "accuracy@0.5": accuracy_score(y_test, chance >= 0.5),
        "f1@best_thr": f1_score(y_test, chance >= threshold), "threshold": threshold,
        "brier": brier_score_loss(y_test, chance), "ece_calibrated": calibration_error(y_test, chance),
        "ece_raw": calibration_error(y_test, raw_chance), "base_rate_test": float(y_test.mean()),
        "n_train": int(len(y_train)), "n_test": int(len(y_test)),
        "best_iteration": int(lightgbm.best_iteration_ or LIGHTGBM_SETTINGS["n_estimators"]),
    }

    # 6) SHAP explainer + check: SHAP pushes + starting point must add up to the model's raw score
    explainer = shap.TreeExplainer(lightgbm.booster_)
    sample = X_test.sample(min(2000, len(X_test)), random_state=settings.SEED)
    shap_values = explainer.shap_values(sample)
    shap_values = shap_values[1] if isinstance(shap_values, list) else shap_values
    raw_score = lightgbm.booster_.predict(sample, raw_score=True)
    base = explainer.expected_value
    base = base[1] if np.ndim(base) else base
    metrics["shap_additivity_max_abs_err"] = float(np.abs(shap_values.sum(1) + base - raw_score).max())
    importance = pd.Series(np.abs(shap_values).mean(0), index=settings.MODEL_INPUTS).sort_values(ascending=False)

    chart = reliability_chart(y_test, raw_chance, chance, target)
    return lightgbm, calibrator, explainer, metrics, importance, chart


def retrain():
    import mlflow
    flights = load_flights_that_arrived()
    categories = {column: sorted(flights[column].dropna().unique()) for column in settings.TEXT_INPUTS}
    model = {"features": settings.MODEL_INPUTS, "categorical": settings.TEXT_INPUTS, "categories": categories}
    explainers, results = {}, {}
    for target in settings.TARGETS:
        with settings.start_mlflow_run(f"engine_d_lgbm_{target}"):
            lightgbm, calibrator, explainer, metrics, importance, chart = train_one_target(flights, target, categories)
            model[target] = {"model": lightgbm, "calibrator": calibrator, "threshold": metrics["threshold"]}
            explainers[target] = explainer
            results[target] = {"metrics": metrics, "shap_importance": importance.round(5).to_dict()}
            mlflow.log_params(dict(LIGHTGBM_SETTINGS) | {"target": target, "split": "1-21/22-24/25-31"})
            mlflow.log_metrics({name.replace("@", "_at_"): value for name, value in metrics.items()})
            mlflow.log_artifact(str(chart))
        print(target, {name: round(value, 4) for name, value in metrics.items()})
    with open(MODEL_FILE, "wb") as file:
        pickle.dump(model, file)
    with open(EXPLAINER_FILE, "wb") as file:
        pickle.dump(explainers, file)
    RESULTS_FILE.write_text(json.dumps(results, indent=2, default=float))


# ============================================================
# MAIN
# ============================================================
def main():
    if "--retrain" in sys.argv:
        print("Training the model again from scratch (this overwrites models/lgbm.pkl) ...")
        retrain()
        return
    print("Using the SAVED model (no training). Test week = July 25-31:")
    model, explainers = load_saved_model()
    check_on_test_week(model)
    draw_shap_chart()


if __name__ == "__main__":
    main()
