# ============================================================
# STEP 5 - DRIFT CHECK (RQ2): DOES THE MODEL GET WORSE ON STORM / BUSY DAYS?
# WHAT : Compares how well a delay model works on normal clear-weather days
#        vs severe-thunderstorm days vs peak-traffic days (all within July 2026).
#          - "concept drift": does the model's accuracy drop?        (AUC, accuracy, Brier)
#          - "data drift"   : do the input values look different?   (Evidently AI report)
# WHY  : RQ2 of our project. If accuracy drops a lot on storm days, the airline
#        cannot trust the model exactly when it matters most.
# INPUT: models/drift_results.json (saved results), reports/drift_clear_vs_storm.html
# OUTPUT: printed table, reports/drift_chart.png
# RUN  : python step5_drift_check.py          -> shows the SAVED results (no training)
#        python step5_drift_check.py --rerun  -> repeats the whole analysis (trains a small
#                                                comparison model; overwrites the saved results)
# STEPS: 1) sort July days into clear / storm / peak  2) train a model on 70% of clear days
#        3) score held-out clear, storm and peak days  4) Evidently report (clear vs storm)
#        5) save + log to MLflow  6) chart
# MLFLOW: every training run of the project is logged. To look at them:
#         mlflow ui --backend-store-uri sqlite:///mlflow.db   then open http://127.0.0.1:5000
# ============================================================
import json
import sys

import settings          # first: it also switches off an MLflow start-up message

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS_FILE = settings.MODELS_FOLDER / "drift_results.json"
EVIDENTLY_REPORT = settings.REPORTS_FOLDER / "drift_clear_vs_storm.html"
DAY_SETS = {"clear_holdout": "Clear days (not used in training)",
            "storm": "Storm days", "peak_unseen": "Peak-traffic days"}


# ------------------------------------------------------------
# SHOW THE SAVED RESULTS (default)
# ------------------------------------------------------------
def show_results(results):
    table = pd.DataFrame({DAY_SETS[name]: {"days of July": ", ".join(str(d) for d in results[name]["days"]),
                                           "AUC": round(results[name]["auc"], 4),
                                           "accuracy": round(results[name]["accuracy"], 4),
                                           "Brier": round(results[name]["brier"], 4),
                                           "flights": results[name]["n"],
                                           "delay rate": round(results[name]["delay_rate"], 3)}
                          for name in DAY_SETS}).T
    print(table.to_string())
    print(f"\nAUC drop on storm days: {results['auc_drop_storm_vs_clear']:.4f}   "
          f"on peak days: {results['auc_drop_peak_unseen_vs_clear']:.4f}")
    drifted = results["evidently_drifted_columns"]
    print(f"Evidently: {drifted['count']:.0f} input columns changed noticeably on storm days "
          f"(share {drifted['share']:.2f}). Full report: {EVIDENTLY_REPORT}")
    print("Meaning: the inputs DO shift on storm days, but the model's accuracy barely drops -> "
          "it stays reliable when weather is bad.")


def draw_chart(results):
    names = list(DAY_SETS)
    auc = [results[name]["auc"] for name in names]
    labels = [DAY_SETS[name].replace(" (", "\n(") for name in names]
    fig, ax = plt.subplots(figsize=(8, 4.5), facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    bars = ax.bar(labels, auc, width=0.55, color="#2a78d6")
    for bar in bars:
        ax.annotate(f"{bar.get_height():.3f}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    ha="center", va="bottom", xytext=(0, 3), textcoords="offset points", color="#52514e")
    ax.set_ylim(0.5, 0.9)              # 0.5 = coin toss, so the axis starts there
    ax.set_ylabel("AUC (0.5 = coin toss, 1.0 = perfect)", color="#52514e")
    ax.set_title(f"RQ2: model quality barely drops on storm days "
                 f"(AUC -{results['auc_drop_storm_vs_clear']:.3f})", loc="left", fontsize=12)
    ax.grid(axis="y", color="#e1e0d9"); ax.set_axisbelow(True)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(settings.REPORTS_FOLDER / "drift_chart.png", dpi=150)
    plt.close(fig)
    print("Saved reports/drift_chart.png")


# ------------------------------------------------------------
# REPEAT THE WHOLE ANALYSIS (only with --rerun)
# ------------------------------------------------------------
def sort_days(flights):
    """storm day = top 25% of days by share of severe-weather departures; peak day = top 25% by number of flights."""
    by_day = flights.groupby("DayOfMonth").agg(severe_share=("wx_severe", "mean"), flights=("Origin", "size"))
    by_day["storm"] = by_day.severe_share >= by_day.severe_share.quantile(0.75)
    by_day["peak"] = by_day.flights >= by_day.flights.quantile(0.75)
    return by_day


def scores(actual, chance):
    from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
    return {"auc": roc_auc_score(actual, chance), "accuracy": accuracy_score(actual, chance >= 0.5),
            "brier": brier_score_loss(actual, chance), "n": int(len(actual)), "delay_rate": float(actual.mean())}


def rerun_analysis():
    import lightgbm as lgb
    import mlflow
    from evidently import BinaryClassification, DataDefinition, Dataset, Report
    from evidently.presets import ClassificationPreset, DataDriftPreset
    from step4_delay_model import LIGHTGBM_SETTINGS, load_flights_that_arrived, prepare_model_input

    target = "Delay15"
    flights = load_flights_that_arrived()
    days = sort_days(flights)

    # 1) which days are clear / storm / peak; 70% of clear days (chosen at random) train the model
    random = np.random.default_rng(settings.SEED)
    clear_days = days.index[~days.storm].to_numpy()
    train_days = random.choice(clear_days, size=int(round(0.7 * len(clear_days))), replace=False)
    holdout_clear = np.setdiff1d(clear_days, train_days)
    storm_days = days.index[days.storm].to_numpy()
    peak_days = np.setdiff1d(days.index[days.peak].to_numpy(), train_days)   # only peak days not used in training

    # 2) train a comparison model on clear days only (same settings as Step 4, 200 trees)
    categories = {column: sorted(flights[column].dropna().unique()) for column in settings.TEXT_INPUTS}
    train = flights[flights.DayOfMonth.isin(train_days)]
    model = lgb.LGBMClassifier(**(LIGHTGBM_SETTINGS | {"n_estimators": 200}))
    model.fit(prepare_model_input(train, categories), train[target].astype(int))

    # 3) score each group of days
    results, scored = {}, {}
    for name, day_list in {"clear_holdout": holdout_clear, "storm": storm_days, "peak_unseen": peak_days}.items():
        part = flights[flights.DayOfMonth.isin(day_list)].copy()
        part["pred_proba"] = model.predict_proba(prepare_model_input(part, categories))[:, 1]
        results[name] = scores(part[target].astype(int).to_numpy(), part.pred_proba.to_numpy()) | {
            "days": sorted(int(d) for d in day_list)}
        scored[name] = part
    for name in ("storm", "peak_unseen"):
        results[f"auc_drop_{name}_vs_clear"] = results["clear_holdout"]["auc"] - results[name]["auc"]
        results[f"accuracy_drop_{name}_vs_clear"] = results["clear_holdout"]["accuracy"] - results[name]["accuracy"]

    # 4) Evidently report: clear days (reference) vs storm days (current)
    columns = settings.MODEL_INPUTS + [target, "pred_proba"]
    definition = DataDefinition(
        numerical_columns=settings.NUMBER_INPUTS + ["pred_proba"], categorical_columns=settings.TEXT_INPUTS,
        classification=[BinaryClassification(target=target, prediction_probas="pred_proba", pos_label=1)])
    reference = Dataset.from_pandas(scored["clear_holdout"][columns].assign(**{target: lambda x: x[target].astype(int)}),
                                    data_definition=definition)
    current = Dataset.from_pandas(scored["storm"][columns].assign(**{target: lambda x: x[target].astype(int)}),
                                  data_definition=definition)
    report = Report([DataDriftPreset(), ClassificationPreset()]).run(current_data=current, reference_data=reference)
    report.save_html(str(EVIDENTLY_REPORT))

    drift_scores = []
    for metric in report.dict()["metrics"]:
        name = metric.get("metric_name", "")
        if name.startswith("DriftedColumnsCount"):
            results["evidently_drifted_columns"] = metric["value"]
        elif name.startswith("ValueDrift") and isinstance(metric.get("value"), (int, float)):
            column = name.split("column=")[1].split(",")[0] if "column=" in name else name
            drift_scores.append({"column": column, "drift_score": float(metric["value"])})
    results["evidently_column_drift_scores"] = drift_scores
    results["day_classes"] = days.reset_index().to_dict(orient="records")

    # 5) save + MLflow
    with settings.start_mlflow_run("mlops_drift_clear_vs_storm"):
        mlflow.log_params({"storm_days": str(sorted(storm_days.tolist())), "train_clear_days": len(train_days)})
        mlflow.log_metrics({key: value for key, value in results.items() if isinstance(value, float)})
        mlflow.log_artifact(str(EVIDENTLY_REPORT))
    RESULTS_FILE.write_text(json.dumps(results, indent=2, default=float))


def main():
    if "--rerun" in sys.argv:
        print("Repeating the whole drift analysis (trains a comparison model, overwrites saved results) ...")
        rerun_analysis()
    results = json.loads(RESULTS_FILE.read_text())
    show_results(results)
    draw_chart(results)


if __name__ == "__main__":
    main()
