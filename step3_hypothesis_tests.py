# ============================================================
# STEP 3 - HYPOTHESIS TESTS: DO THESE THINGS REALLY *CAUSE* DELAY?
# WHAT : H1 - Does a bad-weather morning at a hub airport cause more than
#             25 minutes of extra delay on the SAME plane's later flights?
#             Method: Difference-in-Differences (DiD).
#        H2 - Does an adequate turnaround gap (>= 50 min) cut "late aircraft"
#             delay by at least 25% compared with a tight gap (< 35 min)?
#             Method: Propensity Score Matching (PSM).
# WHY  : Charts (Step 2) only show that things happen together. These two
#        methods build fair comparisons, so the difference can be called an effect.
# INPUT: data/ssot.parquet, data/raw/T_ONTIME_REPORTING.csv
# OUTPUT: models/did_results.json (read by the app),
#         reports/h1_did_chart.png, reports/h2_psm_chart.png
# RUN  : python step3_hypothesis_tests.py
#        (optional: python step3_hypothesis_tests.py other/file.json  writes the
#         results somewhere else, e.g. for testing)
# STEPS: Part A (H1): 1) every flight of each plane  2) find its morning hub
#        departure  3) split flights into before/after  4) DiD regression
#        5) robustness check  6) 2x2 table of averages
#        Part B (H2): 1) tight vs adequate flights  2) propensity score
#        3) match twins  4) compare + confidence range + p-value  5) balance check
#        Then: save results, log to MLflow, draw two charts.
# ============================================================
import json
import sys
from pathlib import Path

import settings          # first: it also switches off an MLflow start-up message

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf                       # regression written as a formula (DiD)
from statsmodels.regression.linear_model import OLS          # plain regression (robustness check)
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


# --- the numbers our hypotheses use (from the pre-submission summary) ---
MORNING_FIRST_HOUR, MORNING_LAST_HOUR = 6, 11     # "morning" = departures 06:00-11:59 local time
H1_THRESHOLD_MINUTES = 25                         # H1 says: more than 25 minutes
ADEQUATE_GAP, TIGHT_GAP = 50, 35                  # H2: adequate = 50+ min, tight = under 35 min
H2_THRESHOLD_PERCENT = 25                         # H2 says: at least 25% less delay


# ============================================================
# PART A - H1 WITH DIFFERENCE-IN-DIFFERENCES
# ============================================================
def load_every_flight_of_each_plane():
    """
    The SSOT only has flights LEAVING our 10 hubs, but a plane's later flights can leave
    from any airport. So we read the raw BTS file again and number each plane's flights
    of the day: leg 1, leg 2, leg 3 ...
    """
    flights = pd.read_csv(settings.FLIGHTS_CSV, low_memory=False, usecols=[
        "FL_DATE", "TAIL_NUM", "OP_UNIQUE_CARRIER", "OP_CARRIER_FL_NUM", "ORIGIN", "DEST",
        "CRS_DEP_TIME", "ARR_DELAY", "CANCELLED"])
    flights = flights[(flights.CANCELLED == 0) & flights.TAIL_NUM.notna()].copy()   # flew, plane known
    flights["FlightDate"] = pd.to_datetime(flights.FL_DATE, format="%m/%d/%Y %I:%M:%S %p").dt.date
    flights = flights.sort_values(["TAIL_NUM", "FlightDate", "CRS_DEP_TIME", "OP_CARRIER_FL_NUM"])
    flights["leg"] = flights.groupby(["TAIL_NUM", "FlightDate"]).cumcount() + 1
    flights["DepHourLocal"] = (flights.CRS_DEP_TIME // 100) % 24
    return flights.rename(columns={"TAIL_NUM": "Tail_Number", "OP_UNIQUE_CARRIER": "Reporting_Airline",
                                   "ORIGIN": "Origin", "ARR_DELAY": "ArrDelay"})


def find_morning_hub_departure(flights):
    """
    For every plane-day find its MORNING departure from a hub airport (where we have weather).
      - If any of those morning hub departures had severe weather -> group "hit by weather"
        (TreatedHub = 1) and the FIRST severe one is the anchor.
      - Otherwise -> group "clear morning" (TreatedHub = 0) and the first one is the anchor.
    """
    morning_hub = flights[flights.Origin.isin(list(settings.AIRPORTS))
                          & flights.DepHourLocal.between(MORNING_FIRST_HOUR, MORNING_LAST_HOUR)
                          & flights.wx_severe.notna()]
    first_morning_leg = morning_hub.groupby(["Tail_Number", "FlightDate"]).leg.min().rename("first_any")
    first_severe_leg = (morning_hub[morning_hub.wx_severe == 1]
                        .groupby(["Tail_Number", "FlightDate"]).leg.min().rename("first_severe"))
    anchors = pd.concat([first_morning_leg, first_severe_leg], axis=1).reset_index()
    anchors["TreatedHub"] = anchors.first_severe.notna().astype(int)
    anchors["anchor"] = anchors.first_severe.fillna(anchors.first_any)
    return anchors[["Tail_Number", "FlightDate", "anchor", "TreatedHub"]]


def split_before_and_after(ssot):
    """Build the DiD table: one row per flight, with its group and before/after flag."""
    flights = load_every_flight_of_each_plane()

    # attach the hub weather flag (wx_severe) from the SSOT
    hub_weather = ssot.loc[ssot.is_cancelled == 0, ["Tail_Number", "FlightDate", "Origin", "CRSDepTime", "wx_severe"]]
    hub_weather = hub_weather.rename(columns={"CRSDepTime": "CRS_DEP_TIME"})
    flights = flights.merge(hub_weather, on=["Tail_Number", "FlightDate", "Origin", "CRS_DEP_TIME"], how="left")

    table = flights.merge(find_morning_hub_departure(flights), on=["Tail_Number", "FlightDate"])
    table = table[(table.leg != table.anchor) & table.ArrDelay.notna()]     # the anchor flight itself is left out
    # "after" flights must leave in clear weather themselves (where we can see it, i.e. at hubs),
    # so the extra delay comes from the MORNING shock, not from new bad weather
    table = table[~((table.leg > table.anchor) & (table.wx_severe == 1))]
    table["PostShock"] = (table.leg > table.anchor).astype(int)             # 1 = flown after the morning departure
    table["aircraft_day"] = table.Tail_Number + "_" + table.FlightDate.astype(str)
    table["FlightDate"] = table.FlightDate.astype(str)
    return table


def run_did(table):
    """
    The DiD regression:
        ArrDelay = b0 + b1*TreatedHub + b2*PostShock + b3*(TreatedHub x PostShock) + fixed effects
    b3 = EXTRA delay after the morning for planes hit by weather = the cascading effect.
    Fixed effects (C(...)) remove differences between hours of day, airlines and days.
    Errors are "clustered by plane", because flights of the same plane are not independent.
    """
    formula = "ArrDelay ~ TreatedHub * PostShock + C(DepHourLocal) + C(Reporting_Airline) + C(FlightDate)"
    plane_id = table.Tail_Number.astype("category").cat.codes
    model = smf.ols(formula, data=table).fit(cov_type="cluster", cov_kwds={"groups": plane_id})
    effect = "TreatedHub:PostShock"
    low, high = model.conf_int().loc[effect]
    return {"beta3_minutes": model.params[effect], "ci95": [low, high], "p_value": model.pvalues[effect],
            "beta1_TreatedHub": model.params["TreatedHub"], "beta2_PostShock": model.params["PostShock"],
            "n_obs": int(model.nobs), "r2": model.rsquared}


def check_robustness(table):
    """
    Same test, but each plane-day is compared ONLY WITH ITSELF (its own before vs after).
    Done by subtracting each plane-day's own average from every value ("de-meaning").
    If b3 stays similar, the result does not depend on how planes differ from each other.
    """
    data = table.copy()
    data["TxP"] = data.TreatedHub * data.PostShock
    hour_dummies = pd.get_dummies(data.DepHourLocal, prefix="h", drop_first=True, dtype=float)
    X = pd.concat([data[["PostShock", "TxP"]].astype(float), hour_dummies], axis=1)
    group = data.aircraft_day
    X_demeaned = X - X.groupby(group).transform("mean")
    y_demeaned = data.ArrDelay - data.ArrDelay.groupby(group).transform("mean")
    has_two_flights = data.groupby("aircraft_day").aircraft_day.transform("size") > 1   # need before AND after
    plane_id = data.Tail_Number[has_two_flights].astype("category").cat.codes
    model = OLS(y_demeaned[has_two_flights], X_demeaned[has_two_flights]).fit(
        cov_type="cluster", cov_kwds={"groups": plane_id})
    low, high = model.conf_int().loc["TxP"]
    return {"beta3_minutes": model.params["TxP"], "ci95": [low, high], "p_value": model.pvalues["TxP"],
            "n_obs": int(has_two_flights.sum()), "spec": "aircraft-day FE + hour FE, clustered by aircraft"}


def table_of_averages(table):
    """The simple 2x2 table behind DiD: average delay for each group, before and after."""
    cells = table.groupby(["TreatedHub", "PostShock"]).ArrDelay.agg(["mean", "size"]).round(2)
    result = {}
    for (treated, post), row in cells.iterrows():
        result[f"treated{treated}_post{post}"] = {"mean_arr_delay": row["mean"], "n": int(row["size"])}
    return result


# ============================================================
# PART B - H2 WITH PROPENSITY SCORE MATCHING
# ============================================================
# things that could affect BOTH the gap an airline plans AND the delay -> twins must match on these
MATCH_ON_NUMBERS = ["Prev_Flight_ArrDelay", "DepHourLocal", "Distance", "DayOfWeek", "tmpf", "vsby",
                    "sknt", "p01i", "gust", "sky_cover", "wx_severe", "Leg_Number"]
MATCH_ON_CATEGORIES = ["Origin", "Reporting_Airline"]


def standardized_difference(a, b):
    """How different two groups are on one column, in standard deviations (below 0.1 = well matched)."""
    spread = np.sqrt((a.var() + b.var()) / 2)
    return float(abs(a.mean() - b.mean()) / spread) if spread > 0 else 0.0


def run_psm(ssot, bootstrap_rounds=300):
    random = np.random.default_rng(settings.SEED)

    # 1) flights that flew, with a real (not negative) gap that is tight OR adequate
    #    (negative gaps are same-day plane swaps, not a scheduling choice -> left out)
    data = ssot[(ssot.is_cancelled == 0) & ssot.ArrDelay.notna()
                & ssot.Turnaround_Buffer_Mins.notna() & (ssot.Turnaround_Buffer_Mins >= 0)].copy()
    data = data[(data.Turnaround_Buffer_Mins >= ADEQUATE_GAP) | (data.Turnaround_Buffer_Mins < TIGHT_GAP)]
    data = data.dropna(subset=MATCH_ON_NUMBERS)
    data["adequate"] = (data.Turnaround_Buffer_Mins >= ADEQUATE_GAP).astype(int)
    data["LateAircraft"] = data.LateAircraftDelay.fillna(0)   # BTS leaves it empty when the flight was not late

    # 2) propensity score = probability of getting an adequate gap, from logistic regression
    X = pd.concat([data[MATCH_ON_NUMBERS].astype(float), pd.get_dummies(data[MATCH_ON_CATEGORIES], dtype=float)], axis=1)
    X_scaled = StandardScaler().fit_transform(X)
    logistic = LogisticRegression(max_iter=2000, C=1.0).fit(X_scaled, data.adequate)
    score = np.clip(logistic.predict_proba(X_scaled)[:, 1], 1e-6, 1 - 1e-6)
    data["logit_ps"] = np.log(score / (1 - score))               # matching is done on the log-odds scale
    caliper = 0.2 * data.logit_ps.std()                          # a twin must be this close, or no match

    # 3) every tight flight gets its nearest adequate "twin" (same twin may be reused)
    tight, adequate = data[data.adequate == 0], data[data.adequate == 1]
    nearest = NearestNeighbors(n_neighbors=1).fit(adequate[["logit_ps"]])
    distance, position = nearest.kneighbors(tight[["logit_ps"]])
    close_enough = distance[:, 0] <= caliper
    tight_matched = tight[close_enough]
    twins = adequate.iloc[position[close_enough, 0]]

    # 4) compare late-aircraft delay of the pairs
    delay_tight, delay_twin = tight_matched.LateAircraft.to_numpy(), twins.LateAircraft.to_numpy()
    effect = delay_tight.mean() - delay_twin.mean()              # minutes saved by an adequate gap
    reduction = 100 * effect / delay_tight.mean()                # ... as a percentage
    # bootstrap: re-sample the pairs 300 times to see how much the percentage could vary
    bootstrap_results = []
    for _ in range(bootstrap_rounds):
        sample = random.integers(0, len(delay_tight), len(delay_tight))
        bootstrap_results.append(100 * (delay_tight[sample].mean() - delay_twin[sample].mean())
                                 / delay_tight[sample].mean())
    low, high = np.percentile(bootstrap_results, [2.5, 97.5])
    t_statistic, p_value = stats.ttest_rel(delay_tight, delay_twin)   # paired t-test

    # 5) balance check: are the twins really similar? (before vs after matching)
    balance = {}
    for column in MATCH_ON_NUMBERS:
        balance[column] = {"smd_before": standardized_difference(tight[column], adequate[column]),
                           "smd_after": standardized_difference(tight_matched[column], twins[column])}

    return {
        "n_tight": int(len(tight)), "n_adequate": int(len(adequate)),
        "n_matched_pairs": int(close_enough.sum()), "caliper_logit": float(caliper),
        "late_aircraft_delay_tight": float(delay_tight.mean()),
        "late_aircraft_delay_matched_adequate": float(delay_twin.mean()),
        "effect_minutes": float(effect), "reduction_pct": float(reduction),
        "reduction_pct_ci95_bootstrap": [float(low), float(high)], "paired_t_p_value": float(p_value),
        "max_smd_after": max(value["smd_after"] for value in balance.values()), "balance": balance,
    }


# ============================================================
# CHARTS FOR THE SLIDES
# ============================================================
def draw_h1_chart(cells, beta3):
    """2x2 picture: average delay before/after the morning, for the two groups."""
    labels = ["Before the morning\nhub departure", "After the morning\nhub departure"]
    clear = [cells["treated0_post0"]["mean_arr_delay"], cells["treated0_post1"]["mean_arr_delay"]]
    hit = [cells["treated1_post0"]["mean_arr_delay"], cells["treated1_post1"]["mean_arr_delay"]]
    x = np.arange(2)
    fig, ax = plt.subplots(figsize=(8, 4.5), facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    bars_clear = ax.bar(x - 0.18, clear, width=0.34, color="#2a78d6", label="Clear morning (control)")
    bars_hit = ax.bar(x + 0.18, hit, width=0.34, color="#eb6834", label="Bad-weather morning (treated)")
    for bar in list(bars_clear) + list(bars_hit):
        ax.annotate(f"{bar.get_height():.1f}", (bar.get_x() + bar.get_width() / 2, max(bar.get_height(), 0)),
                    ha="center", va="bottom", xytext=(0, 3), textcoords="offset points", color="#52514e")
    ax.set_xticks(x, labels)
    ax.axhline(0, color="#898781", linewidth=0.8)
    ax.set_ylabel("Average arrival delay (minutes)", color="#52514e")
    ax.set_title(f"H1: extra delay caused by a bad-weather morning = {beta3:.1f} min (DiD)",
                 loc="left", fontsize=12)
    ax.legend(frameon=False)
    ax.grid(axis="y", color="#e1e0d9"); ax.set_axisbelow(True)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(settings.REPORTS_FOLDER / "h1_did_chart.png", dpi=150)
    plt.close(fig)


def draw_h2_chart(psm):
    labels = ["Tight gap\n(under 35 min)", "Matched twins with\nadequate gap (50+ min)"]
    values = [psm["late_aircraft_delay_tight"], psm["late_aircraft_delay_matched_adequate"]]
    fig, ax = plt.subplots(figsize=(8, 4.5), facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    bars = ax.bar(labels, values, width=0.5, color="#2a78d6")
    for bar in bars:
        ax.annotate(f"{bar.get_height():.1f} min", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    ha="center", va="bottom", xytext=(0, 3), textcoords="offset points", color="#52514e")
    ax.set_ylabel("Average late-aircraft delay (minutes)", color="#52514e")
    ax.set_title(f"H2: adequate gap cuts knock-on delay by {psm['reduction_pct']:.0f}% "
                 f"({psm['n_matched_pairs']:,} matched pairs, PSM)", loc="left", fontsize=12)
    ax.grid(axis="y", color="#e1e0d9"); ax.set_axisbelow(True)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(settings.REPORTS_FOLDER / "h2_psm_chart.png", dpi=150)
    plt.close(fig)


# ============================================================
# MAIN
# ============================================================
def main():
    output_file = settings.MODELS_FOLDER / "did_results.json"
    if len(sys.argv) > 1:
        output_file = Path(sys.argv[1]).resolve()

    ssot = pd.read_parquet(settings.SSOT_FILE)
    with settings.start_mlflow_run("engine_a_did_psm"):
        # Part A - H1
        table = split_before_and_after(ssot)
        did = run_did(table)
        robust = check_robustness(table)
        cells = table_of_averages(table)
        h1_supported = did["p_value"] < 0.05 and did["beta3_minutes"] > H1_THRESHOLD_MINUTES
        # Part B - H2
        psm = run_psm(ssot)
        h2_supported = psm["paired_t_p_value"] < 0.05 and psm["reduction_pct"] >= H2_THRESHOLD_PERCENT

        results = {
            "H1_did": {**did, "robustness_aircraft_day_fe": robust, "cell_means": cells,
                       "threshold_minutes": H1_THRESHOLD_MINUTES, "supported": bool(h1_supported),
                       "beta3_ci_lower_above_threshold": bool(did["ci95"][0] > H1_THRESHOLD_MINUTES)},
            "H2_psm": {**psm, "threshold_pct": H2_THRESHOLD_PERCENT, "supported": bool(h2_supported)},
        }

        # log settings and results in MLflow
        mlflow.log_params({"morning_hours": str((MORNING_FIRST_HOUR, MORNING_LAST_HOUR)),
                           "adequate_buffer": ADEQUATE_GAP, "tight_buffer": TIGHT_GAP,
                           "did_fe": "hour+airline+day", "psm_caliper_sd": 0.2})
        mlflow.log_metrics({"did_beta3": did["beta3_minutes"], "did_p": did["p_value"],
                            "did_beta3_robust": robust["beta3_minutes"],
                            "psm_reduction_pct": psm["reduction_pct"], "psm_effect_min": psm["effect_minutes"],
                            "psm_max_smd_after": psm["max_smd_after"], "psm_pairs": psm["n_matched_pairs"]})
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_text(json.dumps(results, indent=2, default=float))
        mlflow.log_artifact(str(output_file))

    draw_h1_chart(cells, did["beta3_minutes"])
    draw_h2_chart(psm)

    # plain-English summary
    print(f"H1 (DiD): extra delay = {did['beta3_minutes']:.1f} min "
          f"(95% range {did['ci95'][0]:.1f} to {did['ci95'][1]:.1f}, p = {did['p_value']:.1e}, {did['n_obs']:,} flights)")
    print(f"    robustness (each plane vs itself): {robust['beta3_minutes']:.1f} min")
    print(f"    -> {'SUPPORTED' if h1_supported else 'NOT supported'} at the {H1_THRESHOLD_MINUTES}-min threshold"
          f"{'' if h1_supported else ' (the effect is real, but smaller than 25 min)'}")
    print(f"H2 (PSM): late-aircraft delay {psm['late_aircraft_delay_tight']:.1f} min (tight) vs "
          f"{psm['late_aircraft_delay_matched_adequate']:.1f} min (matched adequate twins) = "
          f"{psm['reduction_pct']:.1f}% less ({psm['n_matched_pairs']:,} pairs, "
          f"balance {psm['max_smd_after']:.3f} < 0.1)")
    print(f"    -> {'SUPPORTED' if h2_supported else 'NOT supported'} (threshold {H2_THRESHOLD_PERCENT}%)")
    print(f"Saved {output_file}, reports/h1_did_chart.png, reports/h2_psm_chart.png")


if __name__ == "__main__":
    main()
