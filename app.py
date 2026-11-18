# ============================================================
# APP - FLIGHT DELAY CHECKER (the demo website, built with Streamlit)
# WHAT : A web page where anyone can pick a real flight from July 2026 and see:
#          1) a traffic light: how likely the flight is to be late
#          2) the top reasons, in plain sentences (from SHAP)
#          3) weather or airline? (from our DiD / PSM findings)
#          4) "what if ..." sliders that change the prediction live
#          5) what really happened to that flight
#        plus two more tabs: "What we found" (results for examiners)
#        and "About the data".
# WHY  : The stakeholders (operations director, claims manager) are not data
#        scientists - they need answers in plain words, not code or log-odds.
# INPUT: data/ssot.parquet, models/lgbm.pkl, models/explainer.pkl,
#        models/did_results.json, models/risk_results.json, models/drift_results.json,
#        charts in reports/
# RUN  : double-click START_DEMO.bat
#        (or: venv\Scripts\python -m streamlit run app.py)
# NOTE : The app NEVER trains anything. It only loads the saved model and results.
# PARTS: 1) names for codes  2) load data + model (once)  3) helper functions
#        4) tab "Check a flight"  5) tab "What we found"  6) tab "About the data"
# ============================================================
import datetime as dt
import json

import pandas as pd
import streamlit as st

import settings
from step4_delay_model import PLAIN_NAMES, load_saved_model, predict_flight

# ------------------------------------------------------------
# 1. NAMES FOR CODES (so nobody has to know "ORD" or "DL")
# ------------------------------------------------------------
AIRPORT_NAMES = {"ATL": "Atlanta", "BOS": "Boston", "CLT": "Charlotte", "DEN": "Denver",
                 "DFW": "Dallas/Fort Worth", "EWR": "Newark", "JFK": "New York JFK",
                 "LAX": "Los Angeles", "MIA": "Miami", "ORD": "Chicago O'Hare"}
AIRLINE_NAMES = {"AA": "American Airlines", "AS": "Alaska Airlines", "B6": "JetBlue", "DL": "Delta",
                 "F9": "Frontier", "G4": "Allegiant", "MQ": "Envoy Air (American Eagle)",
                 "OH": "PSA Airlines (American Eagle)", "OO": "SkyWest", "UA": "United",
                 "WN": "Southwest", "YX": "Republic Airways"}
DAY_NAMES = {1: "Monday", 2: "Tuesday", 3: "Wednesday", 4: "Thursday", 5: "Friday", 6: "Saturday", 7: "Sunday"}

# five flights from the test week that show different situations (one click each)
EXAMPLE_FLIGHTS = {
    "Bad-weather morning": ("2026-07-25", "MIA", "AA", 3310),
    "Tight turnaround": ("2026-07-25", "ATL", "DL", 1017),
    "Very late (3 h+)": ("2026-07-25", "ATL", "DL", 2035),
    "On time, first flight": ("2026-07-25", "JFK", "AA", 2643),
    "West coast (LAX)": ("2026-07-25", "LAX", "DL", 420),
}


# ------------------------------------------------------------
# 2. LOAD DATA AND MODEL - only once, then kept in memory (cache)
# ------------------------------------------------------------
@st.cache_data(show_spinner="Loading July 2026 flights ...")
def load_flights():
    flights = pd.read_parquet(settings.SSOT_FILE)
    flights["FlightDate"] = pd.to_datetime(flights.FlightDate).dt.date
    return flights


@st.cache_resource(show_spinner="Loading the delay model ...")
def load_model():
    return load_saved_model()


@st.cache_data
def load_results(name):
    return json.loads((settings.MODELS_FOLDER / f"{name}.json").read_text())


# ------------------------------------------------------------
# 3. HELPER FUNCTIONS (no Streamlit inside -> easy to test)
# ------------------------------------------------------------
def flights_leaving(flights, date, airport, airline):
    """Flights of one airline leaving one hub on one day (not cancelled), sorted by departure time."""
    chosen = flights[(flights.FlightDate == date) & (flights.Origin == airport)
                     & (flights.Reporting_Airline == airline) & (flights.is_cancelled == 0)]
    return chosen.sort_values("CRSDepTime")


def find_flight(flights, date, airport, airline, number):
    """The SSOT row of one flight (or None if it does not exist)."""
    match = flights[(flights.FlightDate == date) & (flights.Reporting_Airline == airline)
                    & (flights.Flight_Number == number) & (flights.Origin == airport)]
    return None if match.empty else match.iloc[0]


def clock(hhmm):
    """1342 -> '13:42'"""
    hhmm = int(hhmm)
    return f"{hhmm // 100 % 24:02d}:{hhmm % 100:02d}"


def weather_or_airline(flights, flight, did_results):
    """
    Uses our two hypothesis results for THIS flight:
      - H1: did this plane leave a hub in severe weather earlier this morning?
      - H2: how much ground time does this flight have?
    """
    same_plane_earlier = flights[(flights.Tail_Number == flight["Tail_Number"])
                                 & (flights.FlightDate == flight["FlightDate"])
                                 & (flights.Leg_Number < flight["Leg_Number"])]
    morning_storm = same_plane_earlier[same_plane_earlier.DepHourLocal.between(6, 11)
                                       & (same_plane_earlier.wx_severe == 1)]
    gap = flight["Turnaround_Buffer_Mins"]
    if pd.isna(gap):
        gap_class = None
    elif gap < 35:
        gap_class = "tight (<35)"
    elif gap >= 50:
        gap_class = "adequate (>=50)"
    else:
        gap_class = "medium (35-49)"
    storm_leg = None
    if len(morning_storm):
        storm_leg = f"{morning_storm.iloc[0].Origin} at {clock(morning_storm.iloc[0].CRSDepTime)}"
    return {"weather_shock_earlier": len(morning_storm) > 0, "shock_leg": storm_leg, "gap_class": gap_class,
            "h1_minutes": did_results["H1_did"]["beta3_minutes"],
            "h2_reduction_pct": did_results["H2_psm"]["reduction_pct"]}


def reason_in_words(feature, value, shap_value):
    """Turn one SHAP reason into a plain sentence with an up/down arrow."""
    arrow = "⬆ raises the risk" if shap_value > 0 else "⬇ lowers the risk"
    if value is None:
        if feature in ("Prev_Flight_ArrDelay", "Turnaround_Buffer_Mins"):
            return f"First flight of the plane's day - no incoming plane to wait for ({arrow})"
        return f"{PLAIN_NAMES.get(feature, feature)}: not available ({arrow})"
    if feature == "Prev_Flight_ArrDelay":
        if value > 0:
            text = f"The incoming plane landed {value:.0f} min late"
        elif value == 0:
            text = "The incoming plane landed exactly on time"
        else:
            text = f"The incoming plane landed {abs(value):.0f} min early"
    elif feature == "Turnaround_Buffer_Mins":
        text = f"{value:.0f} min planned between landing and next take-off"
    elif feature == "DepHourLocal":
        text = f"Departs between {value:.0f}:00 and {value + 1:.0f}:00 local time"
    elif feature == "Dest":
        text = f"Flying to {AIRPORT_NAMES.get(value, value)} ({value})"
    elif feature == "Origin":
        text = f"Leaving from {AIRPORT_NAMES.get(value, value)}"
    elif feature == "Reporting_Airline":
        text = f"Airline: {AIRLINE_NAMES.get(value, value)}"
    elif feature == "DayOfWeek":
        text = f"Day: {DAY_NAMES.get(int(value), value)}"
    elif feature == "wx_severe":
        text = "Severe weather at departure" if value == 1 else "No severe weather at departure"
    elif feature == "vsby":
        text = f"Visibility {value:.0f} miles"
    elif feature == "tmpf":
        text = f"Temperature {value:.0f} °F"
    elif feature == "relh":
        text = f"Humidity {value:.0f}%"
    elif feature == "gust":
        text = f"Wind gusts {value:.0f} knots"
    elif feature == "p01i":
        text = f"Rain {value:.2f} inch in the last hour"
    elif feature == "Leg_Number":
        text = f"This is the plane's flight no. {value:.0f} today"
    else:
        text = f"{PLAIN_NAMES.get(feature, feature)}: {value:g}" if isinstance(value, float) else \
               f"{PLAIN_NAMES.get(feature, feature)}: {value}"
    return f"{text} ({arrow})"


# ------------------------------------------------------------
# 4. TAB "CHECK A FLIGHT"
# ------------------------------------------------------------
def pick_example(name):
    """Button click: fill the pickers with an example flight."""
    date, airport, airline, number = EXAMPLE_FLIGHTS[name]
    st.session_state["date"] = dt.date.fromisoformat(date)
    st.session_state["airport"] = airport
    st.session_state["airline"] = airline
    st.session_state["wanted_number"] = number


def show_traffic_light(chance):
    """Under 30% green, 30-60% amber, 60%+ red. (30% is about the normal late rate and the model's alarm level.)"""
    if chance < 0.30:
        st.success(f"### 🟢 Likely on time  -  {chance:.0%} chance of being more than 15 min late")
    elif chance < 0.60:
        st.warning(f"### 🟡 Some risk of delay  -  {chance:.0%} chance of being more than 15 min late")
    else:
        st.error(f"### 🔴 Likely delayed  -  {chance:.0%} chance of being more than 15 min late")


def tab_check_a_flight(flights, model, explainers, did_results):
    st.write("Pick a flight below, or try one of these examples:")
    columns = st.columns(len(EXAMPLE_FLIGHTS))
    for column, name in zip(columns, EXAMPLE_FLIGHTS):
        column.button(name, on_click=pick_example, args=(name,), use_container_width=True)

    # --- the four pickers ---
    a, b, c, d = st.columns(4)
    if "date" not in st.session_state:
        st.session_state["date"] = dt.date(2026, 7, 25)       # start on the test week
    date = a.date_input("Date (July 2026)", min_value=dt.date(2026, 7, 1),
                        max_value=dt.date(2026, 7, 31), key="date")
    airport = b.selectbox("Leaving from", list(AIRPORT_NAMES), key="airport",
                          format_func=lambda code: f"{AIRPORT_NAMES[code]} ({code})")
    airlines_today = sorted(flights[(flights.FlightDate == date) & (flights.Origin == airport)].Reporting_Airline.unique())
    if st.session_state.get("airline") not in airlines_today:
        st.session_state["airline"] = "AA" if "AA" in airlines_today else airlines_today[0]
    airline = c.selectbox("Airline", airlines_today, key="airline",
                          format_func=lambda code: AIRLINE_NAMES.get(code, code))
    options = flights_leaving(flights, date, airport, airline)
    wanted = st.session_state.pop("wanted_number", None)            # set by an example button
    if wanted is not None and wanted in options.Flight_Number.values:
        st.session_state["flight_row"] = options.index[options.Flight_Number == wanted][0]
    if st.session_state.get("flight_row") not in options.index:
        st.session_state["flight_row"] = options.index[0]
    row_id = d.selectbox("Flight", list(options.index), key="flight_row",
                         format_func=lambda i: f"{airline}{options.loc[i, 'Flight_Number']} to "
                                               f"{options.loc[i, 'Dest']} at {clock(options.loc[i, 'CRSDepTime'])}")
    flight = flights.loc[row_id].to_dict()

    st.subheader(f"{AIRLINE_NAMES.get(airline, airline)} {airline}{flight['Flight_Number']}:  "
                 f"{AIRPORT_NAMES[airport]} → {flight['Dest']},  {date:%A %d %B}, departs {clock(flight['CRSDepTime'])}")

    # --- prediction + traffic light ---
    answer = predict_flight(flight, model, explainers)
    left, right = st.columns([3, 2])
    with left:
        show_traffic_light(answer["Delay15"]["risk"])
        st.write(f"Chance of a **3-hour+ delay** (the level where passengers can claim compensation): "
                 f"**{answer['Delay180']['risk']:.0%}**")
        st.markdown("#### Why? The top 3 reasons")
        for reason in answer["Delay15"]["reasons"][:3]:
            st.write("- " + reason_in_words(reason["feature"], reason["value"], reason["shap"]))
        with st.expander("Show all 6 reasons (with SHAP numbers)"):
            st.caption("SHAP shows how much each fact pushed the prediction up (+) or down (-), in log-odds.")
            st.table(pd.DataFrame([{"fact": reason_in_words(r["feature"], r["value"], r["shap"]),
                                    "SHAP push": round(r["shap"], 3)} for r in answer["Delay15"]["reasons"]]))
    with right:
        st.markdown("#### What really happened")
        actual = flight["ArrDelay"]
        if pd.isna(actual):
            st.info("This flight was diverted - no arrival time.")
        elif actual > 15:
            st.info(f"The flight arrived **{actual:.0f} min late**.")
        else:
            st.info(f"The flight arrived **on time** ({actual:+.0f} min).")
        st.caption("July 25-31 were never shown to the model, so these flights are a fair test.")

    # --- weather or airline? ---
    st.markdown("#### Weather or airline? (from our cause-and-effect tests)")
    verdict = weather_or_airline(flights, flight, did_results)
    w, g = st.columns(2)
    if verdict["weather_shock_earlier"]:
        w.warning(f"☁ This plane left **{verdict['shock_leg']}** in severe weather this morning. "
                  f"Our DiD test found a bad-weather morning adds about **{verdict['h1_minutes']:.0f} min** "
                  f"to the plane's later flights - part of a delay here is likely **weather-caused**.")
    else:
        w.info("☀ No bad-weather morning earlier in this plane's day. If this flight is late, the cause is "
               "more likely the **airline's operations** (late incoming plane, tight schedule).")
    if verdict["gap_class"] is None:
        g.info("This is the plane's first flight of the day - no incoming plane to wait for.")
    elif verdict["gap_class"].startswith("tight"):
        g.warning(f"⏱ Only **{flight['Turnaround_Buffer_Mins']:.0f} min** between landing and take-off (tight). "
                  f"Our PSM test: 50+ minute gaps have **{verdict['h2_reduction_pct']:.0f}% less** knock-on delay.")
    else:
        g.success(f"⏱ **{flight['Turnaround_Buffer_Mins']:.0f} min** between landing and take-off "
                  f"({verdict['gap_class'].split(' ')[0]}).")

    # --- what if ... ---
    st.markdown("#### Try \"what if ...\"")
    first_flight = pd.isna(flight["Prev_Flight_ArrDelay"])
    s1, s2, s3, s4 = st.columns(4)
    changed = dict(flight)
    if first_flight:
        s1.caption("First flight of the day: no incoming plane.")
    else:
        changed["Prev_Flight_ArrDelay"] = s1.slider("Incoming plane late by (min)", -30, 300,
                                                    int(flight["Prev_Flight_ArrDelay"]), 5)
    if not pd.isna(flight["Turnaround_Buffer_Mins"]):
        changed["Turnaround_Buffer_Mins"] = s2.slider("Minutes between flights", 0, 240,
                                                      int(max(0, flight["Turnaround_Buffer_Mins"])), 5)
        changed["Negative_Sched_Buffer"] = int(changed["Turnaround_Buffer_Mins"] < 0)
    changed["vsby"] = s3.slider("Visibility (miles)", 0.0, 10.0,
                                float(flight["vsby"]) if not pd.isna(flight["vsby"]) else 10.0, 0.5)
    changed["gust"] = s4.slider("Wind gusts (knots)", 0, 60, int(flight["gust"]) if not pd.isna(flight["gust"]) else 0, 1)
    new_chance = predict_flight(changed, model, explainers)["Delay15"]["risk"]
    old_chance = answer["Delay15"]["risk"]
    st.metric("Chance of being more than 15 min late with these changes", f"{new_chance:.0%}",
              delta=f"{100 * (new_chance - old_chance):+.0f} points", delta_color="inverse")


# ------------------------------------------------------------
# 5. TAB "WHAT WE FOUND" (for examiners)
# ------------------------------------------------------------
def tab_what_we_found(did_results):
    h1, h2 = did_results["H1_did"], did_results["H2_psm"]
    st.markdown("#### Our two hypotheses")
    st.table(pd.DataFrame([
        {"hypothesis": "H1: a bad-weather morning at a hub adds MORE THAN 25 min to the same plane's later flights",
         "method": "Difference-in-Differences",
         "result": f"{h1['beta3_minutes']:.1f} min (95% range {h1['ci95'][0]:.1f}-{h1['ci95'][1]:.1f}), p = {h1['p_value']:.0e}",
         "verdict": "Not supported at 25 min - the effect is real but smaller"},
        {"hypothesis": "H2: a 50+ min turnaround cuts late-aircraft delay by AT LEAST 25% vs under 35 min",
         "method": "Propensity Score Matching",
         "result": f"{h2['reduction_pct']:.1f}% less (95% range {h2['reduction_pct_ci95_bootstrap'][0]:.0f}-"
                   f"{h2['reduction_pct_ci95_bootstrap'][1]:.0f}%), {h2['n_matched_pairs']:,} matched pairs",
         "verdict": "Supported"},
    ]))
    a, b = st.columns(2)
    a.image(str(settings.REPORTS_FOLDER / "h1_did_chart.png"))
    b.image(str(settings.REPORTS_FOLDER / "h2_psm_chart.png"))

    st.markdown("#### How good is the delay model? (tested on July 25-31, never seen in training)")
    risk = load_results("risk_results")
    st.table(pd.DataFrame([
        {"prediction": name, "AUC (0.5 = coin toss, 1 = perfect)": round(risk[target]["metrics"]["auc"], 3),
         "accuracy": f"{risk[target]['metrics']['accuracy@0.5']:.1%}",
         "calibration error (0 = honest %)": round(risk[target]["metrics"]["ece_calibrated"], 4)}
        for name, target in [("more than 15 min late", "Delay15"), ("more than 3 h late", "Delay180")]]))
    st.image(str(settings.REPORTS_FOLDER / "shap_top_reasons.png"))

    st.markdown("#### RQ2: does the model get worse on storm or busy days?")
    drift = load_results("drift_results")
    st.table(pd.DataFrame([{"days": label, "AUC": round(drift[key]["auc"], 3),
                            "accuracy": f"{drift[key]['accuracy']:.1%}", "flights": f"{drift[key]['n']:,}"}
                           for key, label in [("clear_holdout", "Clear days"), ("storm", "Storm days"),
                                              ("peak_unseen", "Peak-traffic days")]]))
    st.write(f"AUC drops by only **{drift['auc_drop_storm_vs_clear']:.3f}** on storm days. "
             f"Evidently found {drift['evidently_drifted_columns']['count']:.0f} input columns that change on storm days, "
             "but the model stays reliable.")
    report = settings.REPORTS_FOLDER / "drift_clear_vs_storm.html"
    st.download_button("Download the Evidently drift report (HTML)", report.read_bytes(),
                       file_name=report.name, mime="text/html")


# ------------------------------------------------------------
# 6. TAB "ABOUT THE DATA"
# ------------------------------------------------------------
def tab_about_the_data():
    st.markdown("""
**Sources (official, not Kaggle):**
- US Bureau of Transportation Statistics (BTS) - On-Time Performance, July 2026 (631,970 flights)
- Iowa Environmental Mesonet (IEM) - ASOS airport weather, July 2026 (7,409 hourly reports, 10 hub airports)

**Joined with PySpark** on *departure airport + departure hour (UTC)* into one table: one row per flight
leaving one of the 10 hubs.
""")
    st.table(pd.read_csv(settings.REPORTS_FOLDER / "eda" / "data_quality.csv"))
    st.markdown("#### What the data shows (association only - cause is tested with DiD and PSM)")
    charts = sorted((settings.REPORTS_FOLDER / "eda").glob("chart*.png"))
    for left, right in zip(charts[0::2], charts[1::2]):
        a, b = st.columns(2)
        a.image(str(left))
        b.image(str(right))
    st.markdown("""
**Limits of this prototype**
- It replays real flights from July 2026 - it is not connected to live flights.
- Weather is only known at the 10 hub airports, on the ground (not in the air).
- It assumes the plane listed for a flight is the plane that flew it.
""")


# ------------------------------------------------------------
# THE PAGE
# ------------------------------------------------------------
def main():
    st.set_page_config(page_title="Flight Delay Checker", page_icon="✈", layout="wide")
    st.title("✈ Flight Delay Checker")
    st.caption("Group 10 · Advanced Data Science · real US flights and airport weather, July 2026, 10 hub airports")
    flights = load_flights()
    model, explainers = load_model()
    did_results = load_results("did_results")

    tab1, tab2, tab3 = st.tabs(["Check a flight", "What we found", "About the data"])
    with tab1:
        tab_check_a_flight(flights, model, explainers, did_results)
    with tab2:
        tab_what_we_found(did_results)
    with tab3:
        tab_about_the_data()


if __name__ == "__main__":      # "streamlit run app.py" runs this; "import app" (tests) does not
    main()
