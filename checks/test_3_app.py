# ============================================================
# CHECK 3 - DOES THE APP GIVE THE EXPECTED ANSWERS?
# WHAT : Runs the app's functions on the 5 example flights (all from the unseen
#        test week) and compares with the answers recorded for the original prototype.
# RUN  : venv\Scripts\python -m pytest
# ============================================================
import datetime as dt
import json

import pandas as pd
import pytest

import app
import settings

# example name -> (chance > 15 min, chance > 3 h, biggest reason, weather shock earlier?, gap class)
EXPECTED = {
    "Bad-weather morning": (0.216, 0.021, "Prev_Flight_ArrDelay", True, "adequate (>=50)"),
    "Tight turnaround": (0.997, 0.021, "Turnaround_Buffer_Mins", False, "tight (<35)"),
    "Very late (3 h+)": (0.809, 0.063, "Prev_Flight_ArrDelay", False, "adequate (>=50)"),
    "On time, first flight": (0.069, 0.015, "DepHourLocal", False, None),
    "West coast (LAX)": (0.271, 0.007, "DepHourLocal", False, "adequate (>=50)"),
}


@pytest.fixture(scope="module")
def setup():
    flights = pd.read_parquet(settings.SSOT_FILE)
    flights["FlightDate"] = pd.to_datetime(flights.FlightDate).dt.date
    model, explainers = app.load_saved_model()
    did = json.loads((settings.MODELS_FOLDER / "did_results.json").read_text())
    return flights, model, explainers, did


@pytest.mark.parametrize("name", list(EXPECTED))
def test_example_flight(setup, name):
    flights, model, explainers, did = setup
    date, airport, airline, number = app.EXAMPLE_FLIGHTS[name]
    flight = app.find_flight(flights, dt.date.fromisoformat(date), airport, airline, number).to_dict()
    answer = app.predict_flight(flight, model, explainers)
    verdict = app.weather_or_airline(flights, flight, did)
    got = (round(answer["Delay15"]["risk"], 3), round(answer["Delay180"]["risk"], 3),
           answer["Delay15"]["reasons"][0]["feature"], verdict["weather_shock_earlier"], verdict["gap_class"])
    assert got == EXPECTED[name]


def test_what_if_a_later_incoming_plane_raises_the_risk(setup):
    flights, model, explainers, did = setup
    date, airport, airline, number = app.EXAMPLE_FLIGHTS["West coast (LAX)"]
    flight = app.find_flight(flights, dt.date.fromisoformat(date), airport, airline, number).to_dict()
    later = dict(flight, Prev_Flight_ArrDelay=120)
    assert app.predict_flight(later, model, explainers)["Delay15"]["risk"] > \
           app.predict_flight(flight, model, explainers)["Delay15"]["risk"]
