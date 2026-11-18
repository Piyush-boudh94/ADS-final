# ============================================================
# CHECK 1 - IS THE SSOT TABLE TRUSTWORTHY?
# WHAT : Automatic data-quality checks on data/ssot.parquet.
# WHY  : The course requires 100,000+ rows, 20+ variables and documented quality checks.
# RUN  : venv\Scripts\python -m pytest      (runs all checks in this folder)
# ============================================================
import pandas as pd
import pytest

import settings


@pytest.fixture(scope="module")
def ssot():
    return pd.read_parquet(settings.SSOT_FILE)


def test_size_meets_course_rules(ssot):
    assert len(ssot) >= 100_000          # course: at least 100,000 rows
    assert ssot.shape[1] >= 20           # course: at least 20 variables


def test_no_duplicate_flights(ssot):
    assert not ssot.duplicated(["FlightDate", "Reporting_Airline", "Flight_Number", "Origin", "CRSDepTime"]).any()


def test_only_our_10_hubs_and_no_empty_join_keys(ssot):
    assert set(ssot.Origin) <= set(settings.AIRPORTS)
    for key in ["Origin", "FlightDate", "CRSDep_UTC", "wx_hour"]:
        assert ssot[key].notna().all()


def test_weather_attached_to_almost_every_flight(ssot):
    assert ssot.tmpf.notna().mean() > 0.99


def test_cancelled_flights_are_kept_and_flagged(ssot):
    cancelled = ssot[ssot.is_cancelled == 1]
    assert len(cancelled) > 0 and cancelled.ArrDelay.isna().all()


def test_previous_flight_usually_landed_where_this_one_leaves(ssot):
    later_legs = ssot[ssot.Is_First_Leg == 0]
    assert later_legs.Rotation_Chain_OK.mean() > 0.95
