# ============================================================
# SETTINGS - one place for every setting the project uses
# WHAT : File locations, the 10 airports, weather columns,
#        the delay model's input columns, the date split,
#        and a small helper to log experiments in MLflow.
# WHY  : If a value is written once here, every script uses
#        the same value - no copy-paste mistakes.
# INPUT: nothing (other scripts import this file)
# RUN  : not run directly; used as  "import settings"
# ============================================================
import os
from pathlib import Path

# ------------------------------------------------------------
# 1. FILE LOCATIONS
# ------------------------------------------------------------
PROJECT_FOLDER = Path(__file__).resolve().parent   # the folder this file is in

FLIGHTS_CSV = PROJECT_FOLDER / "data" / "raw" / "T_ONTIME_REPORTING.csv"   # BTS flights, July 2026
WEATHER_CSV = PROJECT_FOLDER / "data" / "raw" / "asos.csv"                 # ASOS airport weather, July 2026
SSOT_FILE = PROJECT_FOLDER / "data" / "ssot.parquet"   # the joined "single source of truth" table
MODELS_FOLDER = PROJECT_FOLDER / "models"              # saved models and result files
REPORTS_FOLDER = PROJECT_FOLDER / "reports"            # charts and HTML reports

# ------------------------------------------------------------
# 2. THE 10 HUB AIRPORTS AND THEIR TIME ZONES
# Flight times (BTS) are in LOCAL airport time, weather times (ASOS)
# are in UTC. The time zone lets us convert one into the other.
# ------------------------------------------------------------
AIRPORTS = {
    "ATL": "America/New_York",      # Atlanta
    "BOS": "America/New_York",      # Boston
    "CLT": "America/New_York",      # Charlotte
    "DEN": "America/Denver",        # Denver
    "DFW": "America/Chicago",       # Dallas/Fort Worth
    "EWR": "America/New_York",      # Newark
    "JFK": "America/New_York",      # New York JFK
    "LAX": "America/Los_Angeles",   # Los Angeles
    "MIA": "America/New_York",      # Miami
    "ORD": "America/Chicago",       # Chicago O'Hare
}

# ------------------------------------------------------------
# 3. WEATHER COLUMNS WE USE FROM THE ASOS FILE
# tmpf = temperature (F)      dwpf = dew point (F)    relh = humidity (%)
# drct = wind direction (deg) sknt = wind speed (kt)  p01i = rain in last hour (inch)
# alti = air pressure         vsby = visibility (mi)  gust = wind gust (kt)
# skyc1 = cloud cover code
# ------------------------------------------------------------
WEATHER_COLUMNS = ["tmpf", "dwpf", "relh", "drct", "sknt", "p01i", "alti", "vsby", "gust", "skyc1"]

# A missing weather reading is filled with the last known reading,
# but only if that reading is at most 3 hours old.
MAX_HOURS_TO_FILL_WEATHER = 3

# ------------------------------------------------------------
# 4. INPUTS OF THE DELAY MODEL (all known BEFORE the flight leaves)
# ------------------------------------------------------------
TEXT_INPUTS = ["Origin", "Dest", "Reporting_Airline"]    # airport codes and airline code

NUMBER_INPUTS = [
    # schedule and route
    "DepHourLocal", "DayOfWeek", "Distance", "CRSElapsedTime",
    # the aircraft's day (from its earlier flights)
    "Leg_Number", "Is_First_Leg", "Prev_Flight_ArrDelay", "Turnaround_Buffer_Mins",
    "Negative_Sched_Buffer", "Rotation_Chain_OK", "Dest_Is_Hub",
    # weather at the departure airport in the departure hour
    "tmpf", "dwpf", "relh", "drct", "sknt", "p01i", "alti", "vsby", "gust", "sky_cover",
    "wx_severe",
]

MODEL_INPUTS = TEXT_INPUTS + NUMBER_INPUTS   # 25 inputs in total

# Columns that are only known AFTER the flight - the model must never see them,
# otherwise it would "cheat" (this mistake is called data leakage).
FORBIDDEN_INPUTS = [
    "ArrDelay", "DepDelay", "TaxiOut", "TaxiIn", "WheelsOff", "WheelsOn", "ArrTime", "DepTime",
    "ActualElapsedTime", "AirTime", "CarrierDelay", "WeatherDelay", "NASDelay",
    "SecurityDelay", "LateAircraftDelay", "DepDel15", "ArrDel15", "Delay15", "Delay180",
]

# What the model predicts:
#   Delay15  = 1 if the flight arrives more than 15 minutes late
#   Delay180 = 1 if it arrives more than 3 hours late (passenger compensation level)
TARGETS = ["Delay15", "Delay180"]

# ------------------------------------------------------------
# 5. HOW JULY IS SPLIT (by date, so the model is always tested on the future)
#   July 1-21  -> train the model
#   July 22-24 -> calibrate it (make "70%" really mean about 70%)
#   July 25-31 -> test it on days it has never seen
# ------------------------------------------------------------
LAST_TRAIN_DAY = 21
LAST_CALIBRATION_DAY = 24

# ------------------------------------------------------------
# 6. RANDOM SEED - makes every random step give the same result each run
# ------------------------------------------------------------
SEED = 42

# ------------------------------------------------------------
# 7. MLFLOW (experiment log). Every training run is written to mlflow.db.
# To look at it:  mlflow ui --backend-store-uri sqlite:///mlflow.db
# ------------------------------------------------------------
MLFLOW_DATABASE = "sqlite:///" + (PROJECT_FOLDER / "mlflow.db").as_posix()
MLFLOW_EXPERIMENT_NAME = "flight-delay-prototype"
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")   # hides a startup message


def start_mlflow_run(run_name):
    """Open a new entry in the MLflow experiment log."""
    import mlflow
    mlflow.set_tracking_uri(MLFLOW_DATABASE)
    experiment_name = MLFLOW_EXPERIMENT_NAME
    # mlflow.db remembers the folder where each run's files (charts, json) are saved.
    # If this project was cloned onto another computer, that folder does not exist there,
    # so new runs go into a second experiment whose files are saved inside THIS project folder.
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is not None and PROJECT_FOLDER.as_posix() not in experiment.artifact_location:
        experiment_name = MLFLOW_EXPERIMENT_NAME + " (this computer)"
        if mlflow.get_experiment_by_name(experiment_name) is None:
            mlflow.create_experiment(experiment_name,
                                     artifact_location=(PROJECT_FOLDER / "mlruns" / "this_computer").as_uri())
    mlflow.set_experiment(experiment_name)
    return mlflow.start_run(run_name=run_name)
