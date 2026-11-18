# ✈ Flight Delay & Compensation Analyzer — Group 10

**Advanced Data Science end-term project.** We predict which flights will be late, explain *why*, and test
with cause-and-effect methods whether **bad weather** or the **airline's own schedule** is to blame.
That decides who pays passenger compensation.

**Stakeholders:** the airline's Network Operations Control (NOC) Director and the Passenger Claims Manager.

---

## How to show the demo (no coding needed)

1. Double-click **`START_DEMO.bat`**.
2. Wait ~10 seconds. Your browser opens the **Flight Delay Checker**.
3. Click an example button (e.g. *"Tight turnaround"*) or pick a date, airport, airline and flight.
4. Close the black window to stop the app.

### On a new computer (after cloning or downloading this repo)

You only need **Windows** and **Python 3.10** (3.11 or 3.12 also work). Everything else is in the repo:
the data, the trained model and all results.

1. If Python is not installed: download **Python 3.10** from
   https://www.python.org/downloads/release/python-31011/ and tick **"Add python.exe to PATH"** while installing.
2. Get the project: `git clone https://github.com/Piyush-boudh94/ADS-final.git`
   (or on GitHub: **Code → Download ZIP**, then unzip it).
3. Double-click **`START_DEMO.bat`**.
   The **first time** it sets everything up by itself (5–10 minutes, needs internet): it makes a `venv`
   folder, installs the libraries from `requirements.txt` and unzips the flights data.
   From then on it starts in about 10 seconds.

Nothing is retrained on the new computer: the app uses the saved model in `models/`.

**If you see "An Application Control policy has blocked this file":** this is Windows 11's *Smart App
Control* blocking a freshly downloaded library file, not a bug in the project. Close the window and
double-click `START_DEMO.bat` again (the block is sometimes temporary). If it keeps happening, that
computer's Smart App Control (Windows Security → App & browser control) is blocking Python libraries.
Note: once Smart App Control is turned off, Windows cannot turn it back on without a reset, so decide
that yourself, or run the demo on a computer where it is already off.

---

## The project in 5 steps (BADIR order)

| Step | File | What it does | Main result |
|---|---|---|---|
| — | `settings.py` | All shared settings (file paths, airports, model inputs) | — |
| 1 | `step1_build_ssot.py` | **PySpark** joins BTS flights + ASOS airport weather into one table (the SSOT) | 193,988 flights × 66 columns, 99.85% weather-matched |
| 2 | `step2_eda_charts.py` | **EDA**: 6 charts + a data-quality table | Delay grows from −3.5 min (5:00) to 39 min (20:00) |
| 3 | `step3_hypothesis_tests.py` | **H1** with Difference-in-Differences, **H2** with Propensity Score Matching | H1: +22.8 min (not supported at 25 min). H2: −75% (supported) |
| 4 | `step4_delay_model.py` | **LightGBM** predicts delay risk, **SHAP** explains each prediction | AUC 0.82 (>15 min), 0.86 (>3 h) |
| 5 | `step5_drift_check.py` | **RQ2 drift check** with Evidently + MLflow: storm vs clear days | AUC drops only 0.005 on storm days |
| — | `app.py` | The demo website (Streamlit) | — |
| — | `Flight_Delay_Project.ipynb` | **The whole project (steps 1–5) in one notebook**, in small explained cells with charts | same results as the scripts |
| — | `checks/` | 17 automatic checks (data quality, results, app answers) | all pass |

**The notebook:** double-click **`OPEN_NOTEBOOK.bat`**, then in Jupyter choose **Run → Run All Cells**.
It runs from top to bottom in about **1 minute** (3 minutes on a slow laptop). It never retrains the model and never
overwrites any file. Part 1 (PySpark) needs Java 17.

Run any step:  `venv\Scripts\python step2_eda_charts.py` (and so on).
Run all checks:  `venv\Scripts\python -m pytest`

> **The saved model is final.** Steps 4 and 5 use the saved model and saved results by default.
> They only retrain if you add `--retrain` / `--rerun` (not needed, and it would overwrite the saved files).

## Data (official sources, not Kaggle)

| File (in `data/raw/`) | Source | Content |
|---|---|---|
| `T_ONTIME_REPORTING.csv` (stored zipped as `.zip`: over GitHub's 100 MB limit) | US Bureau of Transportation Statistics (BTS) | 631,970 US flights, July 2026 |
| `asos.csv` | Iowa Environmental Mesonet (IEM) ASOS | 7,409 weather reports, 10 hub airports, July 2026 |

Hub airports: ATL, BOS, CLT, DEN, DFW, EWR, JFK, LAX, MIA, ORD.
Join key: **departure airport + departure hour in UTC** (flight times are local, weather times are UTC,
so flight times are converted first).

## Outputs

- `data/ssot.parquet`: the joined table
- `models/`: the saved model (`lgbm.pkl`, `explainer.pkl`) and results (`did_results.json`, `risk_results.json`, `drift_results.json`)
- `reports/`: all charts for the slides, plus the Evidently drift report (`drift_clear_vs_storm.html`)
- `mlflow.db`: experiment log. View it with `venv\Scripts\python -m mlflow ui --backend-store-uri sqlite:///mlflow.db`, then open http://127.0.0.1:5000

## Limits (said honestly)

- One month (July 2026) and 10 hub airports, so results apply to similar US hub operations.
- Weather is only known on the ground at the 10 hubs (no en-route weather).
- We assume the plane listed for a flight is the plane that flew it.
- The app replays July 2026; it is not connected to live flights.

## Setting up by hand (instead of SETUP.bat)

```
python -m venv venv
venv\Scripts\python -m pip install -r requirements.txt
REM unzip data\raw\T_ONTIME_REPORTING.zip into data\raw\  (Step 3 reads the flights CSV)
```

`data/ssot.parquet` is already in the repo, so Step 1 is **optional**. To rebuild it from the raw
files, Java 17 must also be installed (PySpark needs it): `venv\Scripts\python step1_build_ssot.py`.
