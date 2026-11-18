# ============================================================
# STEP 1 - BUILD THE SINGLE SOURCE OF TRUTH (SSOT) WITH PYSPARK
# WHAT : Joins two government datasets into ONE clean table:
#          - BTS flights (631,970 US flights, July 2026)
#          - ASOS airport weather (hourly readings at 10 hub airports)
#        and adds "what happened to this plane earlier today" columns.
# WHY  : Delays come from weather AND from the plane arriving late from
#        its previous trip. Neither file has both, so we join them.
# INPUT: data/raw/T_ONTIME_REPORTING.csv, data/raw/asos.csv
# OUTPUT: data/ssot.parquet  (one row = one flight leaving a hub airport)
# RUN  : python step1_build_ssot.py
#        (optional: python step1_build_ssot.py some/other/file.parquet
#         writes the result somewhere else, e.g. for testing)
# STEPS: 1) start Spark  2) load flights  3) add previous-flight info
#        4) load hourly weather  5) join flights + weather
#        6) quality checks and save
# ============================================================
import os
import sys
from pathlib import Path

from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F      # "F" is the usual short name for Spark's column functions

import settings

# BTS column names are in CAPITALS; we rename them to readable names.
NEW_COLUMN_NAMES = {
    "FL_DATE": "FlightDate", "OP_UNIQUE_CARRIER": "Reporting_Airline", "TAIL_NUM": "Tail_Number",
    "OP_CARRIER_FL_NUM": "Flight_Number", "ORIGIN": "Origin", "DEST": "Dest",
    "ORIGIN_STATE_ABR": "OriginState", "DEST_STATE_ABR": "DestState",
    "DAY_OF_WEEK": "DayOfWeek", "DAY_OF_MONTH": "DayOfMonth",
    "CRS_DEP_TIME": "CRSDepTime", "DEP_TIME": "DepTime", "DEP_DELAY": "DepDelay",
    "DEP_DEL15": "DepDel15", "DEP_TIME_BLK": "DepTimeBlk", "TAXI_OUT": "TaxiOut",
    "WHEELS_OFF": "WheelsOff", "WHEELS_ON": "WheelsOn", "TAXI_IN": "TaxiIn",
    "CRS_ARR_TIME": "CRSArrTime", "ARR_TIME": "ArrTime", "ARR_DELAY": "ArrDelay",
    "ARR_DEL15": "ArrDel15", "CANCELLED": "Cancelled", "CRS_ELAPSED_TIME": "CRSElapsedTime",
    "ACTUAL_ELAPSED_TIME": "ActualElapsedTime", "AIR_TIME": "AirTime", "DISTANCE": "Distance",
    "CARRIER_DELAY": "CarrierDelay", "WEATHER_DELAY": "WeatherDelay", "NAS_DELAY": "NASDelay",
    "SECURITY_DELAY": "SecurityDelay", "LATE_AIRCRAFT_DELAY": "LateAircraftDelay",
}

# Weather reports describe clouds with a code; we turn it into "how much of the sky is covered".
CLOUD_CODE_TO_COVER = {"CLR": 0.0, "SKC": 0.0, "NSC": 0.0, "FEW": 0.2, "SCT": 0.45,
                       "BKN": 0.75, "OVC": 1.0, "VV": 1.0}


# ------------------------------------------------------------
# STEP 1: START SPARK
# ------------------------------------------------------------
def start_spark():
    """Start PySpark on this laptop ("local[*]" = use all CPU cores)."""
    import pyspark
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("SPARK_HOME", os.path.dirname(pyspark.__file__))
    spark = (SparkSession.builder
             .master("local[*]")
             .appName("ssot-etl")
             .config("spark.sql.session.timeZone", "UTC")             # all Spark times in UTC
             .config("spark.driver.memory", "6g")                     # enough memory for 600k rows
             .config("spark.sql.shuffle.partitions", "32")            # fewer, bigger pieces: faster on a laptop
             .config("spark.ui.showConsoleProgress", "false")
             .config("spark.sql.execution.arrow.pyspark.enabled", "true")   # fast hand-over to pandas
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def hhmm_to_minutes(column):
    """BTS writes times as hhmm numbers (1435 = 14:35). Turn that into minutes after midnight."""
    number = column.cast("int")
    hours = F.floor(number / 100)
    minutes = number % 100
    return hours * 60 + minutes


# ------------------------------------------------------------
# STEP 2: LOAD FLIGHTS
# ------------------------------------------------------------
def load_flights(spark):
    flights = spark.read.csv(str(settings.FLIGHTS_CSV), header=True, inferSchema=True)

    # readable column names
    for old_name, new_name in NEW_COLUMN_NAMES.items():
        flights = flights.withColumnRenamed(old_name, new_name)

    # remove exact duplicate rows
    flights = flights.dropDuplicates()

    # the date comes as text like "7/1/2026 12:00:00 AM" -> real date
    flights = flights.withColumn("FlightDate", F.to_date(F.to_timestamp("FlightDate", "M/d/yyyy h:mm:ss a")))

    # a small lookup table: airport code -> time zone (only our 10 hubs have one)
    lookup_pairs = []
    for airport, time_zone in settings.AIRPORTS.items():
        lookup_pairs += [F.lit(airport), F.lit(time_zone)]
    time_zone_of = F.create_map(*lookup_pairs)

    departure_minute = hhmm_to_minutes(F.col("CRSDepTime"))       # scheduled departure, minutes after midnight

    flights = flights.withColumn("CRSDepMin", departure_minute)
    flights = flights.withColumn("CRSArrMin", hhmm_to_minutes(F.col("CRSArrTime")))
    flights = flights.withColumn("DepHourLocal", (departure_minute / 60).cast("int") % 24)

    # scheduled departure as a full local date-time ...
    flights = flights.withColumn("CRSDep_Local", F.col("FlightDate").cast("timestamp")
                                 + F.make_interval(mins=departure_minute.cast("int")))
    # ... and converted to UTC, because the weather file is in UTC
    flights = flights.withColumn("OriginTZ", time_zone_of[F.col("Origin")])
    flights = flights.withColumn("CRSDep_UTC", F.when(F.col("OriginTZ").isNotNull(),
                                                      F.to_utc_timestamp("CRSDep_Local", F.col("OriginTZ"))))

    # 1/0 flags
    flights = flights.withColumn("is_cancelled", (F.col("Cancelled") == 1).cast("int"))
    # this extract has no "Diverted" column: a flight that flew (not cancelled)
    # but has no arrival delay never arrived where planned, so it was diverted
    flights = flights.withColumn("is_diverted",
                                 ((F.col("Cancelled") == 0) & F.col("ArrDelay").isNull()).cast("int"))
    return flights


# ------------------------------------------------------------
# STEP 3: ADD "WHAT HAPPENED TO THIS PLANE EARLIER TODAY"
# ------------------------------------------------------------
def add_previous_flight_info(flights):
    """
    The same plane (same Tail_Number) flies several flights a day. For every flight we look
    back at the plane's PREVIOUS flight that actually flew (cancelled ones are skipped) and copy:
      - how late it arrived       -> Prev_Flight_ArrDelay
      - where it came from        -> Prev_Flight_Origin
      - minutes planned between its arrival and our departure -> Turnaround_Buffer_Mins
    This is done with a Spark WINDOW: group rows by plane and day, sort them by departure time.
    """
    plane_day = (Window.partitionBy("Tail_Number", "FlightDate")
                 .orderBy("CRSDepMin", "Flight_Number"))
    all_earlier_rows = plane_day.rowsBetween(Window.unboundedPreceding, -1)   # every row before this one

    flew = F.col("is_cancelled") == 0

    # scheduled arrival in minutes after midnight; a flight landing after midnight gets +1440 (24 h)
    arrival_minute = F.col("CRSArrMin") + F.when(F.col("CRSArrMin") < F.col("CRSDepMin"), 1440).otherwise(0)

    # Pack 4 facts of a flight into one bundle, so all 4 always come from the SAME earlier flight.
    facts_of_flight = F.struct(
        F.col("ArrDelay").alias("arr_delay"),
        F.col("Dest").alias("dest"),
        arrival_minute.alias("arr_min"),
        F.col("Origin").alias("origin"),
    )
    # the bundle of the most recent earlier flight that flew
    previous_flight = F.last(F.when(flew, facts_of_flight), ignorenulls=True).over(all_earlier_rows)

    flights = flights.withColumn("prev", F.when(F.col("Tail_Number").isNotNull(), previous_flight))
    flights = flights.withColumn("Leg_Number", F.row_number().over(plane_day))         # 1st, 2nd, 3rd flight of the day
    flights = flights.withColumn("Prev_Flight_ArrDelay", F.col("prev.arr_delay"))
    flights = flights.withColumn("Prev_Flight_Origin", F.col("prev.origin"))
    flights = flights.withColumn("Turnaround_Buffer_Mins", F.col("CRSDepMin") - F.col("prev.arr_min"))
    # did the previous flight land where this one leaves from? (1 = yes, the chain is consistent)
    flights = flights.withColumn("Rotation_Chain_OK", (F.col("prev.dest") == F.col("Origin")).cast("int"))
    flights = flights.withColumn("Is_First_Leg", F.col("prev").isNull().cast("int"))
    flights = flights.drop("prev")

    # a turnaround gap only makes sense if the plane actually landed at our departure airport
    flights = flights.withColumn("Turnaround_Buffer_Mins",
                                 F.when(F.col("Rotation_Chain_OK") == 1, F.col("Turnaround_Buffer_Mins")))
    # a NEGATIVE gap means the airline swapped planes that day (kept: it is real and useful)
    flights = flights.withColumn("Negative_Sched_Buffer",
                                 F.coalesce((F.col("Turnaround_Buffer_Mins") < 0).cast("int"), F.lit(0)))
    return flights


# ------------------------------------------------------------
# STEP 4: LOAD WEATHER, ONE ROW PER AIRPORT PER HOUR
# ------------------------------------------------------------
def load_hourly_weather(spark):
    weather = spark.read.csv(str(settings.WEATHER_CSV), header=True, inferSchema=True)
    weather = weather.withColumn("valid", F.to_timestamp("valid", "yyyy-MM-dd HH:mm"))   # reading time (UTC)
    weather = weather.withColumn("wx_hour", F.date_trunc("hour", "valid"))              # the hour it belongs to

    # cloud code -> fraction of sky covered
    lookup_pairs = []
    for code, cover in CLOUD_CODE_TO_COVER.items():
        lookup_pairs += [F.lit(code), F.lit(cover)]
    weather = weather.withColumn("sky_cover", F.create_map(*lookup_pairs)[F.col("skyc1")])

    number_columns = [c for c in settings.WEATHER_COLUMNS if c != "skyc1"] + ["sky_cover"]

    # (a) keep only the LAST reading of each hour at each airport
    newest_first = Window.partitionBy("station", "wx_hour").orderBy(F.col("valid").desc())
    weather = weather.withColumn("rank_in_hour", F.row_number().over(newest_first))
    hourly = weather.filter("rank_in_hour = 1").select("station", "wx_hour", "valid", *number_columns)

    # gust is only written down when it is gusty; no gust -> use the normal wind speed
    hourly = hourly.withColumn("gust", F.coalesce("gust", "sknt"))

    # (b) make a full list of hours for every airport, so hours with no report exist as empty rows
    all_hours = hourly.agg(F.explode(F.expr(
        "sequence(min(wx_hour), max(wx_hour) + INTERVAL 12 HOURS, INTERVAL 1 HOUR)")).alias("wx_hour"))
    every_airport_every_hour = hourly.select("station").distinct().crossJoin(all_hours)
    grid = every_airport_every_hour.join(hourly, ["station", "wx_hour"], "left")

    # (c) fill empty hours with the last known reading of that airport ("forward fill")
    up_to_this_hour = (Window.partitionBy("station").orderBy("wx_hour")
                       .rowsBetween(Window.unboundedPreceding, 0))
    for column in number_columns + ["valid"]:
        grid = grid.withColumn(column, F.last(column, ignorenulls=True).over(up_to_this_hour))

    # (d) ...but only if that reading is at most 3 hours old; older readings are thrown away
    hours_old = (F.col("wx_hour").cast("long") - F.date_trunc("hour", "valid").cast("long")) / 3600
    grid = grid.withColumn("wx_obs_age_h", hours_old.cast("int"))
    too_old = F.col("wx_obs_age_h") > settings.MAX_HOURS_TO_FILL_WEATHER
    for column in number_columns:
        grid = grid.withColumn(column, F.when(~too_old, F.col(column)))

    # (e) severe-weather hour = poor visibility OR heavy rain OR strong gusts
    severe = (F.col("vsby") < 3) | (F.col("p01i") >= 0.1) | (F.col("gust") >= 30)
    grid = grid.withColumn("wx_severe", severe.cast("int"))

    return grid.drop("valid").withColumnRenamed("station", "Origin")


# ------------------------------------------------------------
# STEP 5: JOIN FLIGHTS AND WEATHER
# ------------------------------------------------------------
def join_flights_and_weather(flights, weather):
    """Join key = departure airport + departure hour (in UTC)."""
    hub_flights = flights.filter(F.col("Origin").isin(list(settings.AIRPORTS)))   # only flights leaving our 10 hubs
    hub_flights = hub_flights.withColumn("wx_hour", F.date_trunc("hour", "CRSDep_UTC"))
    ssot = hub_flights.join(weather, ["Origin", "wx_hour"], "left")

    ssot = ssot.withColumn("Dest_Is_Hub", F.col("Dest").isin(list(settings.AIRPORTS)).cast("int"))
    # what we want to predict
    ssot = ssot.withColumn("Delay15", (F.col("ArrDelay") > 15).cast("int"))     # > 15 min late
    ssot = ssot.withColumn("Delay180", (F.col("ArrDelay") > 180).cast("int"))   # > 3 hours late
    return ssot


# ------------------------------------------------------------
# STEP 6: QUALITY CHECKS AND SAVE
# ------------------------------------------------------------
def check_and_save(table, output_file):
    table = table.sort_values(["FlightDate", "Origin", "CRSDepMin"]).reset_index(drop=True)

    # stop with a clear message if something is wrong, instead of saving bad data
    assert len(table) >= 100_000, f"SSOT too small: {len(table)} rows (course needs 100,000+)"
    assert table.shape[1] >= 20, f"SSOT has only {table.shape[1]} columns (course needs 20+)"
    for key in ["Origin", "FlightDate", "CRSDep_UTC", "wx_hour"]:
        assert table[key].notna().all(), f"empty join key in column {key}"

    output_file.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(output_file, index=False)

    later_legs = table[table.Is_First_Leg == 0]
    print(f"Saved {output_file}")
    print(f"  rows: {len(table):,}   columns: {table.shape[1]}")
    print(f"  flights with weather attached: {table['tmpf'].notna().mean():.2%}")
    print(f"  cancelled: {table.is_cancelled.sum():,}   diverted: {table.is_diverted.sum():,}")
    print(f"  previous flight landed where this one leaves: {later_legs.Rotation_Chain_OK.mean():.2%}")


def main():
    output_file = settings.SSOT_FILE
    if len(sys.argv) > 1:                       # optional other output location
        output_file = Path(sys.argv[1]).resolve()

    spark = start_spark()
    flights = add_previous_flight_info(load_flights(spark))
    weather = load_hourly_weather(spark)
    ssot = join_flights_and_weather(flights, weather)
    table = ssot.toPandas()                     # Spark -> pandas (our data fits in memory)
    spark.stop()
    check_and_save(table, output_file)


if __name__ == "__main__":
    main()
