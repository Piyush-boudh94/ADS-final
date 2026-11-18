# ============================================================
# STEP 2 - EXPLORATORY DATA ANALYSIS (EDA): LOOK AT THE DATA FIRST
# WHAT : Draws 6 simple charts and 1 data-quality table from the SSOT.
#        Each chart answers ONE plain question about delays.
# WHY  : Before testing hypotheses we check that the patterns we expect
#        are visible in the data, and that the data can be trusted.
#        NOTE: these charts show ASSOCIATION, not CAUSE. Cause is tested
#        in Step 3 (Difference-in-Differences and Propensity Score Matching).
# INPUT: data/ssot.parquet  (made by step1_build_ssot.py)
# OUTPUT: reports/eda/chart1..chart6 .png  and  reports/eda/data_quality.csv
# RUN  : python step2_eda_charts.py
# STEPS: 1) load data  2) data-quality table  3) six charts, each with
#        a one-line takeaway printed on screen
# ============================================================
import matplotlib
matplotlib.use("Agg")                  # draw charts straight to files (no pop-up windows)
import matplotlib.pyplot as plt
import pandas as pd

import settings

OUTPUT_FOLDER = settings.REPORTS_FOLDER / "eda"

# one calm colour for every chart, grey text, light grid lines
BAR_COLOUR = "#2a78d6"
TEXT_COLOUR = "#52514e"
GRID_COLOUR = "#e1e0d9"
BACKGROUND = "#fcfcfb"
CAPTION = "Association only - cause is tested in Step 3. Data: BTS + ASOS, July 2026, 10 US hubs."


# ------------------------------------------------------------
# HELPERS
# ------------------------------------------------------------
def new_chart(title, x_label, y_label):
    """Create an empty chart with our common look."""
    fig, ax = plt.subplots(figsize=(8, 4.5), facecolor=BACKGROUND)
    ax.set_facecolor(BACKGROUND)
    ax.set_title(title, loc="left", fontsize=13, color="#0b0b0b", pad=12)
    ax.set_xlabel(x_label, color=TEXT_COLOUR)
    ax.set_ylabel(y_label, color=TEXT_COLOUR)
    ax.grid(axis="y", color=GRID_COLOUR, linewidth=0.8)
    ax.set_axisbelow(True)                       # grid behind the bars
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)       # remove the box around the chart
    ax.tick_params(colors=TEXT_COLOUR)
    return fig, ax


def draw_bars(ax, labels, values, value_format):
    """Bar chart with the value written above each bar."""
    bars = ax.bar(labels, values, color=BAR_COLOUR, width=0.6)
    for bar, value in zip(bars, values):
        ax.annotate(value_format.format(value), (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    ha="center", va="bottom", xytext=(0, 3), textcoords="offset points", color=TEXT_COLOUR)


def save_chart(fig, file_name):
    fig.text(0.01, 0.01, CAPTION, fontsize=8, color="#898781")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUTPUT_FOLDER / file_name, dpi=150)
    plt.close(fig)
    print(f"  saved reports/eda/{file_name}")


# ------------------------------------------------------------
# STEP 1: LOAD THE DATA
# ------------------------------------------------------------
def load_data():
    all_flights = pd.read_parquet(settings.SSOT_FILE)
    # flights that flew AND have an arrival time (cancelled and diverted flights have no arrival delay)
    arrived = all_flights[(all_flights.is_cancelled == 0) & all_flights.ArrDelay.notna()].copy()
    return all_flights, arrived


# ------------------------------------------------------------
# STEP 2: DATA-QUALITY TABLE
# ------------------------------------------------------------
def data_quality_table(all_flights):
    later_legs = all_flights[all_flights.Is_First_Leg == 0]
    with_gap = all_flights[all_flights.Turnaround_Buffer_Mins.notna()]
    checks = [
        ("rows (flights)", len(all_flights)),
        ("columns (variables)", all_flights.shape[1]),
        ("duplicate rows", int(all_flights.duplicated().sum())),
        ("flights with weather attached (%)", round(100 * all_flights.tmpf.notna().mean(), 2)),
        ("cancelled flights (kept, flagged)", int(all_flights.is_cancelled.sum())),
        ("diverted flights (kept, flagged)", int(all_flights.is_diverted.sum())),
        ("previous flight landed where this one leaves (%)", round(100 * later_legs.Rotation_Chain_OK.mean(), 2)),
        ("negative turnaround gap = plane swap (% of legs with a gap)",
         round(100 * (with_gap.Turnaround_Buffer_Mins < 0).mean(), 2)),
    ]
    # missing values in the most important columns
    for column in ["ArrDelay", "Tail_Number", "Prev_Flight_ArrDelay", "Turnaround_Buffer_Mins", "tmpf", "vsby"]:
        checks.append((f"missing {column} (%)", round(100 * all_flights[column].isna().mean(), 2)))

    table = pd.DataFrame(checks, columns=["check", "value"], dtype=object)   # object: keep whole numbers whole
    table.to_csv(OUTPUT_FOLDER / "data_quality.csv", index=False)
    print(table.to_string(index=False))
    print("  saved reports/eda/data_quality.csv")


# ------------------------------------------------------------
# STEP 3: THE SIX CHARTS
# ------------------------------------------------------------
def chart1_how_common_are_delays(all_flights):
    """Q: How common are delays?"""
    flew = all_flights[all_flights.is_cancelled == 0]
    groups = {
        "On time\n(<= 15 min late)": (flew.ArrDelay <= 15).sum(),
        "15 min to 3 h late": ((flew.ArrDelay > 15) & (flew.ArrDelay <= 180)).sum(),
        "More than 3 h late\n(compensation)": (flew.ArrDelay > 180).sum(),
        "Cancelled": all_flights.is_cancelled.sum(),
    }
    shares = [100 * count / len(all_flights) for count in groups.values()]
    fig, ax = new_chart("1. How common are delays?", "", "% of all flights")
    draw_bars(ax, list(groups), shares, "{:.1f}%")
    save_chart(fig, "chart1_how_common_are_delays.png")
    late = 100 * (flew.ArrDelay > 15).sum() / flew.ArrDelay.notna().sum()
    print(f"  takeaway: {late:.1f}% of arriving flights are more than 15 minutes late.")


def chart2_delay_by_hour(arrived):
    """Q: Do delays build up during the day (the domino effect)?"""
    # the flying day starts around 5 am; the few departures between midnight and 5 am are left out
    daytime = arrived[arrived.DepHourLocal >= 5]
    by_hour = daytime.groupby("DepHourLocal").ArrDelay.agg(["mean", "size"])
    by_hour = by_hour[by_hour["size"] >= 100]            # skip hours with very few flights
    fig, ax = new_chart("2. Do delays build up during the day?",
                        "Scheduled departure hour (local time)", "Average arrival delay (minutes)")
    ax.plot(by_hour.index, by_hour["mean"], color=BAR_COLOUR, linewidth=2, marker="o", markersize=5)
    ax.axhline(0, color="#898781", linewidth=0.8)
    every_2_hours = list(range(5, 24, 2))
    ax.set_xticks(every_2_hours, [f"{hour}:00" for hour in every_2_hours])   # 5:00, 7:00, ... not 7.5
    save_chart(fig, "chart2_delay_by_hour.png")
    print(f"  takeaway: average delay goes from {by_hour['mean'].iloc[0]:.1f} min at {by_hour.index[0]}:00 "
          f"to {by_hour['mean'].max():.1f} min at {by_hour['mean'].idxmax()}:00.")


def chart3_bad_weather(arrived):
    """Q: Are flights more often late when the departure hour has severe weather?"""
    with_weather = arrived[arrived.wx_severe.notna()]
    late_share = with_weather.groupby("wx_severe").Delay15.mean() * 100
    labels = ["Normal weather hour", "Severe weather hour\n(low visibility / heavy rain / gusts)"]
    fig, ax = new_chart("3. Does bad weather go with more late flights?", "", "% of flights > 15 min late")
    draw_bars(ax, labels, [late_share[0], late_share[1]], "{:.1f}%")
    save_chart(fig, "chart3_bad_weather.png")
    print(f"  takeaway: {late_share[1]:.1f}% late in severe-weather hours vs {late_share[0]:.1f}% in normal hours.")


def chart4_late_incoming_plane(arrived):
    """Q: If the plane arrives late from its previous flight, is the next flight late too?"""
    def incoming_group(row):
        if row.Is_First_Leg == 1:
            return "First flight\nof the day"
        if pd.isna(row.Prev_Flight_ArrDelay):
            return None                                  # previous flight was diverted: unknown
        if row.Prev_Flight_ArrDelay <= 15:
            return "Incoming plane\non time"
        if row.Prev_Flight_ArrDelay <= 60:
            return "Incoming plane\n15-60 min late"
        return "Incoming plane\nover 60 min late"

    arrived["incoming"] = arrived.apply(incoming_group, axis=1)
    order = ["First flight\nof the day", "Incoming plane\non time",
             "Incoming plane\n15-60 min late", "Incoming plane\nover 60 min late"]
    late_share = arrived.groupby("incoming").Delay15.mean().reindex(order) * 100
    fig, ax = new_chart("4. A late incoming plane goes with a late next flight",
                        "", "% of flights > 15 min late")
    draw_bars(ax, order, late_share.values, "{:.1f}%")
    save_chart(fig, "chart4_late_incoming_plane.png")
    print(f"  takeaway: {late_share.iloc[3]:.1f}% late after a very late incoming plane "
          f"vs {late_share.iloc[1]:.1f}% after an on-time one.")


def chart5_turnaround_gap(arrived):
    """Q: Does more planned ground time reduce knock-on ("late aircraft") delay? (H2)"""
    # only real gaps (0 or more minutes); a negative gap is a plane swap, not a turnaround
    with_gap = arrived[arrived.Turnaround_Buffer_Mins >= 0].copy()
    # BTS fills LateAircraftDelay only for late flights; empty means 0 minutes of it
    with_gap["late_aircraft_minutes"] = with_gap.LateAircraftDelay.fillna(0)
    with_gap["gap_group"] = pd.cut(with_gap.Turnaround_Buffer_Mins, bins=[0, 35, 50, 10_000], right=False,
                                   labels=["Tight\n(under 35 min)", "Medium\n(35-49 min)", "Adequate\n(50+ min)"])
    average = with_gap.groupby("gap_group", observed=True).late_aircraft_minutes.mean()
    fig, ax = new_chart("5. More ground time goes with less knock-on delay",
                        "Planned time between landing and next take-off", "Average late-aircraft delay (minutes)")
    draw_bars(ax, [str(label) for label in average.index], average.values, "{:.1f} min")
    save_chart(fig, "chart5_turnaround_gap.png")
    print(f"  takeaway: tight gaps average {average.iloc[0]:.1f} min of late-aircraft delay, "
          f"adequate gaps {average.iloc[2]:.1f} min.")


def chart6_late_by_airport(arrived):
    """Q: Which hub airports have the most late departures?"""
    late_share = (arrived.groupby("Origin").Delay15.mean() * 100).sort_values(ascending=False)
    fig, ax = new_chart("6. Share of late flights by departure hub", "Departure airport", "% of flights > 15 min late")
    draw_bars(ax, list(late_share.index), late_share.values, "{:.0f}%")
    save_chart(fig, "chart6_late_by_airport.png")
    print(f"  takeaway: {late_share.index[0]} has the highest share ({late_share.iloc[0]:.1f}%), "
          f"{late_share.index[-1]} the lowest ({late_share.iloc[-1]:.1f}%).")


def main():
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    all_flights, arrived = load_data()
    print("DATA QUALITY")
    data_quality_table(all_flights)
    print("\nCHARTS")
    chart1_how_common_are_delays(all_flights)
    chart2_delay_by_hour(arrived)
    chart3_bad_weather(arrived)
    chart4_late_incoming_plane(arrived)
    chart5_turnaround_gap(arrived)
    chart6_late_by_airport(arrived)


if __name__ == "__main__":
    main()
