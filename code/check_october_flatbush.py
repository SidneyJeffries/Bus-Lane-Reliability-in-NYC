import pandas as pd

# Check: is October OK to use for the B41 (Flatbush Ave)?
# On Oct 2, 2025 new center-running bus lanes opened on Flatbush Ave between Atlantic Av and Livingston St
# (from NYC_buslanesegments.xlsx). This script compares October travel times to Feb and April
# on the same stop-to-stop segments, with and without that stretch. The B25 (Fulton St) is the baseline:
# if October is slower or faster on both routes, it's the season / traffic, not the new lanes.

# Run this from the main project folder (Bus-Lane-Reliability-in-NYC), like the other scripts

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

METRICS_FOLDER = "data/Comparison Periods/Metrics"
PERIODS = ["Feb", "April", "October"]
ROUTES = {"B41": "Flatbush Ave", "B25": "Fulton St"}

# A segment has to be driven at least this many times on weekdays in every period to be compared
MIN_TIMES_DRIVEN = 20

# The stretch with the new lanes. I use Flatbush Av/Bergen St and Livingston St/Hoyt St as the two ends
# because they are outside the new lanes and show up normally in every period.
# The stop IDs are different for each direction (each side of the street has its own stop).
# direction 0 = toward Downtown Brooklyn, direction 1 = toward Kings Plaza
STRETCH = {
    0.0: {"start": "303253", "end": "901732",                     # Bergen St -> Livingston/Hoyt
          "inside": ["308641", "303254", "901731"]},               # Pacific St, Atlantic Av, Livingston/Nevins
    1.0: {"start": "306901", "end": "303297",                     # Livingston/Hoyt -> Bergen St
          "inside": ["303294", "303295", "901500"]},               # Livingston/Nevins, Atlantic Av, Dean St
}


# Step 1: Median weekday travel time on each stop-to-stop segment, for each period
all_periods = []
for period in PERIODS:
    segments = pd.read_parquet(METRICS_FOLDER + "/" + period + "/brooklyn_segments.parquet",
                               filters=[("route_id", "in", list(ROUTES.keys()))])
    segments = segments[segments["day_type"] == "weekday"]

    # Leave out the first and last segment of every trip (they can include waiting at the end of the line)
    segments = segments.sort_values(["trip_uid", "from_arrival_time"])
    segments["segment_number"] = segments.groupby("trip_uid").cumcount()
    segments["segments_in_trip"] = segments.groupby("trip_uid")["trip_uid"].transform("count")
    is_first = segments["segment_number"] == 0
    is_last = segments["segment_number"] == segments["segments_in_trip"] - 1
    segments = segments[~is_first & ~is_last]

    by_segment = segments.groupby(["route_id", "direction_id", "from_stop_id", "to_stop_id"]).agg(
        from_stop_name=("from_stop_name", "first"),
        to_stop_name=("to_stop_name", "first"),
        times_driven=("trip_uid", "count"),
        median_travel_s=("travel_s", "median"),
    ).reset_index()
    by_segment["period"] = period
    all_periods.append(by_segment)

segment_times = pd.concat(all_periods, ignore_index=True)
segment_times = segment_times[segment_times["times_driven"] >= MIN_TIMES_DRIVEN]

# Stop names are written a little differently in some periods ("LIVINGSTON ST / NEVINS ST" vs
# "LIVINGSTON ST/NEVINS ST"), so make them all the same
segment_times["from_stop_name"] = segment_times["from_stop_name"].str.replace(" / ", "/").str.replace(" /", "/")
segment_times["to_stop_name"] = segment_times["to_stop_name"].str.replace(" / ", "/").str.replace(" /", "/")


# Step 2: Stop pairs that only show up in some periods (could mean stops moved, the route changed,
# or the GPS feed reports stops in a different order)
segment_key = ["route_id", "direction_id", "from_stop_id", "to_stop_id"]
periods_per_segment = segment_times.groupby(segment_key)["period"].apply(lambda p: ", ".join(sorted(p)))
periods_per_segment = periods_per_segment.reset_index(name="periods_seen")
segment_times = segment_times.merge(periods_per_segment, on=segment_key)

only_some = segment_times[segment_times["periods_seen"] != "April, Feb, October"]
only_some = only_some.drop_duplicates(segment_key)
print("Stop segments that are NOT in all three periods:")
print(only_some[["route_id", "direction_id", "from_stop_name", "to_stop_name", "periods_seen"]].to_string())


# Step 3: Make one row per segment with a column for each period, only for segments in all three periods
in_all = segment_times[segment_times["periods_seen"] == "April, Feb, October"]
wide = in_all.pivot_table(index=["route_id", "direction_id", "from_stop_id", "to_stop_id"],
                          columns="period", values="median_travel_s")
wide = wide.reset_index()
wide = wide.rename(columns={"Feb": "feb_s", "April": "april_s", "October": "october_s"})

# Add the stop names back (from October)
names = in_all[in_all["period"] == "October"][segment_key + ["from_stop_name", "to_stop_name"]]
wide = wide.merge(names, on=segment_key, how="left")
wide["corridor"] = wide["route_id"].map(ROUTES)

# How much slower (+) or faster (-) October is than the other periods
wide["oct_vs_feb_pct"] = (wide["october_s"] / wide["feb_s"] - 1) * 100
wide["oct_vs_april_pct"] = (wide["october_s"] / wide["april_s"] - 1) * 100

# Mark the B41 segments that touch a stop inside the new lane stretch
new_lane_flags = []
for i, seg in wide.iterrows():
    flag = False
    if seg["route_id"] == "B41":
        inside = STRETCH[seg["direction_id"]]["inside"]
        if seg["from_stop_id"] in inside or seg["to_stop_id"] in inside:
            flag = True
    new_lane_flags.append(flag)
wide["new_oct_lane"] = new_lane_flags


# Step 4: Add up the segment times to get a typical corridor time, for each group of segments
def corridor_totals(df, label):
    totals = df.groupby("corridor")[["feb_s", "april_s", "october_s"]].sum() / 60
    totals = totals.rename(columns={"feb_s": "feb_min", "april_s": "april_min", "october_s": "october_min"})
    totals["segments"] = df.groupby("corridor").size()
    totals["oct_vs_feb_pct"] = (totals["october_min"] / totals["feb_min"] - 1) * 100
    totals["oct_vs_april_pct"] = (totals["october_min"] / totals["april_min"] - 1) * 100
    totals["april_vs_feb_pct"] = (totals["april_min"] / totals["feb_min"] - 1) * 100
    totals["which_segments"] = label
    return totals.reset_index()


comparison = pd.concat([
    corridor_totals(wide, "all segments"),
    corridor_totals(wide[~wide["new_oct_lane"]], "without new Oct lane stretch"),
], ignore_index=True)
print()
print("Weekday corridor time (sum of median segment times, both directions), in minutes:")
print(comparison.round(1).to_string())


# Step 5: Is October wonky segment by segment? Count segments that changed a lot
wide["big_change_vs_april"] = wide["oct_vs_april_pct"].abs() > 25
wide["big_change_vs_feb"] = wide["oct_vs_feb_pct"].abs() > 25
spread = wide[~wide["new_oct_lane"]].groupby("corridor").agg(
    segments=("oct_vs_april_pct", "count"),
    median_change_vs_feb_pct=("oct_vs_feb_pct", "median"),
    median_change_vs_april_pct=("oct_vs_april_pct", "median"),
    over_25pct_change_vs_feb=("big_change_vs_feb", "sum"),
    over_25pct_change_vs_april=("big_change_vs_april", "sum"),
)
print()
print("October segment by segment (without the new lane stretch):")
print(spread.round(1))

print()
print("Biggest October changes on the B41 (vs April):")
b41 = wide[wide["route_id"] == "B41"].copy()
b41["abs_change"] = b41["oct_vs_april_pct"].abs()
b41 = b41.sort_values("abs_change", ascending=False)
print(b41[["direction_id", "from_stop_name", "to_stop_name", "feb_s", "april_s", "october_s",
           "oct_vs_april_pct", "new_oct_lane"]].head(10).round(1).to_string())


# Step 6: Time across the whole new lane stretch, from arriving at one end stop to arriving at the other
stretch_rows = []
for period in PERIODS:
    arrivals = pd.read_parquet(METRICS_FOLDER + "/" + period + "/brooklyn_arrivals.parquet",
                               filters=[("route_id", "==", "B41")],
                               columns=["trip_uid", "direction_id", "stop_id", "arrival_time", "day_type",
                                        "time_band", "service_date"])
    arrivals = arrivals[arrivals["day_type"] == "weekday"]

    for direction, stops in STRETCH.items():
        start = arrivals[(arrivals["direction_id"] == direction) & (arrivals["stop_id"] == stops["start"])]
        end = arrivals[(arrivals["direction_id"] == direction) & (arrivals["stop_id"] == stops["end"])]
        start = start[["trip_uid", "arrival_time", "time_band", "service_date"]].rename(
            columns={"arrival_time": "start_time"})
        end = end[["trip_uid", "arrival_time"]].rename(columns={"arrival_time": "end_time"})

        both = start.merge(end, on="trip_uid")
        both["stretch_s"] = (both["end_time"] - both["start_time"]).dt.total_seconds()
        # Drop backwards times and anything over 30 minutes (GPS problems)
        both = both[(both["stretch_s"] > 0) & (both["stretch_s"] < 1800)]
        both["period"] = period
        both["direction_id"] = direction
        stretch_rows.append(both)

stretch = pd.concat(stretch_rows, ignore_index=True)

stretch_summary = stretch.groupby(["direction_id", "period"]).agg(
    trips=("stretch_s", "count"),
    median_min=("stretch_s", "median"),
    p90_min=("stretch_s", lambda s: s.quantile(0.9)),
).reset_index()
stretch_summary["median_min"] = stretch_summary["median_min"] / 60
stretch_summary["p90_min"] = stretch_summary["p90_min"] / 60
print()
print("B41 time from Flatbush Av/Bergen St to Livingston St/Hoyt St (weekdays), in minutes:")
print("direction 0 = toward Downtown, direction 1 = toward Kings Plaza; p90 = 90% of trips are faster than this")
print(stretch_summary.round(2).to_string())

# Same thing by time of day
stretch_by_band = stretch.pivot_table(index=["direction_id", "time_band"], columns="period",
                                      values="stretch_s", aggfunc="median") / 60
stretch_by_band = stretch_by_band[PERIODS].reset_index()
print()
print("Same stretch by time of day (median minutes):")
print(stretch_by_band.round(2).to_string())


# Save everything to Excel so I can look at it
out_file = METRICS_FOLDER + "/october_flatbush_check.xlsx"
with pd.ExcelWriter(out_file) as writer:
    comparison.to_excel(writer, sheet_name="Corridor times", index=False)
    spread.reset_index().to_excel(writer, sheet_name="Segment spread", index=False)
    stretch_summary.to_excel(writer, sheet_name="New lane stretch", index=False)
    stretch_by_band.to_excel(writer, sheet_name="Stretch by time of day", index=False)
    wide.to_excel(writer, sheet_name="Segments", index=False)
    only_some.to_excel(writer, sheet_name="Not in all periods", index=False)
print()
print("Wrote", out_file)
