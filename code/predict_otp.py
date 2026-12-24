import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

# Run this from the main project folder (Bus-Lane-Reliability-in-NYC), like the other scripts
sys.path.insert(0, "code")
from b41_limited import find_b41_limited
# Which route the B41 is compared with (B25 Fulton St for the report), and the lanes on window, are set in corridors.py
from corridors import COMPARE, COMPARISON, CORRIDOR_COLORS, CORRIDOR_STREETS, FLATBUSH, LANES_ON_TEXT, MAP_NAME, \
    NAME, ROUTES, TITLE, lane_window

# Show all the columns when I print a table
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

# File paths
LANES_FILE = "data/Comparison Periods/NYC_buslanesegments.xlsx"
METRICS_FOLDER = "data/Comparison Periods/Metrics"
STATIC_FOLDER = "data/Comparison Periods/GTFS Static data"
FIGURES_FOLDER = "figures"   # tables and charts for the report

# Periods that have a brooklyn_trips.parquet file
PERIODS = ["Feb", "April"]   # October dropped: Flatbush lane construction (Oct 2, 2025 opening)

# The Excel file with every Brooklyn trip takes a few minutes to write, so only make it when I need it
# (also close it in Excel first, or Python can't write over it)
SAVE_ALL_TRIPS_EXCEL = False


# Step 1: Load the bus lane segments
lanes = pd.read_excel(LANES_FILE)
print("Bus lane segments in the whole city:", len(lanes))

# Only keep Brooklyn, because our trips are all Brooklyn routes
lanes = lanes[lanes["Boro"] == "BK"]
print("Bus lane segments in Brooklyn:", len(lanes))

# Lanes that opened in 2025 were not there yet in Feb or April, so I am leaving them out
# (Year1 is the year the lane first opened)
new_lanes = lanes[lanes["Year1"] == 2025]
print("Leaving out", len(new_lanes), "segments that opened in 2025 on:", list(new_lanes["Street"].unique()))
lanes = lanes[lanes["Year1"] != 2025]


# Step 2: Make the street names look like the street names in the bus stop file
# The lane file says "FULTON STREET" but the stop file says "FULTON ST"
short_names = {
    " AVENUE": " AV",
    " STREET": " ST",
    " BOULEVARD": " BLVD",
    " ROAD": " RD",
    " PARKWAY": " PKWY",
    " HIGHWAY": " HWY",
    " EXTENSION": " EXT",
}
lanes["street"] = lanes["Street"]
for long_name, short_name in short_names.items():
    lanes["street"] = lanes["street"].str.replace(long_name, short_name)


# Step 3: Add up the bus lanes on each street
# Shape_Leng is the length of the segment in feet
lanes_by_street = lanes.groupby("street").agg(
    lane_segments=("SegmentID", "count"),
    lane_feet=("Shape_Leng", "sum"),
)
lanes_by_street = lanes_by_street.reset_index()
print()
print("Bus lanes by street:")
print(lanes_by_street)


# Step 4: For each period, find which routes run on each street, then join to the trips
all_trips = []

for period in PERIODS:
    # The stop file has a stop name like "FULTON ST/NOSTRAND AV" and the routes that stop there like "B25;B26"
    stops = pd.read_csv(STATIC_FOLDER + "/" + period + "/mta_bus_stops.csv", dtype=str)

    # The part before the "/" is the street the bus is driving on
    stops["street"] = stops["stop_name"].str.split("/").str[0].str.strip()

    # Turn "B25;B26" into one row for B25 and one row for B26
    stops["route_id"] = stops["routes"].str.split(";")
    route_streets = stops[["street", "route_id"]].explode("route_id")
    route_streets = route_streets.drop_duplicates()

    # The stop file calls the Select Bus Service routes "B44-SBS" but the trips call them "B44+"
    route_streets["route_id"] = route_streets["route_id"].str.replace("-SBS", "+")

    # Match routes to the bus lanes on their streets
    route_lanes = route_streets.merge(lanes_by_street, on="street", how="inner")

    # Add up the bus lanes for each route
    lanes_by_route = route_lanes.groupby("route_id").agg(
        lane_streets=("street", "count"),
        lane_segments=("lane_segments", "sum"),
        lane_feet=("lane_feet", "sum"),
    )
    lanes_by_route = lanes_by_route.reset_index()

    # Load the trips for this period
    trips = pd.read_parquet(METRICS_FOLDER + "/" + period + "/brooklyn_trips.parquet")
    trips["period"] = period

    # Join the bus lanes to the trips using route_id
    # how="left" keeps every trip, even trips on routes with no bus lanes
    trips = trips.merge(lanes_by_route, on="route_id", how="left")

    # Routes with no bus lanes get blanks (NaN) from the join, so change those to 0
    trips["lane_streets"] = trips["lane_streets"].fillna(0)
    trips["lane_segments"] = trips["lane_segments"].fillna(0)
    trips["lane_feet"] = trips["lane_feet"].fillna(0)
    trips["has_bus_lane"] = trips["lane_feet"] > 0

    print()
    print(period, "trips:", len(trips), "| share of trips on a route with a bus lane:",
          round(trips["has_bus_lane"].mean(), 2))

    all_trips.append(trips)

# Put all the periods together into one table
trips = pd.concat(all_trips, ignore_index=True)


# Step 5: Check that the join makes sense
# Each route should only have one lane_feet number per period
print()
print("Bus lane miles by route (April):")
april = trips[trips["period"] == "April"]
check = april.groupby("route_id")[["lane_streets", "lane_segments", "lane_feet"]].first()
check["lane_miles"] = check["lane_feet"] / 5280
check = check[check["lane_feet"] > 0].sort_values("lane_miles", ascending=False)
print(check.round(2))

# Streets with bus lanes that did not match any bus stop street name
matched_streets = route_lanes["street"].unique()
unmatched = lanes_by_street[~lanes_by_street["street"].isin(matched_streets)]
print()
print("Bus lane streets that did not match a stop street:")
print(unmatched)

# Save the joined trips so the model part can use them
trips.to_parquet(METRICS_FOLDER + "/brooklyn_trips_with_lanes.parquet", index=False)


# Step 5b: Also save it as an Excel file so I can look at it
# Excel can't handle time zones, so change the times to New York time and take the time zone off
excel_trips = trips.copy()
excel_trips["start_time"] = excel_trips["start_time"].dt.tz_convert("America/New_York").dt.tz_localize(None)
excel_trips["end_time"] = excel_trips["end_time"].dt.tz_convert("America/New_York").dt.tz_localize(None)

# A summary with one row per route per period
lane_summary = excel_trips.groupby(["period", "route_id"]).agg(
    trips=("trip_uid", "count"),
    lane_streets=("lane_streets", "first"),
    lane_segments=("lane_segments", "first"),
    lane_feet=("lane_feet", "first"),
)
lane_summary["lane_miles"] = lane_summary["lane_feet"] / 5280
lane_summary = lane_summary.reset_index()

if SAVE_ALL_TRIPS_EXCEL:
    excel_file = METRICS_FOLDER + "/brooklyn_trips_with_lanes.xlsx"
    print()
    print("Writing", excel_file, "(this takes a few minutes)...")
    with pd.ExcelWriter(excel_file) as writer:
        lane_summary.to_excel(writer, sheet_name="Lanes by route", index=False)
        # One sheet per period
        for period in PERIODS:
            period_trips = excel_trips[excel_trips["period"] == period]
            period_trips.to_excel(writer, sheet_name=period + " trips", index=False)
    print("Done")


# Step 5c: A smaller Excel file with only Flatbush Ave (B41) and the comparison corridor (B25 Fulton St)
corridors = ROUTES
# The street each route is compared on, written the way the stop names write it
corridor_streets = CORRIDOR_STREETS

corridor_trips = excel_trips[excel_trips["route_id"].isin(corridors.keys())].copy()
corridor_trips["corridor"] = corridor_trips["route_id"].map(corridors)

# Summary with one row per corridor per period
corridor_summary = corridor_trips.groupby(["period", "corridor", "route_id"]).agg(
    trips=("trip_uid", "count"),
    lane_streets=("lane_streets", "first"),
    lane_segments=("lane_segments", "first"),
    lane_feet=("lane_feet", "first"),
    median_n_stops=("n_stops", "median"),
    median_runtime_min=("runtime_s", "median"),
)
corridor_summary["lane_miles"] = corridor_summary["lane_feet"] / 5280
corridor_summary["median_runtime_min"] = corridor_summary["median_runtime_min"] / 60
corridor_summary = corridor_summary.reset_index()
print()
print(TITLE + ":")
print(corridor_summary.round(2))

# Which bus lane streets each corridor got matched to (so I can check the join)
corridor_lane_streets = route_lanes[route_lanes["route_id"].isin(corridors.keys())].copy()
corridor_lane_streets["corridor"] = corridor_lane_streets["route_id"].map(corridors)
corridor_lane_streets["lane_miles"] = corridor_lane_streets["lane_feet"] / 5280
print()
print("Bus lane streets matched to each corridor (" + PERIODS[-1] + " stop file):")
print(corridor_lane_streets.round(2))

# Step 5d: Which stop-to-stop segments of the B41 and the comparison route have a bus lane and which don't
# Here I use where the lanes actually are (the_geom), not just the street name.
# A bus lane counts for a stop segment if:
#   1. it is on the same street as the stop the bus is leaving from
#   2. it is for the same direction the bus is going (NB, SB, EB or WB)
#   3. the middle of the bus lane is between the two stops

# Find the middle point of each bus lane segment
# the_geom looks like "MULTILINESTRING ((lon lat, lon lat, ...))"
lane_mid_lon = []
lane_mid_lat = []
for geom in lanes["the_geom"]:
    text = geom.replace("MULTILINESTRING", "").replace("(", "").replace(")", "")
    points = text.split(",")
    first_lon, first_lat = points[0].split()
    last_lon, last_lat = points[-1].split()
    lane_mid_lon.append((float(first_lon) + float(last_lon)) / 2)
    lane_mid_lat.append((float(first_lat) + float(last_lat)) / 2)
lanes["mid_lon"] = lane_mid_lon
lanes["mid_lat"] = lane_mid_lat


def feet_between(lat1, lon1, lat2, lon2):
    # Distance in feet between two points (close enough for short distances inside the city)
    feet_per_degree_lat = 364000
    feet_per_degree_lon = 276000   # smaller than lat because NYC is at about 40.7 degrees north
    dy = (lat2 - lat1) * feet_per_degree_lat
    dx = (lon2 - lon1) * feet_per_degree_lon
    return (dx ** 2 + dy ** 2) ** 0.5


# Lanes on / lanes off (lane_window comes from corridors.py)
# The comparison street's lanes only work at certain times, so I split every trip into two windows:
#   "lanes on"  = the weekday hours when its lanes are in force (Fulton St: 7-10AM and 4-7PM, New York time)
#   "lanes off" = every other hour, and weekends
# The B41 on Flatbush has (almost) no lanes in either window, so it shows how much the time of day changes
# things without lanes. If the comparison route does better than the B41 by more when the lanes are on, that
# extra amount is the evidence for the lanes.


def clock_hour(text):
    # "7AM" -> 7, "7PM" -> 19
    number = int(text[:-2])
    if text.endswith("PM") and number != 12:
        number = number + 12
    return number


def lane_in_force(lane, local_times):
    # True for each time when this bus lane piece is in force, using its Days and Hours columns.
    # I use the Days text, not Days_Code: on most of Utica Ave the text says "Mon - Fri" but the code says
    # 7 days, and NYC DOT says the Utica lanes are camera-enforced Monday-Friday 7AM-7PM.
    days = str(lane["Days"]).replace(" ", "")
    if days == "Mon-Fri":
        right_day = local_times.dt.dayofweek < 5
    elif days == "Mon-Sat":
        right_day = local_times.dt.dayofweek < 6
    else:   # "7 Days/Week"
        right_day = local_times.dt.dayofweek < 7

    hours = str(lane["Hours"]).upper().replace(" ", "")
    if hours in ["24HOURS", "NAN", ""]:
        return right_day
    hour = local_times.dt.hour + local_times.dt.minute / 60
    right_time = hour < 0   # all False to start
    for window in hours.split("/"):   # like "7AM-10AM/4PM-7PM"
        start, end = window.split("-")
        right_time = right_time | ((hour >= clock_hour(start)) & (hour < clock_hour(end)))
    return right_day & right_time


# A stop pair has to show up in at least this share of the trips going that way to be kept
MIN_SHARE_OF_TRIPS = 0.05

# Extra room around the box between two stops, in degrees (about 100 feet)
BOX_PADDING = 0.0003

# New center-running lanes opened on Flatbush Ave near Atlantic Av on Oct 2, 2025, and the GPS feed
# reports the stops there in a strange order in October (see check_october_flatbush.py). October is no longer
# in PERIODS, but I keep this so any later period (during or after construction) uses the same segments.
# So I leave out B41 segments that touch these stops, in every period, so all periods match.
# direction 0 = toward Downtown, direction 1 = toward Kings Plaza
B41_NEW_LANE_STOPS = {
    0.0: ["308641", "303254", "901731"],   # Flatbush Av/Pacific St, Flatbush Av/Atlantic Av, Livingston St/Nevins St
    1.0: ["303294", "303295", "901500"],   # Livingston St/Nevins St, Flatbush Av/Atlantic Av, Flatbush Av/Dean St
}

all_stop_segments = []
all_route_segments = []

for period in PERIODS:
    # Every time a B41 or comparison route bus went from one stop to the next
    segments = pd.read_parquet(METRICS_FOLDER + "/" + period + "/brooklyn_segments.parquet",
                               filters=[("route_id", "in", list(corridors.keys()))])

    # Leave out the B41 Limited trips, so the B41 local is compared with a local route (SBS routes have their own
    # route_id, like B46+, so they are already left out). Limited buses skip stops and mostly run on weekday daytimes,
    # which would make Flatbush look faster in the lanes on window. See b41_limited.py.
    b41_arrivals = pd.read_parquet(METRICS_FOLDER + "/" + period + "/brooklyn_arrivals.parquet",
                                   filters=[("route_id", "==", "B41")],
                                   columns=["trip_uid", "route_id", "direction_id", "stop_name", "filled"])
    limited_trips, _ = find_b41_limited(b41_arrivals)
    print(period, "B41 Limited trips left out:", len(limited_trips), "of", b41_arrivals["trip_uid"].nunique())
    segments = segments[~segments["trip_uid"].isin(limited_trips)]

    # Leave out the first and last segment of every trip.
    # They can include time the bus spends waiting at the end of the line, not just driving.
    segments = segments.sort_values(["trip_uid", "from_arrival_time"])
    segments["segment_number"] = segments.groupby("trip_uid").cumcount()
    segments["segments_in_trip"] = segments.groupby("trip_uid")["trip_uid"].transform("count")
    is_first = segments["segment_number"] == 0
    is_last = segments["segment_number"] == segments["segments_in_trip"] - 1
    segments = segments[~is_first & ~is_last]

    # Stop names are written a little differently in some periods ("LIVINGSTON ST / SMITH ST" vs
    # "LIVINGSTON ST/SMITH ST"), so make them all the same
    segments["from_stop_name"] = segments["from_stop_name"].str.replace(" / ", "/").str.replace(" /", "/")
    segments["to_stop_name"] = segments["to_stop_name"].str.replace(" / ", "/").str.replace(" /", "/")

    # New York time when the bus left the stop, and whether that was in the lanes on or lanes off window
    segments["local_time"] = segments["from_arrival_time"].dt.tz_convert("America/New_York")
    segments["lane_window"] = lane_window(segments["local_time"])

    # How many trips went each way on each route (used below to drop stop pairs that rarely happen)
    trips_per_direction = segments.groupby(["route_id", "direction_id"])["trip_uid"].nunique()
    trips_per_direction = trips_per_direction.rename("trips_in_direction").reset_index()

    # One row per stop-to-stop segment, with how many times buses drove it and the median time
    stop_segments = segments.groupby(
        ["route_id", "direction_id", "from_stop_id", "from_stop_name", "to_stop_id", "to_stop_name"]).agg(
        times_driven=("trip_uid", "count"),
        median_travel_s=("travel_s", "median"),
    ).reset_index()

    # Only keep segments that buses drove at least 20 times (the rest are mostly GPS mistakes and detours)
    stop_segments = stop_segments[stop_segments["times_driven"] >= 20]

    # Also drop stop pairs that only a few trips have. These happen when the GPS feed misses a stop,
    # so the "segment" skips over one or more stops (like Livingston St/Smith St -> Cadman Plaza West/Johnson St,
    # which only 1-3% of B41 trips have). Normal segments are driven by almost every trip.
    stop_segments = stop_segments.merge(trips_per_direction, on=["route_id", "direction_id"])
    stop_segments["share_of_trips"] = stop_segments["times_driven"] / stop_segments["trips_in_direction"]
    stop_segments = stop_segments[stop_segments["share_of_trips"] >= MIN_SHARE_OF_TRIPS]

    # Add the stop locations
    stops = pd.read_csv(STATIC_FOLDER + "/" + period + "/mta_bus_stops.csv", dtype={"stop_id": str},
                        usecols=["stop_id", "stop_lat", "stop_lon"])
    from_stops = stops.rename(columns={"stop_id": "from_stop_id", "stop_lat": "from_lat", "stop_lon": "from_lon"})
    to_stops = stops.rename(columns={"stop_id": "to_stop_id", "stop_lat": "to_lat", "stop_lon": "to_lon"})
    stop_segments = stop_segments.merge(from_stops, on="from_stop_id", how="left")
    stop_segments = stop_segments.merge(to_stops, on="to_stop_id", how="left")

    # Check each stop segment for bus lanes
    # First make a list of every (stop segment, bus lane piece) pair that matches
    matches = []
    for i, seg in stop_segments.iterrows():
        street = seg["from_stop_name"].split("/")[0].strip()

        # Which way is the bus going?
        if seg["to_lat"] > seg["from_lat"]:
            north_south = "NB"
        else:
            north_south = "SB"
        if seg["to_lon"] > seg["from_lon"]:
            east_west = "EB"
        else:
            east_west = "WB"

        # The box between the two stops
        min_lat = min(seg["from_lat"], seg["to_lat"]) - BOX_PADDING
        max_lat = max(seg["from_lat"], seg["to_lat"]) + BOX_PADDING
        min_lon = min(seg["from_lon"], seg["to_lon"]) - BOX_PADDING
        max_lon = max(seg["from_lon"], seg["to_lon"]) + BOX_PADDING

        same_street = lanes["street"] == street
        # A lane with no direction listed counts for both ways
        same_direction = lanes["Direction"].isin([north_south, east_west]) | lanes["Direction"].isna()
        in_box = (lanes["mid_lat"].between(min_lat, max_lat)) & (lanes["mid_lon"].between(min_lon, max_lon))
        matching_lanes = lanes[same_street & same_direction & in_box]

        seg_mid_lat = (seg["from_lat"] + seg["to_lat"]) / 2
        seg_mid_lon = (seg["from_lon"] + seg["to_lon"]) / 2
        for lane_row, lane in matching_lanes.iterrows():
            matches.append({
                "segment_row": i,
                "lane_row": lane_row,
                "route_id": seg["route_id"],
                "direction_id": seg["direction_id"],
                # How far the middle of the bus lane is from the middle of the stop segment
                "distance_ft": feet_between(lane["mid_lat"], lane["mid_lon"], seg_mid_lat, seg_mid_lon),
                "lane_feet": lane["Shape_Leng"],
                "lane_hours": lane["Hours"],
                "lane_type": lane["Lane_Type"],
            })
    matches = pd.DataFrame(matches, columns=["segment_row", "lane_row", "route_id", "direction_id", "distance_ft",
                                             "lane_feet", "lane_hours", "lane_type"])

    # Because of the padding, a short lane piece can fall inside the boxes of two stop segments next to each
    # other (the 158 ft lane on Flatbush Av at Grand Army Plaza did). Give each lane piece to only the
    # closest stop segment on the same route and direction, so it is not counted twice.
    matches = matches.sort_values("distance_ft")
    matches = matches.drop_duplicates(["route_id", "direction_id", "lane_row"], keep="first")

    # Add up the bus lane pieces for each stop segment
    lanes_by_segment = matches.groupby("segment_row").agg(
        lane_feet=("lane_feet", "sum"),
        lane_hours=("lane_hours", lambda s: ", ".join(s.dropna().unique())),
        lane_type=("lane_type", lambda s: ", ".join(s.dropna().unique())),
    )
    stop_segments = stop_segments.join(lanes_by_segment)
    stop_segments["lane_feet"] = stop_segments["lane_feet"].fillna(0)
    stop_segments["lane_hours"] = stop_segments["lane_hours"].fillna("")
    stop_segments["lane_type"] = stop_segments["lane_type"].fillna("")

    # How much of the segment has a bus lane
    stop_segments["segment_feet"] = feet_between(stop_segments["from_lat"], stop_segments["from_lon"],
                                                 stop_segments["to_lat"], stop_segments["to_lon"])
    stop_segments["lane_share"] = stop_segments["lane_feet"] / stop_segments["segment_feet"]
    # Some streets have two lanes on the same block (like both sides), so don't go over 100%
    stop_segments["lane_share"] = stop_segments["lane_share"].clip(upper=1)

    # Label each segment
    stop_segments["lane_status"] = "no bus lane"
    stop_segments.loc[stop_segments["lane_share"] > 0, "lane_status"] = "partly bus lane"
    stop_segments.loc[stop_segments["lane_share"] >= 0.5, "lane_status"] = "bus lane"

    # Speed in miles per hour
    stop_segments["median_mph"] = (stop_segments["segment_feet"] / 5280) / (stop_segments["median_travel_s"] / 3600)

    # Lanes on vs lanes off for each segment
    # Give every bus trip over a segment the row number of its segment (trips on dropped segments go away)
    segment_key = ["route_id", "direction_id", "from_stop_id", "from_stop_name", "to_stop_id", "to_stop_name"]
    segment_rows = stop_segments[segment_key + ["segment_feet"]].reset_index(names="segment_row")
    segments = segments.merge(segment_rows, on=segment_key)

    # How many feet of bus lane were in force at the moment each bus drove the segment
    segments["lane_feet_in_force"] = 0.0
    for _, match in matches.iterrows():
        lane = lanes.loc[match["lane_row"]]
        on_segment = segments["segment_row"] == match["segment_row"]
        in_force = lane_in_force(lane, segments.loc[on_segment, "local_time"])
        segments.loc[on_segment, "lane_feet_in_force"] += in_force * lane["Shape_Leng"]
    segments["lane_feet_in_force"] = segments[["lane_feet_in_force", "segment_feet"]].min(axis=1)

    # Median time and average lane feet in force, for each segment in each window
    by_window = segments.groupby(["segment_row", "lane_window"]).agg(
        times_driven=("trip_uid", "count"),
        median_travel_s=("travel_s", "median"),
        lane_feet_in_force=("lane_feet_in_force", "mean"),
    ).unstack("lane_window")
    # Column names like "median_travel_s_lanes_on"
    by_window.columns = [measure + "_" + window.replace(" ", "_") for measure, window in by_window.columns]
    stop_segments = stop_segments.join(by_window)

    stop_segments["period"] = period
    stop_segments["corridor"] = stop_segments["route_id"].map(corridors)
    stop_segments["segment_row"] = stop_segments.index   # so the model in Step 6 can find each trip's segments
    all_stop_segments.append(stop_segments)

    # Keep every bus trip over a segment for the models in Steps 6 and 7
    # (Step 6 uses the B41 trips, Step 7 uses both routes and how much lane was in force at the time)
    route_segments = segments[
        ["trip_uid", "route_id", "direction_id", "service_date", "day_type", "segment_row", "segment_feet",
         "travel_s", "from_arrival_time", "to_arrival_time", "local_time", "lane_feet_in_force"]].copy()
    route_segments["period"] = period
    all_route_segments.append(route_segments)

stop_segments = pd.concat(all_stop_segments, ignore_index=True)

# Mark the B41 segments in the new October lane stretch (they stay in the Excel sheet but not in the summary)
new_lane_flags = []
for i, seg in stop_segments.iterrows():
    flag = False
    if seg["route_id"] == "B41":
        new_lane_stops = B41_NEW_LANE_STOPS[seg["direction_id"]]
        if seg["from_stop_id"] in new_lane_stops or seg["to_stop_id"] in new_lane_stops:
            flag = True
    new_lane_flags.append(flag)
stop_segments["left_out_new_oct_lane"] = new_lane_flags
print()
print("B41 segments left out because they are in the new October lane stretch:",
      stop_segments["left_out_new_oct_lane"].sum(), "(across all periods)")

# Only compare the part of each route that runs on its corridor street: Flatbush Av for the B41 and Fulton St
# for the B25. This leaves out the B41 on Livingston St / Court St downtown and Avenue N / Veterans Av near
# Kings Plaza, and the B25 on Old Fulton St / Cadman Plaza and past the east end of Fulton St.
# A segment counts if the stop it leaves from is on the corridor street. The street can be either part of
# the stop name, because a few stops put it second (like "GRAND ARMY PLAZA/FLATBUSH AV").
# ("OLD FULTON ST" does not count as "FULTON ST", because the whole part has to match.)
from_street = stop_segments["from_stop_name"].str.split("/").str[0].str.strip()
from_cross_street = stop_segments["from_stop_name"].str.split("/").str[1].str.strip()
target_street = stop_segments["route_id"].map(corridor_streets)
stop_segments["on_corridor_street"] = (from_street == target_street) | (from_cross_street == target_street)
print("Stop segments on the corridor street:", stop_segments["on_corridor_street"].sum(), "of", len(stop_segments))

# The segments the summary (and the Step 6 model) use: corridor street only, without the new October lane stretch
model_segment_keys = stop_segments.loc[stop_segments["on_corridor_street"] & ~stop_segments["left_out_new_oct_lane"],
                                       ["period", "segment_row"]]

# Put the columns in an order that is easier to read
stop_segments = stop_segments[["period", "corridor", "route_id", "direction_id", "from_stop_name", "to_stop_name",
                               "on_corridor_street", "lane_status", "lane_share", "lane_feet", "segment_feet",
                               "lane_hours", "lane_type", "times_driven", "median_travel_s", "median_mph",
                               "times_driven_lanes_on", "median_travel_s_lanes_on", "lane_feet_in_force_lanes_on",
                               "times_driven_lanes_off", "median_travel_s_lanes_off", "lane_feet_in_force_lanes_off",
                               "left_out_new_oct_lane", "from_stop_id", "to_stop_id",
                               "from_lat", "from_lon", "to_lat", "to_lon"]]

# Summary: B41 on Flatbush Av vs the comparison route on its street (corridor street only, without the new October lane stretch)
kept_segments = stop_segments[stop_segments["on_corridor_street"] & ~stop_segments["left_out_new_oct_lane"]].copy()
# Feet of bus lane in each segment, counting at most the whole segment
kept_segments["lane_feet_in_segment"] = kept_segments["lane_share"] * kept_segments["segment_feet"]
route_comparison = kept_segments.groupby(["period", "corridor", "route_id"]).agg(
    segments=("from_stop_id", "count"),
    total_miles=("segment_feet", "sum"),
    lane_miles=("lane_feet_in_segment", "sum"),
    total_median_s=("median_travel_s", "sum"),
).reset_index()
route_comparison["total_miles"] = route_comparison["total_miles"] / 5280
route_comparison["lane_miles"] = route_comparison["lane_miles"] / 5280
route_comparison["lane_pct"] = route_comparison["lane_miles"] / route_comparison["total_miles"] * 100
# Average speed = total distance / total time
route_comparison["avg_mph"] = route_comparison["total_miles"] / (route_comparison["total_median_s"] / 3600)
route_comparison = route_comparison.drop(columns="total_median_s")
print()
print("B41 on Flatbush Av vs", COMPARISON, "on", COMPARE, "(both directions):")
print(route_comparison.round(2))

# Lanes on vs lanes off: speed and how much of the street had a lane in force, for each route and window
window_rows = []
for window in ["lanes on", "lanes off"]:
    w = window.replace(" ", "_")
    by_route = kept_segments.groupby(["period", "corridor", "route_id"]).agg(
        total_feet=("segment_feet", "sum"),
        lane_feet_in_force=("lane_feet_in_force_" + w, "sum"),
        total_median_s=("median_travel_s_" + w, "sum"),
        bus_trips_over_segments=("times_driven_" + w, "sum"),
    ).reset_index()
    by_route["window"] = window
    # Share of the street with a bus lane in force when the buses drove it
    by_route["lane_in_force_pct"] = by_route["lane_feet_in_force"] / by_route["total_feet"] * 100
    by_route["avg_mph"] = (by_route["total_feet"] / 5280) / (by_route["total_median_s"] / 3600)
    window_rows.append(by_route)
lanes_on_off = pd.concat(window_rows, ignore_index=True)
lanes_on_off = lanes_on_off[["period", "corridor", "route_id", "window", "bus_trips_over_segments",
                             "lane_in_force_pct", "avg_mph"]]
print()
print("Lanes on (" + LANES_ON_TEXT + ") vs lanes off (all other hours, and weekends):")
print(lanes_on_off.round(2).to_string())

# The gap: how much faster the comparison route is than the B41 in each window, and how much bigger the gap is
# with lanes on
speed = lanes_on_off.pivot_table(index=["period", "window"], columns="route_id", values="avg_mph")
speed_gap = speed[COMPARISON].sub(speed["B41"]).unstack("window")
speed_gap = speed_gap.rename(columns={"lanes on": "gap_mph_lanes_on", "lanes off": "gap_mph_lanes_off"})
speed_gap["extra_gap_with_lanes_on"] = speed_gap["gap_mph_lanes_on"] - speed_gap["gap_mph_lanes_off"]
speed_gap = speed_gap.reset_index()
print()
print(COMPARISON, "minus B41 average speed (mph). A bigger gap with lanes on points to the lanes:")
print(speed_gap.round(2).to_string())

# Where the B41 has any bus lane on Flatbush Av (to check against the bus lane file)
b41_lanes = kept_segments[(kept_segments["route_id"] == "B41") & (kept_segments["lane_feet"] > 0)]
print()
print("B41 stop segments on Flatbush Av with a bus lane:")
print(b41_lanes[["period", "direction_id", "from_stop_name", "to_stop_name", "lane_share", "lane_feet",
                 "lane_type", "lane_hours"]].round(2).to_string())

corridor_file = METRICS_FOLDER + "/" + MAP_NAME + "_trips_with_lanes.xlsx"
with pd.ExcelWriter(corridor_file) as writer:
    corridor_summary.to_excel(writer, sheet_name="Summary", index=False)
    route_comparison.to_excel(writer, sheet_name="B41 vs " + COMPARISON, index=False)
    lanes_on_off.to_excel(writer, sheet_name="Lanes on vs off", index=False)
    speed_gap.to_excel(writer, sheet_name="Speed gap", index=False)
    stop_segments.to_excel(writer, sheet_name="Stop segments", index=False)
    corridor_lane_streets.to_excel(writer, sheet_name="Lane streets", index=False)
    corridor_trips.to_excel(writer, sheet_name="Trips", index=False)
print("Wrote", corridor_file)


# Step 5e: Save the speed comparison for the report (tables and a chart in figures/)
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
plt.rcParams.update({"axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "text.color": INK, "axes.grid": True, "grid.color": GRID, "axes.spines.top": False,
                     "axes.spines.right": False})
period_labels = {"Feb": "Feb 1-14 2025", "April": "Apr 1-14 2025"}

speed_table = route_comparison.copy()
speed_table["period"] = speed_table["period"].map(period_labels)
speed_table = speed_table.rename(columns={
    "period": "Period", "corridor": "Corridor", "route_id": "Route", "segments": "Stop segments",
    "total_miles": "Miles measured", "lane_miles": "Bus lane miles", "lane_pct": "% with bus lane",
    "avg_mph": "Average mph"})
speed_table.round(2).to_csv(os.path.join(FIGURES_FOLDER, NAME + "_speed.csv"), index=False)

window_table = lanes_on_off.copy()
window_table["period"] = window_table["period"].map(period_labels)
window_table = window_table.rename(columns={
    "period": "Period", "corridor": "Corridor", "route_id": "Route", "window": "Window",
    "bus_trips_over_segments": "Bus trips over segments", "lane_in_force_pct": "% of street with lane in force",
    "avg_mph": "Average mph"})
window_table.round(2).to_csv(os.path.join(FIGURES_FOLDER, NAME + "_speed_lanes_on_off.csv"), index=False)

gap_table = speed_gap.copy()
gap_table["period"] = gap_table["period"].map(period_labels)
gap_table = gap_table.rename(columns={
    "period": "Period", "gap_mph_lanes_on": COMPARE + " - Flatbush mph, lanes on",
    "gap_mph_lanes_off": COMPARE + " - Flatbush mph, lanes off", "extra_gap_with_lanes_on": "Extra gap with lanes on"})
gap_table.round(2).to_csv(os.path.join(FIGURES_FOLDER, NAME + "_speed_gap.csv"), index=False)

# Chart: average speed with lanes off and lanes on, one panel per period. If the lanes help, the comparison
# route's line should drop less (or rise more) than the Flatbush line from lanes off to lanes on.
fig, axes = plt.subplots(1, len(PERIODS), figsize=(10, 4.2), sharey=True)
for ax, period in zip(axes, PERIODS):
    rows = lanes_on_off[lanes_on_off["period"] == period]
    for corridor, color in CORRIDOR_COLORS.items():
        r = rows[rows["corridor"] == corridor].set_index("window").loc[["lanes off", "lanes on"], "avg_mph"]
        ax.plot([0, 1], r.values, color=color, marker="o", markersize=8, linewidth=2)
        ax.annotate(f"{corridor} {r.iloc[1]:.1f}", (1, r.iloc[1]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)
        ax.annotate(f"{r.iloc[0]:.1f}", (0, r.iloc[0]), xytext=(-8, 0), textcoords="offset points",
                    va="center", ha="right", fontsize=9, color=INK)
    extra = speed_gap.set_index("period").loc[period, "extra_gap_with_lanes_on"]
    ax.set_title(f"{period_labels[period]}   (extra gap with lanes on: {extra:+.2f} mph)", loc="left", fontsize=10)
    ax.set_xticks([0, 1], ["Lanes off", "Lanes on"])
    ax.set_xlim(-0.35, 1.75)
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("Average speed (mph)")
fig.suptitle(f"{TITLE}: average speed on the corridor street", x=0.01, ha="left", fontsize=13, weight="bold")
fig.text(0.01, -0.06, f"Lanes on = {LANES_ON_TEXT}. Local buses only (B41 Limited left out). Speed = straight-line "
         "miles between stops / median time,\nadded up over the stop segments on Flatbush Av / " + COMPARE
         + " (first and last segment of each trip, and the new Oct 2025 Flatbush lane stretch, left out).",
         fontsize=8.5, color=MUTED)
fig.tight_layout()
fig.savefig(os.path.join(FIGURES_FOLDER, NAME + "_speed.png"), dpi=200, bbox_inches="tight")
plt.close(fig)


# Step 6: Model of B41 local trip speed on Flatbush Av
# What I predict: the average speed of each B41 local trip over its Flatbush Av stop segments (the same
# segments as the summary above: corridor street only, first and last segment of the trip and the new
# October lane stretch left out).
# What I predict it from:
#   - the hour the bus got to Flatbush Av, with a different pattern on weekdays and weekends
#   - the direction, also with its own pattern by hour (the rush-hour direction is slower)
#   - the speed of the last two B41 trips going the same way that had already finished Flatbush Av when this
#     bus started on it (the lag steps). That is what a dispatcher would know at that moment, so the model
#     never uses information from the future.
# I fit the model on February and test it on April, which the model has never seen.
route_segments = pd.concat(all_route_segments, ignore_index=True)
route_segments = route_segments.merge(model_segment_keys, on=["period", "segment_row"])
b41_segments = route_segments[route_segments["route_id"] == "B41"]

# One row per trip: total miles and seconds over its Flatbush Av segments
b41_speed = b41_segments.groupby(["period", "trip_uid", "direction_id", "service_date", "day_type"]).agg(
    feet=("segment_feet", "sum"),
    seconds=("travel_s", "sum"),
    enter_time=("from_arrival_time", "min"),   # when the bus got to the first Flatbush Av segment
    exit_time=("to_arrival_time", "max"),      # when it finished the last one
).reset_index()
b41_speed["mph"] = (b41_speed["feet"] / 5280) / (b41_speed["seconds"] / 3600)

# Keep trips that covered most of the usual Flatbush Av distance (GPS gaps can leave a trip with only a few
# segments), and drop impossible speeds from GPS mistakes
usual_feet = b41_speed.groupby(["period", "direction_id"])["feet"].transform("median")
full_trip = b41_speed["feet"].between(0.7 * usual_feet, 1.3 * usual_feet)
possible = b41_speed["mph"].between(2, 20)
print()
print("B41 trips for the model:", (full_trip & possible).sum(), "of", len(b41_speed),
      "(left out:", (~full_trip).sum(), "partial trips,", (full_trip & ~possible).sum(), "impossible speeds)")
b41_speed = b41_speed[full_trip & possible].copy()

local_enter = b41_speed["enter_time"].dt.tz_convert("America/New_York")
b41_speed["hour"] = local_enter.dt.hour
b41_speed["weekend"] = b41_speed["day_type"] != "weekday"
b41_speed["direction"] = b41_speed["direction_id"].map({0.0: "toward Downtown", 1.0: "toward Kings Plaza"})

# The lag steps: for each trip, the last two trips going the same way that had finished Flatbush Av before
# this trip started on it (within 90 minutes, so overnight gaps and the other period don't count)
finished = b41_speed[["direction_id", "exit_time", "mph"]].sort_values("exit_time")
finished = finished.rename(columns={"exit_time": "lag_exit_time", "mph": "lag1_mph"})
finished["lag2_mph"] = finished.groupby("direction_id")["lag1_mph"].shift(1)
b41_speed = pd.merge_asof(b41_speed.sort_values("enter_time"), finished, left_on="enter_time",
                          right_on="lag_exit_time", by="direction_id", allow_exact_matches=False,
                          tolerance=pd.Timedelta("90min"))
b41_speed["lag_minutes"] = (b41_speed["enter_time"] - b41_speed["lag_exit_time"]).dt.total_seconds() / 60
model_data = b41_speed.dropna(subset=["lag1_mph", "lag2_mph"]).copy()
print("Trips with two earlier trips to use as lags:", len(model_data), "of", len(b41_speed))

train = model_data[model_data["period"] == "Feb"]
test = model_data[model_data["period"] == "April"]
# The model can only predict hours it saw in February
test = test[test["hour"].isin(train["hour"].unique())].copy()
print("Training trips (Feb):", len(train), "| test trips (April):", len(test))


def errors(actual, predicted):
    miss = actual - predicted
    return {
        "Mean absolute error (mph)": miss.abs().mean(),
        "Root mean squared error (mph)": (miss ** 2).mean() ** 0.5,
        "R-squared": 1 - (miss ** 2).sum() / ((actual - actual.mean()) ** 2).sum(),
        "Average miss (mph)": miss.mean(),   # positive = April trips faster than predicted
    }


# Three models, from simplest to the full one, so I can see what each part adds
TIME_OF_DAY = "mph ~ C(hour) * weekend + C(hour) * C(direction)"
FULL = TIME_OF_DAY + " + lag1_mph + lag2_mph"
model_rows = [{"Model": "February average speed (no model)", "Training R-squared": 0.0,
               **errors(test["mph"], pd.Series(train["mph"].mean(), index=test.index))}]
fits = {}
for label, formula in [("Time of day, day type and direction", TIME_OF_DAY),
                       ("Time of day + last two trips (full model)", FULL)]:
    fits[label] = smf.ols(formula, data=train).fit()
    test["predicted_" + str(len(fits))] = fits[label].predict(test)
    model_rows.append({"Model": label, "Training R-squared": fits[label].rsquared,
                       **errors(test["mph"], test["predicted_" + str(len(fits))])})
model_results = pd.DataFrame(model_rows).round(3)
print()
print("B41 speed model, trained on February, tested on April:")
print(model_results.to_string(index=False))
model_results.to_csv(os.path.join(FIGURES_FOLDER, "b41_speed_model_test.csv"), index=False)
test["predicted_mph"] = test["predicted_2"]

# What drives B41 speed: one simpler model on both periods together, so each part has one number.
# Standard errors are clustered by service day, because trips on the same day share the same weather, traffic
# and events, so they are not independent.
explain = smf.ols("mph ~ C(hour) + weekend + C(direction) + C(period, Treatment('Feb')) + lag1_mph + lag2_mph",
                  data=model_data).fit(cov_type="cluster",
                                       cov_kwds={"groups": model_data["service_date"].factorize()[0]})
terms = {
    "C(period, Treatment('Feb'))[T.April]": "April (vs February)",
    "weekend[T.True]": "Weekend (vs weekday)",
    "C(direction)[T.toward Kings Plaza]": "Toward Kings Plaza (vs toward Downtown)",
    "lag1_mph": "Last finished trip's speed (per 1 mph)",
    "lag2_mph": "Trip before that (per 1 mph)",
}
low_high = explain.conf_int()
drivers = pd.DataFrame({
    "Term": list(terms.values()),
    "Effect on speed (mph)": [explain.params[t] for t in terms],
    "95% low": [low_high.loc[t, 0] for t in terms],
    "95% high": [low_high.loc[t, 1] for t in terms],
    "p-value": [explain.pvalues[t] for t in terms],
}).round(3)
print()
print("What drives B41 speed (both periods, hour of day held constant; R-squared", round(explain.rsquared, 3), "):")
print(drivers.to_string(index=False))
drivers.to_csv(os.path.join(FIGURES_FOLDER, "b41_speed_model_drivers.csv"), index=False)

# Chart: April observed vs predicted average speed by hour, for each direction (weekdays and weekends)
DAY_STYLES = {False: ("Weekdays", "-"), True: ("Weekends", "--")}
fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), sharey=True)
for ax, (direction, rows) in zip(axes, test.groupby("direction")):
    for weekend, (day_label, style) in DAY_STYLES.items():
        r = rows[rows["weekend"] == weekend].groupby("hour").agg(
            observed=("mph", "mean"), predicted=("predicted_mph", "mean"), trips=("mph", "size"))
        r = r[r["trips"] >= 10]   # hours with at least 10 trips
        ax.plot(r.index, r["observed"], color=INK, linestyle=style, marker="o", markersize=5, linewidth=2,
                label=f"{day_label}: observed")
        ax.plot(r.index, r["predicted"], color=CORRIDOR_COLORS["Flatbush Ave"], linestyle=style, marker="s",
                markersize=5, linewidth=2, label=f"{day_label}: predicted")
    ax.set_title(f"B41 local {direction}", loc="left", fontsize=11)
    ax.set_xticks(range(0, 24, 3))
    ax.xaxis.set_major_formatter(lambda h, _: f"{int(h) % 12 or 12}{'am' if h < 12 else 'pm'}")
    ax.set_xlabel("Hour the bus got to Flatbush Av")
axes[0].set_ylabel("Average speed on Flatbush Av (mph)")
axes[1].legend(frameon=False, loc="upper center", ncol=2, fontsize=9, handlelength=3.5)
full = model_results.iloc[-1]
fig.suptitle("B41 speed model: April 2025 observed vs predicted (model trained on February only)", x=0.01, ha="left",
             fontsize=13, weight="bold")
fig.text(0.01, -0.05, f"Full model on April trips: mean absolute error {full['Mean absolute error (mph)']:.2f} mph, "
         f"R-squared {full['R-squared']:.2f}. Hours with fewer than 10 trips left out. Local buses only.",
         fontsize=8.5, color=MUTED)
fig.tight_layout()
fig.savefig(os.path.join(FIGURES_FOLDER, "b41_speed_model.png"), dpi=200, bbox_inches="tight")
plt.close(fig)

# Save the trip-level predictions so I can look at them in Excel
predictions_file = METRICS_FOLDER + "/b41_speed_predictions.xlsx"
saved = test[["trip_uid", "service_date", "day_type", "direction", "hour", "feet", "mph", "lag1_mph", "lag2_mph",
              "lag_minutes", "predicted_mph"]].copy()
saved["miles"] = saved.pop("feet") / 5280
with pd.ExcelWriter(predictions_file) as writer:
    model_results.to_excel(writer, sheet_name="Test results", index=False)
    drivers.to_excel(writer, sheet_name="What drives speed", index=False)
    saved.to_excel(writer, sheet_name="April predictions", index=False)
print("Wrote", predictions_file)


# Step 7: How fast could the B41 be with a bus lane?
# The B41 has (almost) no bus lanes, so its own data can't show what a lane would do. Fulton St can: most of
# its lanes only work at the weekday peaks (westbound 7-10AM, eastbound 4-7PM), so the same Fulton stop
# segment is driven with its lane in force at some hours and not at others.
#
# 7a. The lane effect
# For every stop segment and hour, I take the average log travel time and the share of the segment that had a
# lane in force. Then I compare:
#   - each segment with itself at other hours (segment fixed effects: some blocks are always slower), and
#   - the other segments of the same route and direction at the same hour, day type and period (time slot
#     fixed effects: rush hour slows the whole route).
# What's left is how much faster a segment gets when its lane switches on, beyond what the rest of the route
# does at that hour. Lanes that never switch off (the Fulton Mall busway, the 158 ft at Grand Army Plaza) don't
# change, so they drop out and don't affect the estimate.
# Using log travel time makes the effect a percent: a coefficient of -0.10 means about 10% less travel time
# on a block that has a lane for its whole length.
lane_data = route_segments[route_segments["travel_s"] > 0].copy()
# Drop the slowest and fastest 1% of trips on each segment (GPS mistakes and detours)
by_segment = lane_data.groupby(["period", "segment_row"])["travel_s"]
low_cut = by_segment.transform(lambda s: s.quantile(0.01))
high_cut = by_segment.transform(lambda s: s.quantile(0.99))
lane_data = lane_data[lane_data["travel_s"].between(low_cut, high_cut)]
lane_data["log_time"] = np.log(lane_data["travel_s"])
lane_data["lane_share"] = lane_data["lane_feet_in_force"] / lane_data["segment_feet"]
lane_data["hour"] = lane_data["local_time"].dt.hour
lane_data["weekend"] = lane_data["local_time"].dt.dayofweek >= 5

cells = lane_data.groupby(["period", "route_id", "direction_id", "segment_row", "weekend", "hour"]).agg(
    log_time=("log_time", "mean"),
    lane_share=("lane_share", "mean"),
    trips=("log_time", "size"),
).reset_index()
cells = cells[cells["trips"] >= 5]   # cells with at least 5 buses
cells["segment"] = cells["period"] + "_" + cells["segment_row"].astype(str)
# Time slot = period, route, direction, day type and hour
cells["time_slot"] = (cells["period"] + "_" + cells["route_id"] + "_" + cells["direction_id"].astype(str) + "_"
                      + cells["weekend"].astype(str) + "_" + cells["hour"].astype(str))
# The same, but without route and direction, so the B41 is the comparison (used as a check below)
cells["time_slot_all_routes"] = cells["period"] + "_" + cells["weekend"].astype(str) + "_" + cells["hour"].astype(str)

# Segments whose lane switches on and off (these are the ones that tell us the effect)
lane_range = cells.groupby("segment")["lane_share"].agg(lambda s: s.max() - s.min())
switching = lane_range[lane_range > 0.1].index
print()
print("Stop segments whose bus lane switches on and off:", len(switching), "of", cells["segment"].nunique(),
      "| routes:", sorted(cells.loc[cells["segment"].isin(switching), "route_id"].unique()))


def demean(df, columns, groups, weights, rounds=200):
    # Take out both sets of fixed effects by subtracting the (bus-weighted) average of each segment, then of
    # each time slot, over and over until nothing changes. This gives the same lane coefficient as putting a
    # dummy for every segment and time slot in the regression, but leaves only one number to estimate, so the
    # clustered standard errors can be computed.
    out = df[columns].copy()
    for _ in range(rounds):
        biggest_change = 0.0
        for g in groups:
            means = (out.mul(weights, axis=0).groupby(df[g]).transform("sum")
                     .div(weights.groupby(df[g]).transform("sum"), axis=0))
            out = out - means
            biggest_change = max(biggest_change, means.abs().max().max())
        if biggest_change < 1e-10:
            break
    return out


def lane_effect(time_slot, label):
    # Weighted by how many buses are in each cell. Standard errors are clustered by stop segment, because
    # the cells of one segment share the same block, stops and signals.
    d = demean(cells, ["log_time", "lane_share"], ["segment", time_slot], cells["trips"])
    fit = smf.wls("log_time ~ lane_share - 1", data=d, weights=cells["trips"]).fit(
        cov_type="cluster", cov_kwds={"groups": cells["segment"].factorize()[0]})
    coef = fit.params["lane_share"]
    low, high = fit.conf_int().loc["lane_share"]
    return {
        "Comparison": label,
        "Coefficient (log travel time)": coef,
        "Change in travel time with a lane": np.exp(coef) - 1,
        "95% low": np.exp(low) - 1,
        "95% high": np.exp(high) - 1,
        "p-value": fit.pvalues["lane_share"],
        "Speed multiplier": np.exp(-coef),   # speed with a lane / speed without, for a block fully covered
        "Speed multiplier low": np.exp(-high),
        "Speed multiplier high": np.exp(-low),
    }


lane_effects = pd.DataFrame([
    lane_effect("time_slot", "Same route and direction at the same hour (main)"),
    lane_effect("time_slot_all_routes", "Both routes at the same hour (Flatbush as the comparison)"),
])
print("Effect of a bus lane in force on travel time (a block fully covered by the lane):")
print(lane_effects.round(3).to_string(index=False))
lane_effects.round(4).to_csv(os.path.join(FIGURES_FOLDER, "b41_lane_effect.csv"), index=False)

# 7b. Potential B41 speeds with a bus lane
# Start from the Step 6 model's prediction for each April B41 trip (the B41 as it is: almost no lanes), and
# give the trip a lane on all of its measured Flatbush Av segments. While the lane is in force, travel time
# drops by the lane effect from 7a (the main estimate), so speed goes up by the speed multiplier.
# Two scenarios for when the lane is in force:
#   - weekday peaks, 7-10AM and 4-7PM (Fulton St's hours, which is where the effect was measured)
#   - weekdays 7AM-7PM (the hours most NYC bus lanes work)
# The effect was measured at the peaks, so using it at midday assumes a lane helps as much then.
main_effect = lane_effects.iloc[0]
SCENARIOS = {
    "Weekday peaks (7-10AM, 4-7PM)": [(7, 10), (16, 19)],
    "Weekdays 7AM-7PM": [(7, 19)],
}


def in_hours(hours, windows):
    result = hours < 0   # all False to start
    for start, end in windows:
        result = result | ((hours >= start) & (hours < end))
    return result


potential = test.copy()
potential["miles"] = potential["feet"] / 5280
potential["minutes_no_lane"] = potential["miles"] / potential["predicted_mph"] * 60
for scenario, windows in SCENARIOS.items():
    lane_on = ~potential["weekend"] & in_hours(potential["hour"], windows)
    for suffix, multiplier in [("", main_effect["Speed multiplier"]),
                               (" low", main_effect["Speed multiplier low"]),
                               (" high", main_effect["Speed multiplier high"])]:
        potential[scenario + suffix] = potential["predicted_mph"] * np.where(lane_on, multiplier, 1.0)

# Table: average speed now and with a lane, for different times of the week (April 2025, B41 local)
TIME_WINDOWS = {
    "Weekday peaks (7-10AM, 4-7PM)": ~potential["weekend"] & in_hours(potential["hour"], [(7, 10), (16, 19)]),
    "Weekday midday (10AM-4PM)": ~potential["weekend"] & in_hours(potential["hour"], [(10, 16)]),
    "Weekdays 7AM-7PM": ~potential["weekend"] & in_hours(potential["hour"], [(7, 19)]),
    "All trips (whole week)": potential["hour"] >= 0,
}
potential_rows = []
for scenario in SCENARIOS:
    for window, rows in TIME_WINDOWS.items():
        p = potential[rows]
        with_lane = p[scenario]
        minutes_with_lane = p["miles"] / with_lane * 60
        potential_rows.append({
            "Lane in force": scenario,
            "Trips at": window,
            "B41 trips": len(p),
            "Observed mph": p["mph"].mean(),
            "Predicted mph, no lane": p["predicted_mph"].mean(),
            "Predicted mph, with lane": with_lane.mean(),
            "Range low": p[scenario + " low"].mean(),
            "Range high": p[scenario + " high"].mean(),
            "Change (mph)": with_lane.mean() - p["predicted_mph"].mean(),
            "Minutes saved per trip": (p["minutes_no_lane"] - minutes_with_lane).mean(),
            "Trip minutes, no lane": p["minutes_no_lane"].mean(),
        })
potential_speeds = pd.DataFrame(potential_rows).round(2)
print()
print("Potential B41 speeds on Flatbush Av with a Fulton-style bus lane (April 2025 trips):")
print(potential_speeds.to_string(index=False))
potential_speeds.to_csv(os.path.join(FIGURES_FOLDER, "b41_speeds_with_lane.csv"), index=False)

# Chart: April weekday B41 speed by hour, as it is and with a lane in force 7AM-7PM
SHOWN = "Weekdays 7AM-7PM"
WITH_LANE_COLOR = CORRIDOR_COLORS[COMPARE]   # the lane effect comes from Fulton St
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
weekday_trips = potential[~potential["weekend"]]
for ax, (direction, rows) in zip(axes, weekday_trips.groupby("direction")):
    r = rows.groupby("hour").agg(observed=("mph", "mean"), no_lane=("predicted_mph", "mean"),
                                 with_lane=(SHOWN, "mean"), low=(SHOWN + " low", "mean"),
                                 high=(SHOWN + " high", "mean"), trips=("mph", "size"))
    r = r[r["trips"] >= 10]
    lane_hours = r[in_hours(r.index.to_series(), SCENARIOS[SHOWN])]
    ax.axvspan(7, 19, color="#f0efec", zorder=0)
    ax.plot(r.index, r["observed"], color=INK, marker="o", markersize=5, linewidth=0, label="Observed (April 2025)")
    ax.plot(r.index, r["no_lane"], color=CORRIDOR_COLORS[FLATBUSH], linewidth=2, label="Predicted, as it is (no lane)")
    ax.fill_between(lane_hours.index, lane_hours["low"], lane_hours["high"], color=WITH_LANE_COLOR, alpha=0.2,
                    linewidth=0)
    ax.plot(lane_hours.index, lane_hours["with_lane"], color=WITH_LANE_COLOR, linewidth=2,
            label="Predicted with a bus lane (95% range shaded)")
    ax.set_title(f"B41 local {direction}, weekdays", loc="left", fontsize=11)
    ax.set_xticks(range(0, 24, 3))
    ax.xaxis.set_major_formatter(lambda h, _: f"{int(h) % 12 or 12}{'am' if h < 12 else 'pm'}")
    ax.set_xlabel("Hour the bus got to Flatbush Av (shaded = lane in force)")
axes[0].set_ylabel("Average speed on Flatbush Av (mph)")
axes[1].legend(frameon=False, loc="upper center", fontsize=9)
gain = potential_speeds[(potential_speeds["Lane in force"] == SHOWN)
                        & (potential_speeds["Trips at"] == "Weekdays 7AM-7PM")].iloc[0]
fig.suptitle("How fast could the B41 be with a bus lane on Flatbush Av?", x=0.01, ha="left", fontsize=13,
             weight="bold")
fig.text(0.01, -0.06, f"Lane effect measured on Fulton St segments when their lane switches on: "
         f"{main_effect['Change in travel time with a lane']:.1%} travel time (95% range "
         f"{main_effect['95% low']:.1%} to {main_effect['95% high']:.1%}). Applied to the whole measured Flatbush Av "
         f"corridor, weekdays 7AM-7PM:\n{gain['Predicted mph, no lane']:.2f} -> {gain['Predicted mph, with lane']:.2f} "
         f"mph on average, about {gain['Minutes saved per trip']:.1f} minutes saved per trip. Hours with fewer than "
         "10 trips left out.", fontsize=8.5, color=MUTED)
fig.tight_layout()
fig.savefig(os.path.join(FIGURES_FOLDER, "b41_speeds_with_lane.png"), dpi=200, bbox_inches="tight")
plt.close(fig)
