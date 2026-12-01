import pandas as pd
import statsmodels.api as sm

# Run this from the main project folder (Bus-Lane-Reliability-in-NYC), like the other scripts

# Show all the columns when I print a table
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

# File paths
LANES_FILE = "data/Comparison Periods/NYC_buslanesegments.xlsx"
METRICS_FOLDER = "data/Comparison Periods/Metrics"
STATIC_FOLDER = "data/Comparison Periods/GTFS Static data"

# Periods that have a brooklyn_trips.parquet file
PERIODS = ["Feb", "April", "October"]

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


# Step 5c: A smaller Excel file with only Flatbush Ave (B41) and Fulton St (B25)
corridors = {"B41": "Flatbush Ave", "B25": "Fulton St"}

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
print("Flatbush vs Fulton:")
print(corridor_summary.round(2))

# Which bus lane streets each corridor got matched to (so I can check the join)
corridor_lane_streets = route_lanes[route_lanes["route_id"].isin(corridors.keys())].copy()
corridor_lane_streets["corridor"] = corridor_lane_streets["route_id"].map(corridors)
corridor_lane_streets["lane_miles"] = corridor_lane_streets["lane_feet"] / 5280
print()
print("Bus lane streets matched to each corridor (October stop file):")
print(corridor_lane_streets.round(2))

# Step 5d: Which stop-to-stop segments of B41 and B25 have a bus lane and which don't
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


# Extra room around the box between two stops, in degrees (about 100 feet)
BOX_PADDING = 0.0003

# New center-running lanes opened on Flatbush Ave near Atlantic Av on Oct 2, 2025, and the GPS feed
# reports the stops there in a strange order in October (see check_october_flatbush.py).
# So I leave out B41 segments that touch these stops, in every period, so all periods match.
# direction 0 = toward Downtown, direction 1 = toward Kings Plaza
B41_NEW_LANE_STOPS = {
    0.0: ["308641", "303254", "901731"],   # Flatbush Av/Pacific St, Flatbush Av/Atlantic Av, Livingston St/Nevins St
    1.0: ["303294", "303295", "901500"],   # Livingston St/Nevins St, Flatbush Av/Atlantic Av, Flatbush Av/Dean St
}

all_stop_segments = []

for period in PERIODS:
    # Every time a B41 or B25 bus went from one stop to the next
    segments = pd.read_parquet(METRICS_FOLDER + "/" + period + "/brooklyn_segments.parquet",
                               filters=[("route_id", "in", list(corridors.keys()))])

    # Leave out the first and last segment of every trip.
    # They can include time the bus spends waiting at the end of the line, not just driving.
    segments = segments.sort_values(["trip_uid", "from_arrival_time"])
    segments["segment_number"] = segments.groupby("trip_uid").cumcount()
    segments["segments_in_trip"] = segments.groupby("trip_uid")["trip_uid"].transform("count")
    is_first = segments["segment_number"] == 0
    is_last = segments["segment_number"] == segments["segments_in_trip"] - 1
    segments = segments[~is_first & ~is_last]

    # One row per stop-to-stop segment, with how many times buses drove it and the median time
    stop_segments = segments.groupby(
        ["route_id", "direction_id", "from_stop_id", "from_stop_name", "to_stop_id", "to_stop_name"]).agg(
        times_driven=("trip_uid", "count"),
        median_travel_s=("travel_s", "median"),
    ).reset_index()

    # Only keep segments that buses drove at least 20 times (the rest are mostly GPS mistakes and detours)
    stop_segments = stop_segments[stop_segments["times_driven"] >= 20]

    # Add the stop locations
    stops = pd.read_csv(STATIC_FOLDER + "/" + period + "/mta_bus_stops.csv", dtype={"stop_id": str},
                        usecols=["stop_id", "stop_lat", "stop_lon"])
    from_stops = stops.rename(columns={"stop_id": "from_stop_id", "stop_lat": "from_lat", "stop_lon": "from_lon"})
    to_stops = stops.rename(columns={"stop_id": "to_stop_id", "stop_lat": "to_lat", "stop_lon": "to_lon"})
    stop_segments = stop_segments.merge(from_stops, on="from_stop_id", how="left")
    stop_segments = stop_segments.merge(to_stops, on="to_stop_id", how="left")

    # Check each stop segment for bus lanes
    lane_feet_list = []
    lane_hours_list = []
    lane_type_list = []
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

        lane_feet_list.append(matching_lanes["Shape_Leng"].sum())
        lane_hours_list.append(", ".join(matching_lanes["Hours"].dropna().unique()))
        lane_type_list.append(", ".join(matching_lanes["Lane_Type"].dropna().unique()))

    stop_segments["lane_feet"] = lane_feet_list
    stop_segments["lane_hours"] = lane_hours_list
    stop_segments["lane_type"] = lane_type_list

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

    stop_segments["period"] = period
    stop_segments["corridor"] = stop_segments["route_id"].map(corridors)
    all_stop_segments.append(stop_segments)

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

# Put the columns in an order that is easier to read
stop_segments = stop_segments[["period", "corridor", "route_id", "direction_id", "from_stop_name", "to_stop_name",
                               "lane_status", "lane_share", "lane_feet", "segment_feet", "lane_hours", "lane_type",
                               "times_driven", "median_travel_s", "median_mph", "left_out_new_oct_lane",
                               "from_stop_id", "to_stop_id", "from_lat", "from_lon", "to_lat", "to_lon"]]

# Summary: bus lane vs no bus lane segments for each corridor (without the new October lane stretch)
kept_segments = stop_segments[~stop_segments["left_out_new_oct_lane"]]
lane_status_summary = kept_segments.groupby(["period", "corridor", "lane_status"]).agg(
    segments=("from_stop_id", "count"),
    total_miles=("segment_feet", "sum"),
    total_median_s=("median_travel_s", "sum"),
).reset_index()
lane_status_summary["total_miles"] = lane_status_summary["total_miles"] / 5280
# Average speed = total distance / total time
lane_status_summary["avg_mph"] = lane_status_summary["total_miles"] / (lane_status_summary["total_median_s"] / 3600)
lane_status_summary = lane_status_summary.drop(columns="total_median_s")
print()
print("Bus lane vs no bus lane stop segments:")
print(lane_status_summary.round(2))

corridor_file = METRICS_FOLDER + "/flatbush_fulton_trips_with_lanes.xlsx"
with pd.ExcelWriter(corridor_file) as writer:
    corridor_summary.to_excel(writer, sheet_name="Summary", index=False)
    lane_status_summary.to_excel(writer, sheet_name="Lane vs no lane", index=False)
    stop_segments.to_excel(writer, sheet_name="Stop segments", index=False)
    corridor_lane_streets.to_excel(writer, sheet_name="Lane streets", index=False)
    corridor_trips.to_excel(writer, sheet_name="Trips", index=False)
print("Wrote", corridor_file)


# Step 6: Model (still to do)
# These are the lag steps from before. They need real column names once I pick what to predict.
# df = trips.sort_values("service_date").set_index("service_date")
# df["X_lag1"] = df["Predictor"].shift(1)
# df["X_lag2"] = df["Predictor"].shift(2)
# df_clean = df.dropna()
