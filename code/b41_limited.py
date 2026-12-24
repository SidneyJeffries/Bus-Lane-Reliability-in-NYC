# Find the B41 Limited trips.
# The B41 Limited runs under the same route_id as the B41 local, so the data doesn't label it. Limited buses skip
# about half of the Flatbush Av stops, and the feed never reports those stops for them, so their arrivals there
# are all filled in (estimated) by join_static_rt.py. Local buses have only a few filled-in stops.
#
# Steps:
#   1. Trips with more than 45% of their arrivals filled in are probably Limited.
#   2. For each direction, the local-only stops are the stops where those trips are filled in more than 95% of
#      the time and the other trips less than 50%. (Stop names differ by direction, and a stop can be a Limited
#      stop one way and local-only the other way.)
#   3. A trip is Limited if at least 90% of its arrivals at the local-only stops are filled in.
# In Feb and April 2025 this splits the trips cleanly: almost every trip is below 30% or above 90% at step 3.
import pandas as pd


def clean_stop_name(names):
    return names.str.replace(" / ", "/").str.replace(" /", "/")


def find_b41_limited(arrivals):
    # arrivals: one period's brooklyn_arrivals rows with trip_uid, route_id, direction_id, stop_name, filled.
    # Returns (set of B41 Limited trip_uids, DataFrame of local-only stops with direction_id and stop_name).
    a = arrivals[arrivals["route_id"] == "B41"][["trip_uid", "direction_id", "stop_name", "filled"]].copy()
    a["stop_name"] = clean_stop_name(a["stop_name"])
    a["filled"] = a["filled"].astype(float)

    # Step 1
    filled_share = a.groupby("trip_uid")["filled"].mean()
    probably_limited = filled_share[filled_share > 0.45].index
    probably_local = filled_share[filled_share < 0.2].index

    # Step 2
    a["group"] = None
    a.loc[a["trip_uid"].isin(probably_limited), "group"] = "limited"
    a.loc[a["trip_uid"].isin(probably_local), "group"] = "local"
    by_stop = a.dropna(subset=["group"]).groupby(["direction_id", "stop_name", "group"])["filled"].mean().unstack()
    local_only = by_stop[(by_stop["limited"] > 0.95) & (by_stop["local"] < 0.5)].reset_index()
    local_only = local_only[["direction_id", "stop_name"]]

    # Step 3
    at_local_only = a.merge(local_only, on=["direction_id", "stop_name"])
    share_at_local_only = at_local_only.groupby("trip_uid")["filled"].mean()
    limited_trips = set(share_at_local_only[share_at_local_only >= 0.9].index)
    return limited_trips, local_only
