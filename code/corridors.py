# Which route the B41 local on Flatbush Ave is compared with. flatbush_vs_fulton.py and predict_otp.py both
# read this, so switching COMPARISON switches every table, chart, map and file name.
#   "B25" = Fulton St (used in the final report). Its lanes work at the weekday peaks: westbound 7-10AM,
#           eastbound 4-7PM (one short eastbound piece from 2PM), plus the 24-hour Fulton Mall busway downtown.
#   "B46" = Utica Ave. Its lanes work weekdays 7AM-7PM, both directions, on most of the street.
COMPARISON = "B25"

_SETTINGS = {
    "B25": {
        "corridor": "Fulton St",
        "street": "FULTON ST",                 # as the stop names write it ("OLD FULTON ST" does not count)
        "map_routes": "B25 (shown), B26",
        "lane_hours": [(7, 10), (16, 19)],     # weekday hours when Fulton St lanes are in force
        "lanes_on_text": "weekday peaks, 7-10AM and 4-7PM",
        "file_part": "fulton",
    },
    "B46": {
        "corridor": "Utica Ave",
        "street": "UTICA AV",
        "map_routes": "B46 local (shown), B46 SBS",
        "lane_hours": [(7, 19)],
        "lanes_on_text": "weekdays 7AM-7PM",
        "file_part": "utica",
    },
}
_s = _SETTINGS[COMPARISON]

FLATBUSH = "Flatbush Ave"
COMPARE = _s["corridor"]                               # "Fulton St"
ROUTES = {"B41": FLATBUSH, COMPARISON: COMPARE}        # route_id -> corridor name
CORRIDOR_STREETS = {"B41": "FLATBUSH AV", COMPARISON: _s["street"]}
CORRIDOR_COLORS = {FLATBUSH: "#2a78d6", COMPARE: "#eb6834"}
MAP_ROUTES = {"B41": "B41", COMPARISON: _s["map_routes"]}
TITLE = f"{FLATBUSH} vs {COMPARE}"                     # "Flatbush Ave vs Fulton St"
NAME = f"flatbush_vs_{_s['file_part']}"                # output file names: figures/feb_flatbush_vs_fulton_summary.png
MAP_NAME = f"flatbush_{_s['file_part']}"               # figures/feb_flatbush_fulton_map.html
LANE_HOURS = _s["lane_hours"]
LANES_ON_TEXT = _s["lanes_on_text"]


def lane_window(local_times):
    # "lanes on" = Monday-Friday during LANE_HOURS (when the comparison street's lanes are in force);
    # everything else is "lanes off". The same clock hours are used for both routes, so the B41 (almost no
    # lanes) shows what the time of day does on its own.
    # For Fulton St only one direction has a lane at each peak, so "lanes on" includes buses going the other way;
    # that makes the Fulton estimate smaller than the effect on the lane direction alone.
    hour = local_times.dt.hour
    in_hours = hour < 0   # all False to start
    for start, end in LANE_HOURS:
        in_hours = in_hours | ((hour >= start) & (hour < end))
    is_weekday = local_times.dt.dayofweek < 5
    return (is_weekday & in_hours).map({True: "lanes on", False: "lanes off"})
