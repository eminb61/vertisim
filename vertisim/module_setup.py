from .vertiport_layout_creator import VertiportLayout
from .configurator import VertiportConfig, TaxiOperationsConfig
from .airspace_creator import AirspaceCreator
from .airspace import Airspace
from .utils.read_files import read_input_file
from collections import defaultdict
from typing import Dict, List


# Coordinate DataFrames carried by a VertiportLayout that must be relocated when
# the layout (defined at some reference site in the xlsx) is anchored at a
# different real vertiport location.
_LAYOUT_COORD_ATTRS = [
    'fato_lat_lngs', 'approach_fix_lat_lng', 'departure_fix_lat_lng',
    'park_lat_lngs', 'inters_lat_lngs', 'vert_door_lat_lngs', 'waiting_room_lat_lngs',
]


def _anchor_layout_to_network(layout, target_lat, target_lon):
    """Translate every lat/lon in the layout so its FATO sits at (target_lat,
    target_lon). Internal geometry (taxi distances etc.) is preserved; only the
    absolute location changes. Without this, reusing an SFO/SJ layout sheet for a
    different vertiport flies the SFO/SJ geometry (wrong flight distance)."""
    fato = getattr(layout, 'fato_lat_lngs', None)
    if fato is None or 'fato_lat' not in fato.columns:
        return
    dlat = target_lat - fato['fato_lat'].iloc[0]
    dlon = target_lon - fato['fato_lon'].iloc[0]
    if abs(dlat) < 1e-9 and abs(dlon) < 1e-9:
        return
    for attr in _LAYOUT_COORD_ATTRS:
        df = getattr(layout, attr, None)
        if df is None or not hasattr(df, 'columns'):
            continue
        for col in df.columns:
            cl = col.lower()
            if cl.endswith('lat'):
                df[col] = df[col] + dlat
            elif cl.endswith('lon') or cl.endswith('lng'):
                df[col] = df[col] + dlon


def create_vertiport_layouts(network_and_demand: Dict, output_folder_path: str, flush_cache: bool) -> Dict:
    layout_file_path = network_and_demand['vertiport_layout_file_path']
    # Network vertiport coordinates to anchor each layout at its true location.
    net_coords = {}
    try:
        net = read_input_file(file_path=network_and_demand['vertiport_network_file_path'])
        for _, r in net.iterrows():
            net_coords[r['origin_vertiport_id']] = (r['o_vert_lat'], r['o_vert_lon'])
    except Exception:
        net_coords = {}
    vertiport_layouts = defaultdict(dict)
    for vertiport_id, vertiport_data in network_and_demand['vertiports'].items():
        layout = vertiport_data['layout']
        vertiport_layout = VertiportLayout(file_path=layout_file_path,
                                           layout_type=layout,
                                           vertiport_id=vertiport_id,
                                           output_folder_path=output_folder_path,
                                           flush_cache=flush_cache)
        if vertiport_id in net_coords:
            _anchor_layout_to_network(vertiport_layout, *net_coords[vertiport_id])
        vertiport_layouts[vertiport_id] = vertiport_layout
    return vertiport_layouts

def create_airspace_layout(env: object, 
                            vertiports: Dict, 
                            vertiport_distances, 
                            airspace_params) -> AirspaceCreator:
    # Create the airspace layout
    airspace_creator = AirspaceCreator(vertiports=vertiports,
                                       airspace_params=airspace_params,
                                       vertiport_distances=vertiport_distances,
                                       cruise_altitude=airspace_params['cruise_altitude'])
    return Airspace(env=env,
                    holding_unit_capacity=airspace_params['holding_unit_capacity'],
                    airlink_capacity=airspace_params['airlink_capacity'],
                    airlink_segment_length_mile_miles=airspace_params['airlink_segment_length_mile'],
                    waypoint_ids=airspace_creator.waypoint_ids,
                    waypoint_locations=airspace_creator.waypoint_locations,
                    flight_directions=airspace_creator.flight_directions)


def vertiport_config(env: object,
                     vertiports: dict,
                     vertiport_layouts: dict,
                     vertiport_ids: list,
                     network_and_demand: dict,
                     aircraft_capacity: int,
                     pax_waiting_time_threshold: int,
                     num_waiting_time_bins: int) -> dict:
    
    return {vertiport_id: VertiportConfig(env=env,
                                          vertiport_id=vertiport_id,
                                          vertiport_data=vertiport_data,
                                          vertiport_layout=vertiport_layouts[vertiport_id],
                                          vertiport_ids=vertiport_ids,
                                          network_and_demand=network_and_demand,
                                          aircraft_capacity=aircraft_capacity,
                                          pax_waiting_time_threshold=pax_waiting_time_threshold,
                                          num_waiting_time_bins=num_waiting_time_bins)
                for vertiport_id, vertiport_data in vertiports.items()
            }

def set_taxi_operations_config(is_simultaneous_taxi_and_take_off_allowed) -> TaxiOperationsConfig:
    TaxiOperationsConfig.is_simultaneous_taxi_and_take_off_allowed = is_simultaneous_taxi_and_take_off_allowed
    return TaxiOperationsConfig