"""
Approximate hub positions for the map, written to data/hub_locations.csv.

The feed has no coordinates, but most facility codes contain a postcode (IND712311AAA) and names
start with a city and area (Kolkata_Dankuni_HB). Both are looked up in the GeoNames postcode file
(https://www.geonames.org, CC BY 4.0). Codes sometimes carry another city's postcode and GeoNames
points can be misplaced, so among the places that match, the one that best fits the feed's road
distances to neighbouring hubs is used. A hub that still contradicts them is left out: a straight
line cannot be longer than the road.

Run once after downloading https://download.geonames.org/export/zip/IN.zip.
Authored and engineered by Manish Kumar Desireddi.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import argparse
import io
import re
import zipfile

import numpy as np
import polars as pl

from src.config import settings
from src.data.pipeline import HUB_LOCATIONS_CSV, load_hubs

# A place covers an area, so its point can be this far from the hub before it counts as wrong.
TOLERANCE_KM = 25.0
# Typical road length over straight-line distance; only ranks the candidates of one hub.
DETOUR = 1.3
# One wrong neighbour must not outvote the others.
MAX_MISFIT_KM = 100.0
# A name is weaker evidence than a postcode, so it needs this many road distances to agree.
MIN_LEGS_BY_NAME = 2
ROUNDS = 10
EARTH_DIAMETER_KM = 12742.0
STATE_SPELLING = {"Orissa": "Odisha"}

Points = np.ndarray  # (n, 2) latitude, longitude in degrees


def distance_km(a: Points, b: Points) -> np.ndarray:
    a, b = np.radians(a), np.radians(b)
    h = (
        np.sin((a[..., 0] - b[..., 0]) / 2) ** 2
        + np.cos(a[..., 0]) * np.cos(b[..., 0]) * np.sin((a[..., 1] - b[..., 1]) / 2) ** 2
    )
    return EARTH_DIAMETER_KM * np.arcsin(np.sqrt(h))


def load_places(archive: Path) -> pl.DataFrame:
    with zipfile.ZipFile(archive) as z:
        return pl.read_csv(
            io.BytesIO(z.read("IN.txt")), separator="\t", has_header=False, quote_char=None,
            columns=[1, 2, 3, 5, 9, 10], schema_overrides={"column_2": pl.String},
            new_columns=["postcode", "place", "state", "district", "latitude", "longitude"],
        )


def load_road_legs(csv_path: Path) -> Dict[str, List[Tuple[str, float]]]:
    legs = (
        pl.scan_csv(csv_path)
        .select(a="source_center", b="destination_center", road_km="osrm_distance")
        .filter(pl.col("a") != pl.col("b"))
        .group_by("a", "b").agg(pl.col("road_km").max()).sort("a", "b")
        .collect()
    )
    neighbours: Dict[str, List[Tuple[str, float]]] = {}
    for a, b, road_km in legs.iter_rows():
        neighbours.setdefault(a, []).append((b, road_km))
        neighbours.setdefault(b, []).append((a, road_km))
    return neighbours


def find_candidates(hubs: pl.DataFrame, places: pl.DataFrame) -> Tuple[Dict[str, Points], Dict[str, Points]]:
    """Places sharing the hub's postcode, and places in its state sharing its city or area name."""
    def grouped(frame: pl.DataFrame, keys: List[str]) -> Dict[tuple, Points]:
        return {
            key: part.select("latitude", "longitude").unique(maintain_order=True).to_numpy()
            for key, part in frame.group_by(keys, maintain_order=True)
        }

    by_postcode = grouped(places, ["postcode"])
    names = pl.concat([places.select("state", name=c, latitude="latitude", longitude="longitude") for c in ("place", "district")])
    by_name = grouped(names.with_columns(pl.col("name").str.to_lowercase()), ["state", "name"])

    postcode_points, name_points = {}, {}
    for node, name in hubs.iter_rows():
        points = by_postcode.get((node[3:9],))
        if points is not None:
            # The middle of the postcode is the default when nothing favours one place.
            postcode_points[node] = np.vstack([np.median(points, axis=0), points])
        match = re.fullmatch(r"(.*?)\s*\((.*)\)", name or "")
        if match:
            state = STATE_SPELLING.get(match[2], match[2])
            found = [by_name[(state, w.lower())] for w in match[1].split("_")[:2] if (state, w.lower()) in by_name]
            if found:
                name_points[node] = np.vstack(found)
    return postcode_points, name_points


def fit_positions(neighbours, postcode_points: Dict[str, Points], name_points: Dict[str, Points]) -> Dict[str, Points]:
    position = {node: points[0] for node, points in postcode_points.items()}

    def best(node: str) -> Optional[Points]:
        known = [(position[other], road_km) for other, road_km in neighbours.get(node, []) if other in position]
        options = [postcode_points[node]] if node in postcode_points else []
        if node in name_points and len(known) >= MIN_LEGS_BY_NAME:
            options.append(name_points[node])
        if not options:
            return None
        points = np.vstack(options)
        if not known:
            return points[0]
        others, road_km = np.array([p for p, _ in known]), np.array([km for _, km in known])
        misfit = np.abs(distance_km(points[:, None, :], others[None, :, :]) * DETOUR - road_km)
        return points[np.minimum(misfit, MAX_MISFIT_KM).mean(axis=1).argmin()]

    nodes = sorted(set(postcode_points) | set(name_points))
    for _ in range(ROUNDS):
        moved = False
        for node in nodes:
            point = best(node)
            if point is not None and (node not in position or not np.array_equal(point, position[node])):
                position[node], moved = point, True
        if not moved:
            break
    return position


def drop_contradicted(neighbours, position: Dict[str, Points]) -> Dict[str, Points]:
    """Removes the hub behind the largest share of impossible legs until none is left."""
    kept = dict(position)
    impossible: Dict[str, Dict[str, float]] = {}
    for node, point in kept.items():
        for other, road_km in neighbours.get(node, []):
            if other in kept:
                excess = float(distance_km(point, kept[other])) - road_km
                if excess > TOLERANCE_KM:
                    impossible.setdefault(node, {})[other] = excess
    while impossible:
        worst = max(impossible, key=lambda n: (
            len(impossible[n]) / len(neighbours[n]), len(impossible[n]), sum(impossible[n].values()), n,
        ))
        for other in impossible.pop(worst):
            impossible[other].pop(worst)
            if not impossible[other]:
                del impossible[other]
        del kept[worst]
    return kept


def locate_hubs(archive: Path, csv_path: Path) -> pl.DataFrame:
    hubs = load_hubs(csv_path)
    neighbours = load_road_legs(csv_path)
    position = fit_positions(neighbours, *find_candidates(hubs, load_places(archive)))
    kept = drop_contradicted(neighbours, position)
    print(f"{len(hubs)} hubs: {len(position)} matched a place, {len(position) - len(kept)} contradicted, {len(kept)} kept")
    return pl.DataFrame(
        [(node, round(float(lat), 4), round(float(lon), 4)) for node, (lat, lon) in sorted(kept.items())],
        schema=["node_id", "latitude", "longitude"], orient="row",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hub positions from GeoNames postcodes")
    parser.add_argument("archive", type=Path, help="IN.zip from download.geonames.org/export/zip")
    locate_hubs(parser.parse_args().archive, settings.raw_csv_path).write_csv(HUB_LOCATIONS_CSV)
