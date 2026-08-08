#!/usr/bin/env python3
"""
Calculate V4 station-compatible rail-track exposure for the global metro workflow.

V4 is defined at the flood administrative analysis-unit level as:

    track_km_per_station = total_track_km / station_count

    v4_track_exposure =
        min(log1p(track_km_per_station) / log1p(P99_positive_track_km_per_station), 1)

The script first estimates total OSM railway length in each Roger flood
analysis unit, combines it with station counts in the same unit, then attaches
that layer to each Roger scenario CSV. Scenario-specific inundated-area
fractions and exposed lengths are still exported as diagnostics, but the V4
index used by FR_calculation_glb.py represents total track exposure per station.
"""

from __future__ import annotations

import re
import pickle
import warnings
import os
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Geod
from shapely.geometry import box

warnings.filterwarnings("ignore")


WORKFLOW_DIR = Path(__file__).resolve().parent
BASE_PATH = Path(os.environ.get('GLOBAL_RAIL_DATA_DIR', WORKFLOW_DIR / 'data'))
ROGER_DIR = BASE_PATH / "data" / "process" / "flood" / "global" / "Roger2025_process"
ADMIN_SHP = ROGER_DIR / "all.shp"
RAIL_CATEG_DIR = BASE_PATH / "data" / "process" / "rail" / "OSM_process" / "categ"
OUTPUT_DIR = BASE_PATH / "results" / "track_exposure"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"

RAILWAY_FOLDERS = {
    "ag": RAIL_CATEG_DIR / "railways_ag",
    "elv": RAIL_CATEG_DIR / "railways_elv",
    "ug": RAIL_CATEG_DIR / "railways_ug",
}
EXACT_LINE_CLIPPING = os.environ.get("GLOBAL_METRO_V4_EXACT_LINE_CLIP", "").strip().lower() in {
    "1",
    "true",
    "yes",
    "y",
}

TRACK_LENGTH_CSV = OUTPUT_DIR / "track_length_by_admin_shapeID.csv"
TRACK_LENGTH_PKL = CHECKPOINT_DIR / "track_length_by_admin_shapeID.pkl"
STATION_ADMIN_CSV = OUTPUT_DIR / "station_admin_shapeID.csv"
V4_SCENARIO_PKL = CHECKPOINT_DIR / "v4_track_exposure_by_scenario.pkl"
V4_SCENARIO_CSV = OUTPUT_DIR / "v4_track_exposure_by_scenario.csv"
V4_META_TXT = OUTPUT_DIR / "v4_track_exposure_metadata.txt"

GEOD = Geod(ellps="WGS84")


@dataclass(frozen=True)
class TrackFile:
    path: Path
    track_type: str
    country_hint: str


def _standardize_country_name(path: Path, track_type: str) -> str:
    suffix = f"_railways_{track_type}"
    stem = path.stem
    if stem.endswith(suffix):
        stem = stem[: -len(suffix)]
    return stem.replace("_", " ").strip()


def _safe_read_admin() -> gpd.GeoDataFrame:
    if not ADMIN_SHP.exists():
        raise FileNotFoundError(f"Admin boundary file not found: {ADMIN_SHP}")
    admin = gpd.read_file(
        ADMIN_SHP,
        columns=["shapeID", "shapeName", "country", "shapeGroup", "level", "Atot_km2", "geometry"],
    )
    if admin.crs is None:
        admin = admin.set_crs("EPSG:4326")
    else:
        admin = admin.to_crs("EPSG:4326")
    admin = admin[admin.geometry.notna() & ~admin.geometry.is_empty].copy()
    admin["admin_area_km2"] = pd.to_numeric(admin.get("Atot_km2"), errors="coerce")
    return admin


def _iter_track_files() -> list[TrackFile]:
    files: list[TrackFile] = []
    for track_type, folder in RAILWAY_FOLDERS.items():
        if not folder.exists():
            print(f"[WARNING] Missing rail folder: {folder}")
            continue
        for path in sorted(folder.glob("*.shp")):
            files.append(
                TrackFile(
                    path=path,
                    track_type=track_type,
                    country_hint=_standardize_country_name(path, track_type),
                )
            )
    return files


def _geometry_length_km(geometry) -> float:
    if geometry is None or geometry.is_empty:
        return 0.0
    try:
        length_m = abs(GEOD.geometry_length(geometry))
    except Exception:
        length_m = 0.0
    return float(length_m) / 1000.0


def _admin_subset_for_track_file(admin: gpd.GeoDataFrame, rail_gdf: gpd.GeoDataFrame, country_hint: str) -> gpd.GeoDataFrame:
    country_mask = admin["country"].astype(str).str.casefold() == country_hint.casefold()
    subset = admin.loc[country_mask].copy()
    if not subset.empty:
        return subset

    minx, miny, maxx, maxy = rail_gdf.total_bounds
    bbox = box(minx, miny, maxx, maxy)
    subset = admin.loc[admin.intersects(bbox)].copy()
    if subset.empty:
        print(f"  [WARNING] No admin polygons matched {country_hint}; track file skipped.")
    else:
        print(f"  [INFO] Country-name match failed for {country_hint}; using bbox admin subset ({len(subset)} polygons).")
    return subset


def _calculate_lengths_for_file(track_file: TrackFile, admin: gpd.GeoDataFrame) -> pd.DataFrame:
    try:
        rail = gpd.read_file(track_file.path, columns=[])
    except Exception as exc:
        print(f"  [WARNING] Could not read {track_file.path.name}: {exc}")
        return pd.DataFrame(columns=["shapeID", "track_type", "total_track_km"])

    if rail.empty:
        return pd.DataFrame(columns=["shapeID", "track_type", "total_track_km"])
    if rail.crs is None:
        rail = rail.set_crs("EPSG:4326")
    else:
        rail = rail.to_crs("EPSG:4326")
    rail = rail[rail.geometry.notna() & ~rail.geometry.is_empty].copy()
    if rail.empty:
        return pd.DataFrame(columns=["shapeID", "track_type", "total_track_km"])

    admin_sub = _admin_subset_for_track_file(admin, rail, track_file.country_hint)
    if admin_sub.empty:
        return pd.DataFrame(columns=["shapeID", "track_type", "total_track_km"])

    if not EXACT_LINE_CLIPPING:
        rail["total_track_km"] = rail.geometry.map(_geometry_length_km)
        rail = rail[rail["total_track_km"] > 0].copy()
        if rail.empty:
            return pd.DataFrame(columns=["shapeID", "track_type", "total_track_km"])

        points = gpd.GeoDataFrame(
            rail[["total_track_km"]].copy(),
            geometry=rail.geometry.representative_point(),
            crs="EPSG:4326",
        )
        try:
            joined = gpd.sjoin(
                points,
                admin_sub[["shapeID", "geometry"]],
                how="inner",
                predicate="within",
            )
        except Exception as exc:
            print(f"  [WARNING] Segment-point join failed for {track_file.path.name}: {exc}", flush=True)
            return pd.DataFrame(columns=["shapeID", "track_type", "total_track_km"])

        if joined.empty:
            return pd.DataFrame(columns=["shapeID", "track_type", "total_track_km"])
        out = (
            joined.groupby("shapeID", as_index=False)["total_track_km"]
            .sum()
            .assign(track_type=track_file.track_type)
        )
        return out[["shapeID", "track_type", "total_track_km"]]

    try:
        pairs = gpd.sjoin(
            rail[["geometry"]],
            admin_sub[["shapeID", "geometry"]],
            how="inner",
            predicate="intersects",
        )
    except Exception as exc:
        print(f"  [WARNING] Spatial join failed for {track_file.path.name}: {exc}", flush=True)
        return pd.DataFrame(columns=["shapeID", "track_type", "total_track_km"])

    if pairs.empty:
        return pd.DataFrame(columns=["shapeID", "track_type", "total_track_km"])

    admin_geom = admin_sub.set_index(admin_sub.index)["geometry"]
    pairs["admin_geometry"] = pairs["index_right"].map(admin_geom)
    try:
        pairs["clipped_geometry"] = pairs.geometry.intersection(pairs["admin_geometry"])
    except Exception as exc:
        print(f"  [WARNING] Exact clipping failed for {track_file.path.name}; using whole intersecting segments: {exc}", flush=True)
        pairs["clipped_geometry"] = pairs.geometry

    pairs["total_track_km"] = pairs["clipped_geometry"].map(_geometry_length_km)
    pairs = pairs[pairs["total_track_km"] > 0].copy()
    if pairs.empty:
        return pd.DataFrame(columns=["shapeID", "track_type", "total_track_km"])

    out = (
        pairs.groupby("shapeID", as_index=False)["total_track_km"]
        .sum()
        .assign(track_type=track_file.track_type)
    )
    return out[["shapeID", "track_type", "total_track_km"]]


def calculate_track_length_by_admin(force: bool = False) -> pd.DataFrame:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    if TRACK_LENGTH_CSV.exists() and TRACK_LENGTH_PKL.exists() and not force:
        print(f"[CACHE] Loading track lengths: {TRACK_LENGTH_CSV}")
        return pd.read_csv(TRACK_LENGTH_CSV)

    admin = _safe_read_admin()
    track_files = _iter_track_files()
    if not track_files:
        raise FileNotFoundError(f"No rail shapefiles found under: {RAIL_CATEG_DIR}")

    print(f"[START] Calculating rail length by Roger admin unit")
    print(f"  Allocation method: {'exact line clipping' if EXACT_LINE_CLIPPING else 'segment representative-point assignment'}")
    print(f"  Admin polygons: {len(admin):,}")
    print(f"  Track files: {len(track_files):,}")

    parts: list[pd.DataFrame] = []
    for i, track_file in enumerate(track_files, start=1):
        print(
            f"[{i:03d}/{len(track_files):03d}] "
            f"{track_file.track_type.upper()} {track_file.path.name}"
        )
        part = _calculate_lengths_for_file(track_file, admin)
        if not part.empty:
            km_sum = part["total_track_km"].sum()
            print(f"  [OK] {len(part):,} admin units, {km_sum:,.1f} km")
            parts.append(part)
        else:
            print("  [INFO] No matching rail length")

    if not parts:
        raise RuntimeError("No rail lengths were calculated.")

    long = pd.concat(parts, ignore_index=True)
    by_type = (
        long.groupby(["shapeID", "track_type"], as_index=False)["total_track_km"]
        .sum()
    )
    wide = (
        by_type.pivot(index="shapeID", columns="track_type", values="total_track_km")
        .fillna(0.0)
        .reset_index()
    )
    for col in ["ag", "elv", "ug"]:
        if col not in wide.columns:
            wide[col] = 0.0
    wide = wide.rename(
        columns={
            "ag": "track_km_ag",
            "elv": "track_km_elv",
            "ug": "track_km_ug",
        }
    )
    wide["total_track_km"] = wide[["track_km_ag", "track_km_elv", "track_km_ug"]].sum(axis=1)
    wide = admin.drop(columns="geometry").merge(wide, on="shapeID", how="left")
    for col in ["track_km_ag", "track_km_elv", "track_km_ug", "total_track_km"]:
        wide[col] = pd.to_numeric(wide[col], errors="coerce").fillna(0.0)

    wide.to_csv(TRACK_LENGTH_CSV, index=False, encoding="utf-8-sig")
    with TRACK_LENGTH_PKL.open("wb") as f:
        pickle.dump(wide, f)

    print(f"[OK] Saved track length table: {TRACK_LENGTH_CSV}")
    print(f"[OK] Total track length: {wide['total_track_km'].sum():,.1f} km")
    return wide


def load_station_counts_by_admin() -> pd.DataFrame:
    if not STATION_ADMIN_CSV.exists():
        raise FileNotFoundError(
            f"Station-admin map not found: {STATION_ADMIN_CSV}. "
            "Run the V4 risk workflow once to build station_admin_shapeID.csv."
        )

    station_admin = pd.read_csv(
        STATION_ADMIN_CSV,
        dtype={"station_id": str, "shapeID": str},
        usecols=lambda c: c in {"station_id", "shapeID"},
    )
    if not {"station_id", "shapeID"}.issubset(station_admin.columns):
        raise ValueError(f"Station-admin map must contain station_id and shapeID: {STATION_ADMIN_CSV}")

    station_admin = station_admin.dropna(subset=["station_id", "shapeID"]).copy()
    station_admin["station_id"] = station_admin["station_id"].astype(str)
    station_admin["shapeID"] = station_admin["shapeID"].astype(str)
    station_admin = station_admin.drop_duplicates(subset=["station_id"])
    counts = (
        station_admin.groupby("shapeID", as_index=False)["station_id"]
        .nunique()
        .rename(columns={"station_id": "v4_station_count"})
    )
    counts["v4_station_count"] = pd.to_numeric(counts["v4_station_count"], errors="coerce").fillna(0).astype(int)
    print(
        f"[CACHE] Loaded station-admin map: {len(station_admin):,} stations, "
        f"{len(counts):,} Roger/admin units with stations"
    )
    return counts


def _scenario_name_from_csv(path: Path) -> str:
    stem = path.stem
    if stem.startswith("all_"):
        stem = stem[4:]
    return stem


def _scenario_sort_key(name: str) -> tuple:
    year_match = re.search(r"_(\d{4})(?:_|$)", name)
    year = int(year_match.group(1)) if year_match else 9999
    return (name.split("_")[0], year, name)


def _weighted_percentile(values: pd.Series, weights: pd.Series, percentile: float) -> float:
    vals = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    wts = pd.to_numeric(weights, errors="coerce").to_numpy(dtype=float)
    mask = np.isfinite(vals) & np.isfinite(wts) & (vals > 0) & (wts > 0)
    vals = vals[mask]
    wts = wts[mask]
    if vals.size == 0:
        return 1.0
    order = np.argsort(vals)
    vals = vals[order]
    wts = wts[order]
    cumulative = np.cumsum(wts)
    cutoff = (percentile / 100.0) * cumulative[-1]
    idx = int(np.searchsorted(cumulative, cutoff, side="left"))
    return float(vals[min(idx, vals.size - 1)])


def build_v4_track_exposure(force_lengths: bool = False) -> dict[str, pd.DataFrame]:
    track_lengths = calculate_track_length_by_admin(force=force_lengths)
    station_counts = load_station_counts_by_admin()
    track_lengths["shapeID"] = track_lengths["shapeID"].astype(str)
    station_counts["shapeID"] = station_counts["shapeID"].astype(str)
    track_lengths = track_lengths.merge(station_counts, on="shapeID", how="left")
    track_lengths["v4_station_count"] = (
        pd.to_numeric(track_lengths["v4_station_count"], errors="coerce").fillna(0).astype(int)
    )
    denom = track_lengths["v4_station_count"].replace(0, np.nan)
    track_lengths["track_km_per_station"] = (
        pd.to_numeric(track_lengths["total_track_km"], errors="coerce").fillna(0.0) / denom
    ).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    scenario_files = sorted(
        ROGER_DIR.glob("all_*Flood_depth*yr_ssp*.csv"),
        key=lambda p: _scenario_sort_key(_scenario_name_from_csv(p)),
    )
    scenario_files = [
        p for p in scenario_files
        if "q5" not in p.stem.lower() and "q95" not in p.stem.lower()
    ]
    if not scenario_files:
        raise FileNotFoundError(f"No Roger scenario CSVs found in: {ROGER_DIR}")

    print(f"\n[START] Building V4 total-track-per-station log index for {len(scenario_files)} scenarios")
    keep_cols = [
        "shapeID",
        "shapeName",
        "country",
        "level",
        "iso_code",
        "peril",
        "metric",
        "scenario",
        "year",
        "has_flood_data",
        "average_flood_depth",
        "average_depth_Pweighted",
        "area_fraction_inundated",
        "area_percent_inundated",
        "area_inundated_km2",
        "area_total_km2",
    ]
    track_cols = [
        "shapeID",
        "track_km_ag",
        "track_km_elv",
        "track_km_ug",
        "total_track_km",
        "v4_station_count",
        "track_km_per_station",
    ]

    scale_km = _weighted_percentile(
        track_lengths["track_km_per_station"],
        track_lengths["v4_station_count"],
        99,
    )
    if not np.isfinite(scale_km) or scale_km <= 0:
        scale_km = 1.0

    scenario_tables: dict[str, pd.DataFrame] = {}
    for path in scenario_files:
        scenario_name = _scenario_name_from_csv(path)
        flood = pd.read_csv(path, usecols=lambda c: c in keep_cols, encoding="latin1")
        flood["shapeID"] = flood["shapeID"].astype(str)
        merged = flood.merge(track_lengths[track_cols], on="shapeID", how="left")
        for col in ["track_km_ag", "track_km_elv", "track_km_ug", "total_track_km"]:
            merged[col] = pd.to_numeric(merged[col], errors="coerce").fillna(0.0)
        merged["v4_station_count"] = (
            pd.to_numeric(merged["v4_station_count"], errors="coerce").fillna(0).astype(int)
        )
        merged["track_km_per_station"] = pd.to_numeric(
            merged["track_km_per_station"], errors="coerce"
        ).fillna(0.0)
        af = pd.to_numeric(merged["area_fraction_inundated"], errors="coerce").fillna(0.0)
        merged["v4_area_fraction_inundated"] = af.clip(lower=0.0, upper=1.0)
        merged["v4_total_track_km"] = merged["total_track_km"]
        merged["v4_track_length_km"] = merged["v4_total_track_km"]
        merged["v4_track_km_per_station"] = merged["track_km_per_station"]
        merged["v4_exposed_track_km"] = (
            merged["v4_total_track_km"] * merged["v4_area_fraction_inundated"]
        )
        merged["v4_exposed_track_km_per_station"] = (
            merged["v4_track_km_per_station"] * merged["v4_area_fraction_inundated"]
        )
        # Backward-compatible alias for downstream tables written before this
        # sensitivity switched to a per-station exposed-length metric.
        merged["v4_exposed_track_per_station"] = merged["v4_exposed_track_km_per_station"]
        for track_type in ["ag", "elv", "ug"]:
            merged[f"v4_track_length_km_{track_type}"] = merged[f"track_km_{track_type}"]
            merged[f"v4_track_km_per_station_{track_type}"] = (
                merged[f"track_km_{track_type}"] / merged["v4_station_count"].replace(0, np.nan)
            ).replace([np.inf, -np.inf], np.nan).fillna(0.0)
            merged[f"v4_exposed_track_km_{track_type}"] = (
                merged[f"v4_track_length_km_{track_type}"] * merged["v4_area_fraction_inundated"]
            )
            merged[f"v4_exposed_track_km_per_station_{track_type}"] = (
                merged[f"v4_track_km_per_station_{track_type}"] * merged["v4_area_fraction_inundated"]
            )
        scenario_tables[scenario_name] = merged
        print(
            f"  [OK] {scenario_name}: "
            f"mean={merged['v4_track_km_per_station'].mean():,.3f} total track km/station"
        )

    stacked_parts: list[pd.DataFrame] = []
    for scenario_name, table in scenario_tables.items():
        denom_log = np.log1p(scale_km)
        table["v4_track_exposure"] = (
            np.log1p(table["v4_track_km_per_station"].clip(lower=0.0)) / denom_log
        ).clip(lower=0.0, upper=1.0)
        scenario_tables[scenario_name] = table
        part = table.copy()
        part.insert(0, "scenario_name", scenario_name)
        stacked_parts.append(part)

    stacked = pd.concat(stacked_parts, ignore_index=True)
    stacked.to_csv(V4_SCENARIO_CSV, index=False, encoding="utf-8-sig")
    with V4_SCENARIO_PKL.open("wb") as f:
        pickle.dump(
            {
                "scenario_tables": scenario_tables,
                "normalization": {
                    "method": "log1p(v4_track_km_per_station) divided by log1p(station-weighted P99 positive v4_track_km_per_station), clipped to [0, 1]",
                    "scale_km_p99": scale_km,
                    "normalization_percentile": 99,
                    "percentile_weight": "v4_station_count",
                    "scale_log": "log1p",
                    "n_scenarios": len(scenario_tables),
                },
            },
            f,
        )

    V4_META_TXT.write_text(
        "\n".join(
            [
                "V4 total-track-km-per-station log index",
                "Formula: v4_track_km_per_station = total_track_km / station_count_in_Roger_admin_unit",
                "Final V4 used for risk: min(log1p(v4_track_km_per_station) / log1p(station-weighted P99 positive v4_track_km_per_station), 1)",
                (
                    "total_track_km source: OSM railway line length "
                    + (
                        "exactly clipped to Roger flood analysis units"
                        if EXACT_LINE_CLIPPING
                        else "assigned to Roger flood analysis units using each segment representative point"
                    )
                ),
                f"station_count source: station_admin_shapeID.csv ({STATION_ADMIN_CSV})",
                "area_fraction_inundated source: Roger scenario CSV; retained only for exposed-track diagnostic columns",
                f"Station-weighted P99 scale total track km per station: {scale_km:.6f}",
                f"Scenarios: {len(scenario_tables)}",
            ]
        ),
        encoding="utf-8",
    )

    print(f"[OK] Saved V4 scenario pickle: {V4_SCENARIO_PKL}")
    print(f"[OK] Saved V4 scenario CSV: {V4_SCENARIO_CSV}")
    print(f"[OK] Normalization scale: P99={scale_km:,.3f} total track km/station")
    return scenario_tables


def main() -> None:
    build_v4_track_exposure(force_lengths=False)


if __name__ == "__main__":
    main()
