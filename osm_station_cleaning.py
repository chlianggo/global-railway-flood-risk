"""OSM_station_clean.py

Clean per-country OSM station point layers in two stages.

Stage 1 -- attribute filter (drops non-station OSM nodes):
    * railway = signal, switch, milestone, crossing, level_crossing,
                tram_crossing, tram_level_crossing, buffer_stop,
                railway_crossing, turntable, derail, derailer,
                ventilation_shaft, ...                              -> drop
    * Lifecycle tags (abandoned, disused, construction, proposed,
      razed, demolished) anywhere in the row                        -> drop
    * Any non-null `switch` attribute                               -> drop
Stage 2 -- geometric thinning:
    Guarantees that no two kept nodes are within 1 km of each other.
    Implemented as a greedy maximum-independent-set over pairs found
    with a KDTree in EPSG:6933 (global equal-area, metres), processed
    in priority order so real stations beat halts/platforms/stops.

Input
-----
data/process/rail/OSM_process/country_stations
    *_all_stations.shp   (one shapefile per country, WGS84 point geometries)

Output
------
data/process/rail/OSM_process/country_stations_clean
    <Country>_all_stations.gpkg   (layer = <Country>_all_stations)
    _summary_stations_clean.csv   (global per-country summary)
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

WORKFLOW_DIR = Path(__file__).resolve().parent
BASE_PATH = Path(os.environ.get('GLOBAL_RAIL_DATA_DIR', WORKFLOW_DIR / 'data'))
SRC_DIR = BASE_PATH / 'process' / 'rail' / 'OSM_process' / 'country_stations'
DST_DIR = BASE_PATH / 'process' / 'rail' / 'OSM_process' / 'country_stations_clean'
SUMMARY_CSV = DST_DIR / "_summary_stations_clean.csv"

FILE_SUFFIX = "_all_stations"
MIN_DIST_M = 1000.0          # minimum pairwise separation between kept stations
WORK_CRS = "EPSG:6933"       # equal-area, global, metres
OUT_CRS = "EPSG:4326"

# ---------------------------------------------------------------------------
# Attribute-filter rules
# ---------------------------------------------------------------------------
# railway values that are NOT stations (track-side / lifecycle infrastructure).
NON_STATION_RAILWAY: set[str] = {
    # Track / signalling / crossings
    "switch", "signal", "milestone", "buffer_stop", "buffer_stops",
    "crossing", "level_crossing", "railway_crossing",
    "tram_crossing", "tram_level_crossing",
    "turntable", "traverser", "derail", "derailer", "bumper",
    "ventilation_shaft", "fuel", "water_crane", "wash",
    "roundhouse", "loading_ramp", "rail_brake", "rail_yard",
    # Trackside equipment / non-passenger features
    "radio", "phone", "emergency_phone", "defect_detector",
    "junction", "spur_junction", "siding", "tram_siding",
    "technical_station", "service_station", "maintenance_yard",
    "workshop", "storage_tank", "loading_gauge", "loading_tower",
    "border", "rest_stop", "owner_change", "tensioning_weight",
    "crossover", "vacancy_detection", "balise_group", "balise",
    "key_switch", "isolated_track_section", "crossing_box",
    "block_post", "blockpost", "interlocking", "site",
    "catenary_mast", "gantry", "mast", "pole", "barrier", "gate",
    "speed_limit", "speed_limit_sign", "shunting_limit",
    "sign", "stop_box", "whistle", "loading_track",
    "power_supply", "substation", "hump_yard", "signal_box",
    "signalbox", "emergency_access_point", "water_tower",
    "endpoint", "end_of_line", "end",
    "lubricator", "track_scale", "aei",
    "unloading_hole", "hirail_access", "car_dumper",
    "rolling_highway", "car_shuttle", "pit", "gauge_conversion",
    "beacon", "ferry_terminal",
    "station_site",
    "elevator", "escalator",  # entrance sub-components
    # Lifecycle as primary railway value
    "abandoned", "disused", "razed", "demolished", "removed",
    "construction", "proposed", "planned",
    "disused_station", "abandoned_station", "razed_station",
    "historic", "railway:historic",
    # Misc non-station
    "yard",
}

# railway values that DO mark a station-like feature.  Anything not in this set
# and not in NON_STATION_RAILWAY is treated as "unknown" and kept with low
# priority (so it loses ties to real stations during thinning).
STATION_PRIORITY: dict[str, int] = {
    "station":                 0,
    "halt":                    1,
    "subway_entrance":         2,
    "train_station_entrance":  3,
    "tram_stop":               4,
    "stop_position":           5,
    "stop":                    6,
    "platform":                7,
    "platform_edge":           7,
    "facility":                8,
    "yes":                     9,
}
_UNKNOWN_PRIORITY = 20
_NOISE_PRIORITY = 99

# Lifecycle columns (truncated to 10 chars by shapefile DBF spec: "constructi").
LIFECYCLE_COLS = (
    "abandoned", "disused", "constructi", "construction",
    "proposed", "razed", "demolished", "removed", "planned",
)

# Values that are effectively "not lifecycle" -- treat as if the tag is absent.
_FALSY_LIFECYCLE = {"", "no", "false", "0", "none", "nan"}


def _norm(s) -> str:
    if s is None:
        return ""
    try:
        if pd.isna(s):
            return ""
    except (TypeError, ValueError):
        pass
    return str(s).strip().lower()


def filter_attributes(gdf: gpd.GeoDataFrame) -> tuple[gpd.GeoDataFrame, dict]:
    """Drop non-station / abandoned / switch-tagged nodes.

    Returns
    -------
    (filtered_gdf, stats)
        stats is a dict with per-rule drop counts for logging.
    """
    n0 = len(gdf)
    stats = {"n_in": n0, "drop_railway": 0, "drop_lifecycle": 0,
             "drop_switch_col": 0, "n_attr_out": 0}
    if n0 == 0:
        return gdf.copy(), stats

    # Work on a copy with all relevant string columns normalised.
    cols = gdf.columns
    mask_keep = np.ones(n0, dtype=bool)

    # --- rule 1: railway value in noise set ---------------------------------
    # Compound values like "crossing;level_crossing" are dropped if ANY token
    # after splitting on ';' or ',' matches the noise set.  Values starting
    # with a lifecycle prefix ("dismantled_", "disused_", ...) are also noise.
    _LIFECYCLE_PREFIXES = (
        "dismantled_", "disused_", "abandoned_", "razed_",
        "demolished_", "removed_", "former_", "proposed_", "construction_",
    )
    if "railway" in cols:
        rv = gdf["railway"].map(_norm)

        def _is_noise(v: str) -> bool:
            if not v:
                return False
            if v in NON_STATION_RAILWAY:
                return True
            if v.startswith(_LIFECYCLE_PREFIXES):
                return True
            for tok in v.replace(",", ";").split(";"):
                tok = tok.strip()
                if tok and tok in NON_STATION_RAILWAY:
                    return True
            return False

        drop_r = rv.map(_is_noise).to_numpy()
        stats["drop_railway"] = int(drop_r.sum())
        mask_keep &= ~drop_r

    # --- rule 2: lifecycle columns have any non-trivial value ---------------
    drop_lc = np.zeros(n0, dtype=bool)
    for c in LIFECYCLE_COLS:
        if c in cols:
            vv = gdf[c].map(_norm)
            drop_lc |= (~vv.isin(_FALSY_LIFECYCLE)).to_numpy()
    stats["drop_lifecycle"] = int((drop_lc & mask_keep).sum())
    mask_keep &= ~drop_lc

    # --- rule 3: switch column has any non-null value -----------------------
    if "switch" in cols:
        sv = gdf["switch"].map(_norm)
        drop_sw = (sv != "").to_numpy()
        stats["drop_switch_col"] = int((drop_sw & mask_keep).sum())
        mask_keep &= ~drop_sw

    out = gdf.loc[mask_keep].copy()
    stats["n_attr_out"] = len(out)
    return out, stats


# ---------------------------------------------------------------------------
# Priority for greedy thinning
# ---------------------------------------------------------------------------
def _priority(gdf: gpd.GeoDataFrame) -> np.ndarray:
    """Lower value = higher priority (processed earlier in greedy loop)."""
    n = len(gdf)
    if n == 0:
        return np.empty(0, dtype=np.int32)

    rv = gdf["railway"].map(_norm) if "railway" in gdf.columns else pd.Series([""] * n)
    prio = rv.map(STATION_PRIORITY)
    # Unknown railway value -> unknown priority (still kept, but yields to real stations).
    prio = prio.where(~rv.isin(NON_STATION_RAILWAY), _NOISE_PRIORITY)
    prio = prio.fillna(_UNKNOWN_PRIORITY).astype(np.int32).to_numpy()

    # Bonus: nodes with an explicit `station` column value (subway, light_rail,
    # train, ...) are real stations -> promote to priority 0.
    if "station" in gdf.columns:
        sv = gdf["station"].map(_norm)
        promote = (sv != "") & (~sv.isin({"no", "false"}))
        prio = np.where(promote.to_numpy(), 0, prio)

    return prio


# ---------------------------------------------------------------------------
# Geometric thinning (greedy >= MIN_DIST_M)
# ---------------------------------------------------------------------------
def thin_by_distance(gdf: gpd.GeoDataFrame,
                     min_dist_m: float = MIN_DIST_M) -> gpd.GeoDataFrame:
    """Keep a subset of `gdf` where every pair of kept points is >= `min_dist_m` apart.

    Greedy: process points in priority order (best first); a candidate is kept
    iff no already-kept point lies within `min_dist_m`.  Priority breaks ties so
    real stations survive over halts/stops/platforms.
    """
    if gdf.empty:
        return gdf.copy()

    if gdf.crs is None:
        gdf = gdf.set_crs(OUT_CRS, allow_override=True)

    mask = gdf.geometry.notna() & ~gdf.geometry.is_empty & (gdf.geometry.geom_type == "Point")
    gdf = gdf.loc[mask].copy()
    if gdf.empty:
        return gdf

    g_m = gdf.to_crs(WORK_CRS)
    coords = np.column_stack([g_m.geometry.x.to_numpy(), g_m.geometry.y.to_numpy()])
    n = coords.shape[0]

    prio = _priority(gdf)
    # Stable tiebreaker: original order index, so output is deterministic.
    order = np.lexsort((np.arange(n), prio))

    tree = cKDTree(coords)
    kept_mask = np.zeros(n, dtype=bool)
    dropped = np.zeros(n, dtype=bool)

    for idx in order:
        if dropped[idx] or kept_mask[idx]:
            continue
        kept_mask[idx] = True
        # All neighbours strictly closer than min_dist_m get suppressed.
        neighbours = tree.query_ball_point(coords[idx], r=min_dist_m)
        for j in neighbours:
            if j == idx:
                continue
            if not kept_mask[j]:
                dropped[j] = True

    kept = gdf.loc[kept_mask].copy()
    if kept.crs != OUT_CRS:
        kept = kept.to_crs(OUT_CRS)
    return kept.reset_index(drop=True)


# ---------------------------------------------------------------------------
# File-level driver
# ---------------------------------------------------------------------------
def process_file(src_shp: Path, dst_dir: Path, overwrite: bool) -> dict:
    name = src_shp.stem
    country = name[: -len(FILE_SUFFIX)] if name.endswith(FILE_SUFFIX) else name
    out_path = dst_dir / f"{name}.gpkg"

    result = {
        "country": country,
        "source_fil": src_shp.name,
        "n_in": 0,
        "n_after_attr": 0,
        "drop_railway": 0,
        "drop_lifecycle": 0,
        "drop_switch_col": 0,
        "n_out": 0,
        "reduction_pct": np.nan,
        "status": "",
        "elapsed_s": 0.0,
    }

    if out_path.exists() and not overwrite:
        try:
            n_existing = len(gpd.read_file(out_path, layer=name))
            result["n_out"] = n_existing
            result["status"] = "skipped (exists)"
            return result
        except Exception:
            pass

    t0 = time.perf_counter()
    try:
        gdf = gpd.read_file(src_shp)
    except Exception as exc:
        result["status"] = f"read-error: {exc}"
        return result

    result["n_in"] = len(gdf)
    if result["n_in"] == 0:
        result["status"] = "empty input"
        return result

    # Stage 1 -- attribute filter
    gdf, attr_stats = filter_attributes(gdf)
    result["n_after_attr"] = attr_stats["n_attr_out"]
    result["drop_railway"] = attr_stats["drop_railway"]
    result["drop_lifecycle"] = attr_stats["drop_lifecycle"]
    result["drop_switch_col"] = attr_stats["drop_switch_col"]

    if gdf.empty:
        # Nothing station-like in this country; write an empty GPKG so we
        # have a complete set of outputs and the downstream loader knows it's empty.
        try:
            dst_dir.mkdir(parents=True, exist_ok=True)
            empty = gpd.GeoDataFrame({"_placeholder": []}, geometry=[], crs=OUT_CRS)
            empty.to_file(out_path, driver="GPKG", layer=name)
        except Exception:
            pass
        result["status"] = "ok (empty after filter)"
        result["elapsed_s"] = round(time.perf_counter() - t0, 2)
        result["reduction_pct"] = round((1 - 0 / max(result["n_in"], 1)) * 100, 2)
        return result

    # Stage 2 -- distance thinning
    try:
        kept = thin_by_distance(gdf, MIN_DIST_M)
    except Exception as exc:
        result["status"] = f"thin-error: {exc}"
        return result

    result["n_out"] = len(kept)
    result["reduction_pct"] = round((1 - result["n_out"] / max(result["n_in"], 1)) * 100, 2)

    try:
        dst_dir.mkdir(parents=True, exist_ok=True)
        kept.to_file(out_path, driver="GPKG", layer=name)
    except Exception as exc:
        result["status"] = f"write-error: {exc}"
        return result

    result["status"] = "ok"
    result["elapsed_s"] = round(time.perf_counter() - t0, 2)
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Filter + thin OSM station points to 1 per 1 km radius.")
    p.add_argument("--overwrite", action="store_true",
                   help="Rebuild outputs even if the .gpkg already exists.")
    p.add_argument("--only", nargs="+", default=None,
                   help="Restrict to these country names (prefix before '_all_stations').")
    p.add_argument("--min-dist", type=float, default=MIN_DIST_M,
                   help=f"Minimum pairwise distance in metres (default {MIN_DIST_M:.0f}).")
    return p.parse_args()


def main() -> None:
    global MIN_DIST_M
    args = parse_args()
    MIN_DIST_M = float(args.min_dist)

    if not SRC_DIR.exists():
        sys.exit(f"[FATAL] Source directory not found: {SRC_DIR}")

    DST_DIR.mkdir(parents=True, exist_ok=True)

    shp_files = sorted(SRC_DIR.glob(f"*{FILE_SUFFIX}.shp"))
    if args.only:
        wanted = {f"{c}{FILE_SUFFIX}" for c in args.only}
        shp_files = [f for f in shp_files if f.stem in wanted]

    if not shp_files:
        sys.exit(f"[FATAL] No shapefiles matching *{FILE_SUFFIX}.shp in {SRC_DIR}")

    print(f"[START] Cleaning {len(shp_files)} country station files")
    print(f"        min_dist = {MIN_DIST_M:.0f} m "
          f"(pi*r^2 ~= {np.pi * (MIN_DIST_M/1000)**2:.2f} km^2)")
    print(f"        source -> {SRC_DIR}")
    print(f"        target -> {DST_DIR}")
    print("-" * 92)
    print(f"{'#':>3} {'country':<28} {'n_in':>8} -> {'post-attr':>9} -> {'final':>7}  "
          f"(-{'red%':>5})  drops[rw/lc/sw]  status")
    print("-" * 92)

    rows: list[dict] = []
    for i, shp in enumerate(shp_files, start=1):
        res = process_file(shp, DST_DIR, overwrite=args.overwrite)
        rows.append(res)
        red = "--" if pd.isna(res["reduction_pct"]) else f"{res['reduction_pct']:5.1f}"
        print(
            f"[{i:>3}/{len(shp_files)}] {res['country']:<26} "
            f"{res['n_in']:>8} -> {res['n_after_attr']:>9} -> {res['n_out']:>7}  "
            f"(-{red}%)  "
            f"[{res['drop_railway']:>6}/{res['drop_lifecycle']:>5}/{res['drop_switch_col']:>3}]  "
            f"{res['status']}"
        )

    summary = pd.DataFrame(rows).sort_values("country").reset_index(drop=True)
    try:
        summary.to_csv(SUMMARY_CSV, index=False, encoding="utf-8-sig")
    except PermissionError:
        alt = SUMMARY_CSV.with_name(
            SUMMARY_CSV.stem + f"_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        )
        summary.to_csv(alt, index=False, encoding="utf-8-sig")
        print(f"[WARN] {SUMMARY_CSV.name} is locked; wrote summary to {alt.name} instead.")

    tot_in = int(summary["n_in"].sum())
    tot_attr = int(summary["n_after_attr"].sum())
    tot_out = int(summary["n_out"].sum())
    n_ok = int(summary["status"].str.startswith("ok").sum())
    n_skip = int(summary["status"].str.startswith("skipped").sum())
    n_err = int(summary["status"].str.contains("error", regex=True, na=False).sum())
    drop_rw = int(summary["drop_railway"].sum())
    drop_lc = int(summary["drop_lifecycle"].sum())
    drop_sw = int(summary["drop_switch_col"].sum())

    print("-" * 92)
    print(f"[DONE] Countries ok={n_ok}  skipped={n_skip}  errors={n_err}")
    print(f"       Attribute drops: railway={drop_rw:,}  lifecycle={drop_lc:,}  switch-col={drop_sw:,}")
    print(f"       Nodes: {tot_in:,}  ->  after-attr {tot_attr:,}  ->  final {tot_out:,}")
    red_total = (1 - tot_out / max(tot_in, 1)) * 100
    print(f"       Overall reduction: -{red_total:.1f}%")
    print(f"       Summary  -> {SUMMARY_CSV}")


if __name__ == "__main__":
    main()
