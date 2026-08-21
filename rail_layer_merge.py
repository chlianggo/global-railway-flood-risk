"""Merge country-level railway layers into category-level GeoPackages."""

import argparse
import logging
import os
from pathlib import Path

import geopandas as gpd
import pandas as pd


LOGGER = logging.getLogger(__name__)
EXCLUDED_COLUMNS = {
    "id",
    "osmid",
    "timestamp",
    "version",
    "changeset",
    "u",
    "v",
    "full_id",
}
CATEGORIES = {
    "railways_ug": "0global_railways_ug",
    "railways_ag": "0global_railways_ag",
    "railways_elv": "0global_railways_elv",
    "stations_ug": "0global_stations_ug",
    "stations_ag": "0global_stations_ag",
    "stations_elv": "0global_stations_elv",
    "stations_exits": "0global_stations_exits",
    "stations_fac": "0global_stations_fac",
}
COUNTRY_SUFFIXES = (
    "_simp_railways_ug",
    "_simp_railways_ag",
    "_simp_railways_elv",
    "_simp_stations_ug",
    "_simp_stations_ag",
    "_simp_stations_elv",
    "_simp_stations_exits",
    "_simp_stations_fac",
    "_railways_ug",
    "_railways_ag",
    "_railways_elv",
    "_stations_ug",
    "_stations_ag",
    "_stations_elv",
    "_stations_exits",
    "_stations_fac",
)


def _country_name(filename):
    """Derive a country identifier from a category shapefile name."""
    name = filename.stem
    for suffix in COUNTRY_SUFFIXES:
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def _discover_schema(shapefiles):
    """Return the union of supported columns across all input files."""
    columns = set()
    for shapefile in shapefiles:
        try:
            columns.update(gpd.read_file(shapefile, rows=1).columns)
        except Exception as error:
            LOGGER.warning("Could not inspect %s: %s", shapefile.name, error)

    if "geometry" not in columns:
        raise ValueError("No geometry column was found in the input layers")

    columns.difference_update(EXCLUDED_COLUMNS)
    columns.discard("geometry")
    return sorted(columns) + ["country", "source_fil", "geometry"]


def merge_shapefiles_in_folder(folder_path, output_name):
    """Merge all country shapefiles in one category folder."""
    folder_path = Path(folder_path)
    if not folder_path.exists():
        LOGGER.warning("Category directory does not exist: %s", folder_path)
        return False

    shapefiles = sorted(
        path
        for path in folder_path.glob("*.shp")
        if not path.name.startswith("0global_")
    )
    if not shapefiles:
        LOGGER.warning("No country shapefiles found in %s", folder_path)
        return False

    schema = _discover_schema(shapefiles)
    processed_layers = []

    for shapefile in shapefiles:
        try:
            layer = gpd.read_file(shapefile)
            if layer.empty:
                LOGGER.info("Skipping empty layer: %s", shapefile.name)
                continue

            removable = [column for column in EXCLUDED_COLUMNS if column in layer]
            if removable:
                layer = layer.drop(columns=removable)
            layer["country"] = _country_name(shapefile)
            layer["source_fil"] = shapefile.name
            processed_layers.append(layer.reindex(columns=schema))
        except Exception as error:
            LOGGER.warning("Could not process %s: %s", shapefile.name, error)

    if not processed_layers:
        LOGGER.error("No valid shapefiles were available in %s", folder_path)
        return False

    merged = gpd.GeoDataFrame(
        pd.concat(processed_layers, ignore_index=True),
        geometry="geometry",
        crs=processed_layers[0].crs,
    )
    output_path = folder_path / f"{output_name}.gpkg"
    merged.to_file(output_path, driver="GPKG", layer=output_name)

    LOGGER.info(
        "Saved %s features from %s countries to %s",
        f"{len(merged):,}",
        merged["country"].nunique(),
        output_path,
    )
    return True


def merge_all_categories(base_path):
    """Merge every supported railway and station category."""
    results = {
        category: merge_shapefiles_in_folder(Path(base_path) / category, output_name)
        for category, output_name in CATEGORIES.items()
    }
    successful = sum(results.values())
    LOGGER.info("Completed %s of %s category merges", successful, len(results))
    return successful == len(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset",
        nargs="?",
        choices=("main", "test"),
        default="main",
        help="Select the categ or categ_test input directory.",
    )
    args = parser.parse_args()

    workflow_dir = Path(__file__).resolve().parent
    data_root = Path(
        os.environ.get("GLOBAL_RAIL_DATA_DIR", workflow_dir / "data")
    ).expanduser()
    category_name = "categ_test" if args.dataset == "test" else "categ"
    category_path = data_root / "process" / "rail" / "OSM_process" / category_name

    if not category_path.exists():
        parser.error(f"Input directory does not exist: {category_path}")
    merge_all_categories(category_path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    main()
