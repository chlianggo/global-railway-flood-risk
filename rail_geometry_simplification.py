import os
import geopandas as gpd
import glob
import shutil
from pathlib import Path

# --- Configuration ---
WORKFLOW_DIR = Path(__file__).resolve().parent
BASE_PATH = Path(os.environ.get('GLOBAL_RAIL_DATA_DIR', WORKFLOW_DIR / 'data'))
OSM_DIR = BASE_PATH / 'process' / 'rail' / 'OSM_process'
INPUT_RAIL_DIR = OSM_DIR / 'country_railways'
INPUT_STATION_DIR = OSM_DIR / 'country_stations'
OUTPUT_RAIL_DIR = OSM_DIR / 'simplified_railways'
OUTPUT_STATION_DIR = OSM_DIR / 'simplified_stations'

# Simplification tolerance in meters. A larger value means more simplification (smoother but less precise lines).
# 10 meters is a reasonable starting point.
SIMPLIFICATION_TOLERANCE_METERS = 50

# OSM tags to identify as valid stations.
VALID_STATION_TAGS = [
    'station',
    'stop',
    'halt',
    'tram_stop',
    'stop_position',
    'platform',
    'entrance',
    'exit',
    'subway_entrance'
]

# --- Main Script ---

def simplify_shapefiles():
    """
    Reads railway shapefiles, simplifies their geometries, and saves them to a new location.
    Also copies the corresponding station files.
    """
    # Create output directories if they don't exist
    os.makedirs(OUTPUT_RAIL_DIR, exist_ok=True)
    os.makedirs(OUTPUT_STATION_DIR, exist_ok=True)

    print("--- Starting Railway Geometry Simplification ---")
    print(f"Input railway directory: {INPUT_RAIL_DIR}")
    print(f"Input station directory: {INPUT_STATION_DIR}")
    print(f"Output railway directory: {OUTPUT_RAIL_DIR}")
    print(f"Output station directory: {OUTPUT_STATION_DIR}")
    print(f"Simplification tolerance: {SIMPLIFICATION_TOLERANCE_METERS} meters")
    print("-" * 50)

    # Find all railway shapefiles in the input directory
    railway_shapefiles = glob.glob(os.path.join(INPUT_RAIL_DIR, "*_all_railways.shp"))

    if not railway_shapefiles:
        print("Error: No railway shapefiles found in the input directory.")
        return

    total_files = len(railway_shapefiles)
    print(f"Found {total_files} countries to process.")

    for i, rail_path in enumerate(railway_shapefiles):
        path_obj = Path(rail_path)
        file_stem = path_obj.stem # e.g., 'France_all_railways'
        country_stem = file_stem.replace('_all_railways', '') # e.g., 'France'

        print(f"[{i+1}/{total_files}] Processing: {country_stem}")

        try:
            # 1. Simplify Railway Geometries
            new_rail_filename = f"{country_stem}_simp_railways.shp"
            output_rail_path = os.path.join(OUTPUT_RAIL_DIR, new_rail_filename)

            # Read the railway shapefile
            gdf_rail = gpd.read_file(rail_path)
            gdf_to_save = gdf_rail  # Default to saving the original geometry
            was_simplified = False

            if not gdf_rail.empty:
                # Only attempt to simplify if the GeoDataFrame has a CRS
                if gdf_rail.crs:
                    # Store original CRS to convert back later
                    original_crs = gdf_rail.crs

                    # Project to a suitable projected CRS (like Web Mercator) for accurate distance-based simplification
                    gdf_proj = gdf_rail.to_crs("EPSG:3857")

                    # Perform the simplification
                    gdf_proj['geometry'] = gdf_proj.geometry.simplify(tolerance=SIMPLIFICATION_TOLERANCE_METERS, preserve_topology=True)

                    # Project back to the original CRS
                    gdf_to_save = gdf_proj.to_crs(original_crs)
                    was_simplified = True
                else:
                    print(f"  -> WARNING: CRS information is missing for {country_stem}. Skipping simplification.")

            # Save the resulting GeoDataFrame (either simplified or original)
            gdf_to_save.to_file(output_rail_path)

            if was_simplified:
                print(f"  -> Simplified and saved railways to {output_rail_path}")
            elif not gdf_rail.empty:
                print(f"  -> Saved original (unsimplified) railways to {output_rail_path}")
            else:
                print(f"  -> Input railway file is empty, created empty output.")

            # 2. Filter and Copy Station Files
            station_stem_in = f"{country_stem}_all_stations"
            station_shp_path = os.path.join(INPUT_STATION_DIR, f"{station_stem_in}.shp")

            new_station_stem = f"{country_stem}_simp_stations"
            output_station_path = os.path.join(OUTPUT_STATION_DIR, f"{new_station_stem}.shp")

            if os.path.exists(station_shp_path):
                gdf_stations = gpd.read_file(station_shp_path)
                gdf_to_save = gdf_stations  # Default to original
                was_filtered = False

                if not gdf_stations.empty and 'railway' in gdf_stations.columns:
                    initial_count = len(gdf_stations)
                    # Keep rows where the 'railway' column contains one of the valid tags.
                    gdf_filtered = gdf_stations[gdf_stations['railway'].astype(str).isin(VALID_STATION_TAGS)]
                    final_count = len(gdf_filtered)

                    if final_count > 0:
                        gdf_to_save = gdf_filtered
                        was_filtered = True
                        print(f"  -> Filtered stations: {initial_count} -> {final_count} points.")
                    else:
                        print(f"  -> WARNING: No valid stations found for {country_stem} after filtering. Using original station data.")
                elif gdf_stations.empty:
                    print(f"  -> Station file for {country_stem} is empty.")
                else:  # 'railway' column not in gdf_stations.columns
                    print(f"  -> WARNING: 'railway' column not found for {country_stem}. Using original station data.")

                # Save the result (filtered or original) with the new name
                gdf_to_save.to_file(output_station_path)

                if was_filtered:
                    print(f"  -> Saved filtered stations to {output_station_path}")
                else:
                    print(f"  -> Saved original/unfiltered stations to {output_station_path}")
            else:
                print(f"  -> Warning: Could not find station shapefile for {country_stem}")

        except Exception as e:
            print(f"  ERROR processing {country_stem}: {e}")

    print("-" * 50)
    print("🎉 Simplification process complete! 🎉")

if __name__ == "__main__":
    simplify_shapefiles()
