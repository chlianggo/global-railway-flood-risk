import geopandas as gpd
import os
import pandas as pd
import sys
from pathlib import Path

print("=" * 80)
print(" M E R G I N G   S C R I P T   v 4.0 (Safe Column Name Final)")
print(" If you see this message, you are running the correct version.")
print("=" * 80)

def merge_shapefiles_in_folder(folder_path, output_name):
    """
    Merges all shapefiles in a folder into a single global file using a
    comprehensive schema that includes ALL possible columns from ALL countries.
    Missing columns are filled with null values.
    Only saves the output as a GeoPackage (.gpkg) in the same folder, with the layer name matching the file name (without extension).
    """
    if not os.path.exists(folder_path):
        print(f"  Folder does not exist: {folder_path}")
        return False

    all_files = [f for f in os.listdir(folder_path) if f.endswith('.shp')]
    shapefiles_to_process = [f for f in all_files if not f.startswith('0global_')]

    if not shapefiles_to_process:
        print(f"  No individual country shapefiles found in {os.path.basename(folder_path)}/")
        return False

    print(f"  Found {len(shapefiles_to_process)} shapefiles to process in {os.path.basename(folder_path)}/")

    # --- Step 1: COMPREHENSIVE SCHEMA DISCOVERY ---
    print("\n  Step 1: Discovering COMPREHENSIVE schema from ALL countries...")
    all_columns_ever_seen = set()
    country_schemas = {}

    # First pass: collect ALL possible columns from ALL countries
    for filename in shapefiles_to_process:
        filepath = os.path.join(folder_path, filename)
        try:
            gdf_sample = gpd.read_file(filepath, rows=1)
            columns_in_this_file = set(gdf_sample.columns)
            all_columns_ever_seen.update(columns_in_this_file)
            country_schemas[filename] = columns_in_this_file
            print(f"    {filename}: {len(columns_in_this_file)} columns")
        except Exception as e:
            print(f"    [WARNING] Could not read {filename}: {e}")
            continue

    if 'geometry' not in all_columns_ever_seen:
        print("  [ERROR] No 'geometry' column found in any files. Cannot merge.")
        return False

    # Exclude problematic columns that cause save errors
    cols_to_exclude = {'id', 'osmid', 'timestamp', 'version', 'changeset', 'u', 'v', 'full_id'}
    all_columns_ever_seen.difference_update(cols_to_exclude)
    print(f"  --> Excluding problematic columns: {sorted(list(cols_to_exclude))}")

    # Create comprehensive master schema with ALL columns + our new ones
    all_columns_ever_seen.discard('geometry')  # Handle geometry separately
    comprehensive_schema = sorted(list(all_columns_ever_seen)) + ['country', 'source_fil', 'geometry']

    print(f"  --> COMPREHENSIVE MASTER SCHEMA: {len(comprehensive_schema)} total columns")
    print(f"      This includes ALL columns from ALL {len(shapefiles_to_process)} countries")

    # --- Step 2: PROCESS EACH COUNTRY WITH FULL SCHEMA CONFORMANCE ---
    processed_gdfs = []
    print(f"\n  Step 2: Processing countries and conforming to comprehensive schema...")

    for filename in sorted(shapefiles_to_process):
        filepath = os.path.join(folder_path, filename)
        try:
            print(f"    Processing: {filename}")

            # Extract country name
            country_name = filename.replace('.shp', '')
            suffixes = [
                '_simp_railways_ug', '_simp_railways_ag', '_simp_railways_elv',
                '_simp_stations_ug', '_simp_stations_ag', '_simp_stations_elv',
                '_simp_stations_exits', '_simp_stations_fac',
                '_railways_ug', '_railways_ag', '_railways_elv',
                '_stations_ug', '_stations_ag', '_stations_elv',
                '_stations_exits', '_stations_fac'
            ]
            for suffix in suffixes:
                if country_name.endswith(suffix):
                    country_name = country_name[:-len(suffix)]
                    break

            # Read the full file
            gdf = gpd.read_file(filepath)
            if gdf.empty:
                print(f"      - Skipping empty file.")
                continue

            # Drop excluded columns
            cols_to_drop = [col for col in cols_to_exclude if col in gdf.columns]
            if cols_to_drop:
                gdf = gdf.drop(columns=cols_to_drop)

            # Add our metadata columns
            gdf['country'] = country_name
            gdf['source_fil'] = filename

            # CRITICAL: Reindex to comprehensive schema - this adds missing columns as NaN
            gdf_comprehensive = gdf.reindex(columns=comprehensive_schema)

            processed_gdfs.append(gdf_comprehensive)
            print(f"      - {len(gdf_comprehensive)} features from {country_name}")

        except Exception as e:
            print(f"      [ERROR] Failed to process {filename}: {e}")
            continue

    if not processed_gdfs:
        print("  [ERROR] No valid shapefiles could be processed.")
        return False

    # --- Step 3: MERGE AND SAVE WITH PERFECT ALIGNMENT ---
    print(f"\n  Step 3: Merging {len(processed_gdfs)} perfectly aligned datasets...")
    try:
        # All DataFrames now have IDENTICAL schemas, so concat is safe
        final_gdf = pd.concat(processed_gdfs, ignore_index=True)
        print(f"    - Total features after merge: {len(final_gdf)}")

        # DOUBLE-CHECK: Ensure final column order matches schema exactly
        print(f"    - Enforcing final column order (comprehensive schema)...")
        final_gdf = final_gdf[comprehensive_schema]

        final_gdf.reset_index(drop=True, inplace=True)

        # Save the merged file as GeoPackage (only), with layer name matching the file name
        output_gpkg_path = os.path.join(folder_path, f"{output_name}.gpkg")
        layer_name = output_name  # Layer name matches the file name (no extension)
        final_gdf.to_file(output_gpkg_path, driver='GPKG', layer=layer_name)
        print(f"  ✅ SUCCESS: Created {output_name}.gpkg with layer '{layer_name}'")

        # Generate summary statistics
        country_counts = final_gdf['country'].value_counts()
        print(f"     - Total features: {len(final_gdf):,}")
        print(f"     - Countries included: {final_gdf['country'].nunique()}")
        print(f"     - Comprehensive schema: {len(comprehensive_schema)} columns")
        print(f"     - Top 5 countries by feature count:")
        for country, count in country_counts.head().items():
            print(f"       {country}: {count:,} features")

        return True

    except Exception as e:
        print(f"  ❌ [ERROR] during final merge or save: {e}")
        return False

def merge_all_categories(base_path):
    """
    Merges all shapefiles in each category folder into global shapefiles.
    """
    categories = {
        "railways_ug": "0global_railways_ug",
        "railways_ag": "0global_railways_ag",
        "railways_elv": "0global_railways_elv",
        "stations_ug": "0global_stations_ug",
        "stations_ag": "0global_stations_ag",
        "stations_elv": "0global_stations_elv",
        "stations_exits": "0global_stations_exits",
        "stations_fac": "0global_stations_fac"
    }

    print(f"Starting merge process for: {base_path}")
    print("=" * 70)

    successful_merges = 0
    total_categories = len(categories)

    for category_folder, output_name in categories.items():
        folder_path = os.path.join(base_path, category_folder)

        print(f"\nProcessing {category_folder}/")
        print("-" * 50)

        success = merge_shapefiles_in_folder(folder_path, output_name)
        if success:
            successful_merges += 1

    print("\n" + "=" * 70)
    print(f"MERGE SUMMARY:")
    print(f"  Successful merges: {successful_merges}/{total_categories}")
    print(f"  Location: {base_path}")

    if successful_merges == total_categories:
        print("  🎉 All categories merged successfully!")
    elif successful_merges > 0:
        print(f"  ⚠️  {total_categories - successful_merges} categories had issues")
    else:
        print("  ❌ No categories could be merged")

def main():
    """Main function to handle command line arguments and run the merge process."""

    # Base path for the data
    workflow_dir = Path(__file__).resolve().parent
    base_path = Path(os.environ.get('GLOBAL_RAIL_DATA_DIR', workflow_dir / 'data'))
    base_data_path = str(base_path / 'process' / 'rail' / 'OSM_process')

    # Determine which directory to process
    if len(sys.argv) > 1 and sys.argv[1].lower() == 'test':
        categ_path = os.path.join(base_data_path, "categ_test")
        print("Processing TEST directory (categ_test)")
    else:
        categ_path = os.path.join(base_data_path, "categ")
        print("Processing MAIN directory (categ)")

    # Check if directory exists
    if not os.path.exists(categ_path):
        print(f"ERROR: Directory does not exist: {categ_path}")
        print("\nUsage:")
        print("  python merge_global_shapefiles.py        # Process categ/ directory")
        print("  python merge_global_shapefiles.py test   # Process categ_test/ directory")
        return

    # Run the merge process
    merge_all_categories(categ_path)

if __name__ == "__main__":
    main()
