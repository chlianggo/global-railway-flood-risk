#!/usr/bin/env python3
"""
Flood Data World Mapping - Sub-country Scale
Creates world maps showing flood data at sub-country (administrative division) level
"""

import geopandas as gpd
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import os
import warnings
import pickle
import re

warnings.filterwarnings('ignore')

def load_flood_data(csv_path):
    """Load flood data from CSV file"""
    try:
        # Try different encodings for problematic files
        try:
            df = pd.read_csv(csv_path)
        except UnicodeDecodeError:
            try:
                df = pd.read_csv(csv_path, encoding='latin-1')
            except:
                df = pd.read_csv(csv_path, encoding='cp1252')

        print(f"Loaded {csv_path.name}: {len(df)} records")
        return df
    except Exception as e:
        print(f"Error loading {csv_path.name}: {e}")
        return None

def load_world_shapefile(shapefile_path):
    """Load world administrative boundaries shapefile"""
    try:
        gdf = gpd.read_file(shapefile_path)
        return gdf
    except Exception as e:
        print(f"Error loading shapefile: {e}")
        return None

def create_flood_map(flood_data, world_gdf, flood_column, title="Flood Data", figsize=(20, 12), vmin=None, vmax=None):
    """Create static world map with flood data"""

    # Merge flood data with shapefile on shapeID
    merged = world_gdf.merge(flood_data, left_on='shapeID', right_on='shapeID', how='left')

    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=figsize)

    # Plot data with color mapping (no internal borders)
    if flood_column in merged.columns:
        merged.plot(column=flood_column, ax=ax, legend=True,
                   cmap='Blues', missing_kwds={'color': 'lightgray'},
                   legend_kwds={'shrink': 0.45, 'pad': 0.01}, edgecolor='none',
                   vmin=vmin, vmax=vmax)

    ax.set_title(f"{title}", fontsize=16, fontweight='bold')
    ax.set_xlabel('Longitude')
    ax.set_ylabel('Latitude')

    # Remove axis ticks for cleaner look
    ax.set_xticks([])
    ax.set_yticks([])

    plt.tight_layout()
    return fig, ax

def discover_flood_files_config(
    flood_data_dir,
    target_years=(2020, 2050, 2100),
    include_flood_types=("coastalFlood", "pluvialFlood", "fluvialFlood"),
    include_ssp=("ssp245",),
    version_suffix="_v2",
):
    """
    Auto-discover flood CSVs inside flood_data_dir and build flood_files_config entries.

    Expected filename pattern (example):
      all_pluvialFlood_depth100yr_ssp245_2050_v2.csv
    """
    pattern = re.compile(
        r"^all_(?P<flood_type>[A-Za-z]+Flood)_depth100yr_(?P<ssp>ssp\d{3})_(?P<year>\d{4})(?P<version>_v\d+)?\.csv$"
    )

    discovered = []
    for p in sorted(flood_data_dir.glob("all_*Flood_depth100yr_ssp*_*.csv")):
        m = pattern.match(p.name)
        if not m:
            continue

        flood_type = m.group("flood_type")
        ssp = m.group("ssp")
        year = int(m.group("year"))
        version = m.group("version") or ""

        if include_flood_types is not None and flood_type not in set(include_flood_types):
            continue
        if include_ssp is not None and ssp not in set(include_ssp):
            continue
        if target_years is not None and year not in set(target_years):
            continue
        if version_suffix is not None and version_suffix != "" and version != version_suffix:
            continue

        discovered.append(
            {
                "filename": p.name,
                "flood_type": flood_type,
                "year": year,
                "scenario": ssp.upper(),   # e.g., ssp245 -> SSP245 (used in title)
            }
        )

    # Stable ordering: by scenario, then flood type, then year
    discovered.sort(key=lambda d: (d["scenario"], d["filename"], d["year"]))
    return discovered

def main(flood_files_config, flood_characteristics):
    """Main execution function"""
    print("Starting Flood Data Mapping...")

    workflow_dir = Path(__file__).resolve().parent
    base_path = Path(os.environ.get('GLOBAL_RAIL_DATA_DIR', workflow_dir / 'data')) / 'process'
    flood_data_dir = base_path / "flood" / "global" / "Roger2025_process"
    shapefile_path = base_path / "flood" / "global" / "Roger2025_process" / "all.shp"
    output_dir = base_path / "population" / "SSP database" / "visualization_map" / "flood_maps"
    checkpoint_dir = base_path / "population" / "SSP database" / "visualization_map" / "checkpoint"
    checkpoint_file = checkpoint_dir / "shapefile_checkpoint.pkl"

    # Load or create checkpoint for shapefile
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    if checkpoint_file.exists():
        print("Loading shapefile from checkpoint...")
        with open(checkpoint_file, 'rb') as f:
            world_gdf = pickle.load(f)
        print(f"Loaded {len(world_gdf)} features from checkpoint")
    else:
        print("Loading shapefile...")
        if not shapefile_path.exists():
            print(f"Error: Shapefile not found: {shapefile_path}")
            return

        world_gdf = load_world_shapefile(shapefile_path)
        if world_gdf is None:
            return
        print(f"Loaded {len(world_gdf)} features")

        # Save checkpoint
        print("Saving shapefile checkpoint...")
        with open(checkpoint_file, 'wb') as f:
            pickle.dump(world_gdf, f)
        print("Checkpoint saved")

    # Calculate unified color scales for each flood characteristic
    print("Calculating unified color scales...")
    color_ranges = {}

    for char in flood_characteristics:
        all_values = []
        for file_config in flood_files_config:
            flood_file = flood_data_dir / file_config['filename']
            if flood_file.exists():
                flood_data = load_flood_data(flood_file)
                if flood_data is not None and char in flood_data.columns:
                    values = flood_data[char].dropna()
                    # Only include non-zero values to focus on actual flood areas
                    non_zero_values = values[values > 0]
                    all_values.extend(non_zero_values.tolist())

        if all_values:
            # Use 5th and 95th percentiles for better visualization
            vmin = np.percentile(all_values, 5)
            vmax = np.percentile(all_values, 95)
            color_ranges[char] = {'vmin': vmin, 'vmax': vmax}
            print(f"  {char}: {vmin:.3f} - {vmax:.3f} (percentile method)")

    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    # Process each flood file and characteristic
    total_maps = 0
    for file_config in flood_files_config:
        flood_file = flood_data_dir / file_config['filename']
        flood_type = file_config.get('flood_type', 'Flood')
        year = file_config['year']
        scenario = file_config['scenario']

        print(f"\nProcessing {file_config['filename']}...")

        if not flood_file.exists():
            print(f"  File not found: {flood_file}")
            continue

        flood_data = load_flood_data(flood_file)
        if flood_data is None:
            continue

        # Create maps for each flood characteristic
        for char in flood_characteristics:
            if char in flood_data.columns:
                color_config = color_ranges.get(char, {})

                title = f"{char.replace('_', ' ').title()} - {flood_type.replace('Flood', ' Flood')} - {scenario} {year}"

                fig, ax = create_flood_map(
                    flood_data, world_gdf, char,
                    title=title, vmin=color_config.get('vmin'), vmax=color_config.get('vmax')
                )

                output_filename = f"{char}_{flood_type}_{scenario}_{year}.png"
                output_path = output_dir / output_filename
                plt.savefig(output_path, dpi=300, bbox_inches='tight')
                plt.close()

                print(f"  ✓ {output_filename}")
                total_maps += 1
            else:
                print(f"  Warning: Column '{char}' not found in {file_config['filename']}")

    print(f"\nCompleted! Generated {total_maps} flood maps in: {output_dir}")

if __name__ == "__main__":

    # ========== CONFIGURE YOUR FLOOD MAPPING HERE ==========

    # Define the flood files to process
    # (Auto-discover all coastal/pluvial/fluvial 100-year CSVs for 2020/2050/2100 in the folder)
    workflow_dir = Path(__file__).resolve().parent
    base_path = Path(os.environ.get('GLOBAL_RAIL_DATA_DIR', workflow_dir / 'data')) / 'process'
    flood_data_dir = base_path / "flood" / "global" / "Roger2025_process"
    flood_files_config = discover_flood_files_config(
        flood_data_dir=flood_data_dir,
        target_years=(2020, 2050, 2100),
        #include_flood_types=("combinedFlood", "coastalFlood", "pluvialFlood", "fluvialFlood"),
        include_flood_types=("combinedFlood",),
        include_ssp=("ssp245",),
        version_suffix="_v2",
    )
    print(f"Discovered {len(flood_files_config)} flood CSV files to map")
    for item in flood_files_config:
        print(f"  - {item['filename']}")

    # Define which flood characteristics to map
    flood_characteristics = [
        'average_flood_depth',
        #'area_inundated_km2'
    ]

    # ================================================================

    main(flood_files_config, flood_characteristics)
