#!/usr/bin/env python3

# =================================== IMPORTS =====================================
import geopandas as gpd
import pandas as pd
import numpy as np
import rasterio
import matplotlib.pyplot as plt
import pickle
import os
from pathlib import Path
from datetime import datetime
import warnings

warnings.filterwarnings('ignore')

# ========================= CONFIGURATION CONSTANTS ===============================
# Risk category thresholds (used in categorize_risk function)
'''
RISK_THRESHOLDS = {
    'VL': 0.25,   # Very Low: < 0.1
    'L':  0.55,    # Low: 0.1 - 0.3
    'M':  0.65,    # Medium: 0.3 - 0.5
    'H':  0.7,    # High: 0.5 - 0.7
    'VH': 0.8    # Very High: >= 0.7
}
'''
RISK_THRESHOLDS = {
    'VL': 0.2,   # Very Low: < 0.1
    'L':  0.4,    # Low: 0.1 - 0.3
    'M':  0.6,    # Medium: 0.3 - 0.5
    'H':  0.8,    # High: 0.5 - 0.7
    'VH': 1    # Very High: >= 0.7
}

# Risk visualization color scheme (ColorBrewer diverging palette)
RISK_COLORS = {
    'VL': '#2166ac',   # Deep blue (very low risk)
    'L': '#5aae61',    # Green (low risk)
    'M': '#fee08b',    # Yellow (medium risk)
    'H': '#f46d43',    # Orange (high risk)
    'VH': '#d73027'    # Red (very high risk)
}

# Risk category order (for consistent plotting and reporting)
RISK_CATEGORY_ORDER = ['VL', 'L', 'M', 'H', 'VH']


# ==================== MAIN CLASS: GlobalFloodRiskRatioBased =====================
class GlobalFloodRiskRatioBased:

    def __init__(
        self,
        ssp_scenario='SSP2',
        target_year=2050,
        use_track_exposure=False,
        output_prefix=None,
    ):

        # Store configuration
        self.ssp_scenario = ssp_scenario
        self.target_year = target_year
        env_use_v4 = os.environ.get("GLOBAL_METRO_USE_V4_TRACK_EXPOSURE", "").strip().lower()
        self.use_track_exposure = bool(use_track_exposure) or env_use_v4 in {"1", "true", "yes", "y"}
        self.output_prefix = (
            output_prefix
            if output_prefix is not None
            else os.environ.get("GLOBAL_METRO_RESULT_PREFIX", "")
        )

        # Define directory structure
        workflow_dir = Path(__file__).resolve().parent
        self.base_path = Path(os.environ.get('GLOBAL_RAIL_DATA_DIR', workflow_dir / 'data'))
        self.hazard_results_path = self.base_path / "results" / "flood_hazard"
        self.ssp_data_path = self.base_path / "data" / "process" / "population" / "SSP database"
        self.gdp_results_path = self.base_path / "results" / "GDP"
        self.results_path = self.base_path / "results" / "flood_risk"
        self.track_exposure_results_path = self.base_path / "results" / "track_exposure"

        # Create output directories if they don't exist
        self.results_path.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir = self.results_path / "checkpoints"
        self.checkpoint_dir.mkdir(exist_ok=True)

        # Initialize empty data containers (populated by load methods)
        self.hazard_data = {}           # {scenario_name: GeoDataFrame}
        self.vulnerability_data = {}    # {'total'/'elderly'/'education'/'combined': DataFrame}
        self.gdp_v3_data = None         # {scenario_name: numpy array} - GDP vulnerability (V3)
        self.track_exposure_v4_data = None  # {scenario_name: DataFrame} - total rail track-km-per-station index (V4)
        self.track_exposure_v4_meta = {}
        self.risk_results = {}          # {scenario_name: GeoDataFrame with risk calculations}

        # Print initialization summary
        print(f"Initialized Global Flood Risk Assessment (RATIO-BASED VULNERABILITY)")
        print(f"SSP Scenario: {ssp_scenario}, Target Year: {target_year}")
        print(f"Use V4 total-track-km-per-station log index: {self.use_track_exposure}")
        print(f"Output prefix: {self.output_prefix or '(none)'}")
        print(f"Results will be saved to: {self.results_path}")

    # ===================== SECTION 1: DATA LOADING METHODS ======================

    def load_hazard_data(self):

        print("\n" + "="*80)
        print("STEP 1: Loading Flood Hazard Data")
        print("="*80)

        # Locate checkpoint directory
        hazard_checkpoint_dir = self.hazard_results_path / "checkpoints"
        if not hazard_checkpoint_dir.exists():
            print(f"ERROR: Hazard checkpoint directory not found!")
            print(f"Expected location: {hazard_checkpoint_dir}")
            print(f"Please run FH_calculation.py first to generate hazard data.")
            return False

        # Find all hazard checkpoint files
        checkpoint_files = list(hazard_checkpoint_dir.glob("hazard_*.pkl"))
        if not checkpoint_files:
            print(f"ERROR: No hazard checkpoint files found in {hazard_checkpoint_dir}")
            print(f"Please run FH_calculation.py first.")
            return False

        print(f"Found {len(checkpoint_files)} hazard checkpoint files")

        # Categorize scenarios by flood type (for diagnostic reporting)
        scenario_names = [f.stem.replace('hazard_', '') for f in checkpoint_files]
        pluvial_count = sum(1 for s in scenario_names if 'pluvial' in s.lower())
        fluvial_count = sum(1 for s in scenario_names if 'fluvial' in s.lower())
        combined_count = sum(1 for s in scenario_names if 'combined' in s.lower())
        coastal_count = sum(1 for s in scenario_names if 'coastal' in s.lower())

        print(f"\nScenario breakdown by flood type:")
        print(f"  - Pluvial (rainfall): {pluvial_count} scenarios")
        print(f"  - Fluvial (river): {fluvial_count} scenarios")
        print(f"  - Combined (rainfall + river): {combined_count} scenarios")
        print(f"  - Coastal: {coastal_count} scenarios")

        if fluvial_count == 0:
            print(f"  WARNING: No fluvial scenarios found!")

        # Load each checkpoint file
        print(f"\nLoading hazard data...")
        for checkpoint_file in checkpoint_files:
            scenario_name = checkpoint_file.stem.replace('hazard_', '')
            try:
                with open(checkpoint_file, 'rb') as f:
                    hazard_gdf = pickle.load(f)
                    self.hazard_data[scenario_name] = hazard_gdf
                print(f"  [OK] {scenario_name}: {len(hazard_gdf):,} stations")
            except Exception as e:
                print(f"  [ERROR] Error loading {scenario_name}: {e}")

        print(f"\nSuccessfully loaded {len(self.hazard_data)} hazard scenarios")
        return True

    def load_gdp_vulnerability(self):
        """
        Load GDP vulnerability (V3) data from GDP_calculation.py checkpoint.
        Returns True if successful, False otherwise.
        """
        print("\n" + "="*80)
        print("STEP 2A: Loading GDP Vulnerability Data (V3)")
        print("="*80)

        gdp_checkpoint = self.gdp_results_path / "checkpoints" / "v3_all_scenarios.pkl"

        if not gdp_checkpoint.exists():
            print(f"[WARNING] GDP V3 checkpoint not found: {gdp_checkpoint}")
            print(f"GDP vulnerability will NOT be included in risk calculation.")
            print(f"To include GDP, run GDP_calculation.py first.")
            self.gdp_v3_data = None
            return False

        try:
            with open(gdp_checkpoint, 'rb') as f:
                self.gdp_v3_data = pickle.load(f)

            print(f"[OK] Loaded V3 data for {len(self.gdp_v3_data)} GDP scenarios")
            print(f"Available GDP scenarios:")
            for scenario in sorted(self.gdp_v3_data.keys())[:5]:
                v3_array = self.gdp_v3_data[scenario]
                print(f"  - {scenario}: {len(v3_array)} stations, V3 range [{v3_array.min():.3f}, {v3_array.max():.3f}]")
            if len(self.gdp_v3_data) > 5:
                print(f"  ... and {len(self.gdp_v3_data) - 5} more scenarios")

            return True

        except Exception as e:
            print(f"[ERROR] Error loading GDP V3 data: {e}")
            import traceback
            traceback.print_exc()
            self.gdp_v3_data = None
            return False

    def load_track_exposure_v4(self):
        """
        Load V4 total-track-km-per-station tables generated by TrackExposure_calculation.py.

        V4 is stored by scenario and shapeID. Station-level assignment to shapeID
        is handled later in calculate_flood_risk().
        """
        print("\n" + "="*80)
        print("STEP 2C: Loading Total Rail Track-Km-Per-Station Data (V4)")
        print("="*80)

        v4_checkpoint = (
            self.track_exposure_results_path
            / "checkpoints"
            / "v4_track_exposure_by_scenario.pkl"
        )

        if not v4_checkpoint.exists():
            print(f"[WARNING] V4 total-track-km-per-station checkpoint not found: {v4_checkpoint}")
            print("To include V4, run TrackExposure_calculation.py first.")
            self.track_exposure_v4_data = None
            self.track_exposure_v4_meta = {}
            return False

        try:
            with open(v4_checkpoint, "rb") as f:
                payload = pickle.load(f)

            if isinstance(payload, dict) and "scenario_tables" in payload:
                self.track_exposure_v4_data = payload["scenario_tables"]
                self.track_exposure_v4_meta = payload.get("normalization", {})
            elif isinstance(payload, dict):
                self.track_exposure_v4_data = payload
                self.track_exposure_v4_meta = {}
            else:
                raise TypeError("Unexpected V4 checkpoint format")

            print(f"[OK] Loaded V4 total-track-km-per-station data for {len(self.track_exposure_v4_data)} scenarios")
            if self.track_exposure_v4_meta:
                print(f"  Normalization: {self.track_exposure_v4_meta.get('method', 'n/a')}")
                scale = self.track_exposure_v4_meta.get(
                    "scale_km_p99",
                    self.track_exposure_v4_meta.get("scale_km_p98", np.nan),
                )
                print(f"  Robust scale: {scale:,.3f} exposed km/station")
            return True

        except Exception as e:
            print(f"[ERROR] Error loading V4 total-track-km-per-station data: {e}")
            import traceback
            traceback.print_exc()
            self.track_exposure_v4_data = None
            self.track_exposure_v4_meta = {}
            return False

    def _risk_checkpoint_name(self, scenario_name):
        return f"{self.output_prefix}risk_{scenario_name}.pkl"

    def _risk_csv_name(self, scenario_name):
        return f"{self.output_prefix}risk_results_RATIO_{scenario_name}.csv"

    def _risk_shp_name(self, scenario_name):
        return f"{self.output_prefix}risk_results_RATIO_{scenario_name}.shp"

    def _summary_name(self, filename_base, suffix):
        return f"{self.output_prefix}{filename_base}.{suffix}"

    def _load_or_build_station_admin_map(self, hazard_gdf):
        """
        Assign station points to Roger flood analysis units so V4 can be joined.
        """
        out_dir = self.track_exposure_results_path
        out_dir.mkdir(parents=True, exist_ok=True)
        cache_path = out_dir / "station_admin_shapeID.csv"

        station_ids = pd.Series(hazard_gdf["station_id"].astype(str).unique())
        if cache_path.exists():
            cached = pd.read_csv(cache_path, dtype={"station_id": str, "shapeID": str})
            if {"station_id", "shapeID"}.issubset(cached.columns):
                covered = cached["station_id"].astype(str).isin(station_ids).sum()
                if covered == len(station_ids):
                    return cached[["station_id", "shapeID"]]

        print("  [V4] Assigning stations to Roger flood analysis units...")
        admin_path = (
            self.base_path
            / "data"
            / "process"
            / "flood"
            / "global"
            / "Roger2025_process"
            / "all.shp"
        )
        admin = gpd.read_file(
            admin_path,
            columns=["shapeID", "Atot_km2", "geometry"],
        )
        if admin.crs is None:
            admin = admin.set_crs("EPSG:4326")
        else:
            admin = admin.to_crs("EPSG:4326")
        admin["admin_area_km2"] = pd.to_numeric(admin.get("Atot_km2"), errors="coerce")

        stations = hazard_gdf[["station_id", "geometry"]].copy()
        if stations.crs is None:
            stations = stations.set_crs("EPSG:4326")
        else:
            stations = stations.to_crs("EPSG:4326")
        stations["station_id"] = stations["station_id"].astype(str)
        stations = stations.drop_duplicates(subset=["station_id"])

        joined = gpd.sjoin(
            stations,
            admin[["shapeID", "admin_area_km2", "geometry"]],
            how="left",
            predicate="within",
        )

        missing = joined["shapeID"].isna()
        if missing.any():
            fallback = gpd.sjoin(
                stations.loc[stations["station_id"].isin(joined.loc[missing, "station_id"])],
                admin[["shapeID", "admin_area_km2", "geometry"]],
                how="left",
                predicate="intersects",
            )
            joined = pd.concat([joined.loc[~missing], fallback], ignore_index=True)

        joined = joined.sort_values(
            ["station_id", "admin_area_km2"],
            ascending=[True, True],
            na_position="last",
        )
        mapping = (
            joined.drop_duplicates(subset=["station_id"])
            [["station_id", "shapeID"]]
            .copy()
        )
        mapping.to_csv(cache_path, index=False, encoding="utf-8-sig")
        missing_count = int(mapping["shapeID"].isna().sum())
        print(f"  [V4] Station-admin map saved: {cache_path.name}; missing shapeID={missing_count:,}")
        return mapping

    def load_vulnerability_data(self):

        print("\n" + "="*80)
        print("STEP 2B: Loading Population Vulnerability Data (V1)")
        print("="*80)

        # Locate SSP database file
        ssp_excel_path = self.ssp_data_path / "SSP_Comprehensive.xlsx"
        if not ssp_excel_path.exists():
            print(f"ERROR: SSP database file not found!")
            print(f"Expected location: {ssp_excel_path}")
            return False

        print(f"Loading from: {ssp_excel_path}")
        print(f"SSP Scenario: {self.ssp_scenario}, Target Year: {self.target_year}")

        try:
            # Define sheet names based on SSP scenario
            total_sheet = f"Total_{self.ssp_scenario}"
            elderly_sheet = f"65Plus_{self.ssp_scenario}"
            # education_sheet = f"BlSecd_{self.ssp_scenario}"  # COMMENTED OUT: Not using education as vulnerability factor

            # Load TOTAL population (NEW - required for ratio calculation)
            print(f"\nLoading total population data...")
            total_data = pd.read_excel(ssp_excel_path, sheet_name=total_sheet)
            print(f"  [OK] Loaded {total_sheet}: {len(total_data)} countries/regions")

            # Load ELDERLY population (65+ years)
            print(f"Loading elderly population data...")
            elderly_data = pd.read_excel(ssp_excel_path, sheet_name=elderly_sheet)
            print(f"  [OK] Loaded {elderly_sheet}: {len(elderly_data)} countries/regions")

            # # Load LOW EDUCATION population (below secondary education)  # COMMENTED OUT: Not using education
            # print(f"Loading low education population data...")
            # education_data = pd.read_excel(ssp_excel_path, sheet_name=education_sheet)
            # print(f"  [OK] Loaded {education_sheet}: {len(education_data)} countries/regions")

            # Verify target year exists in all datasets
            missing_year = []
            if self.target_year not in total_data.columns:
                missing_year.append("total population")
            if self.target_year not in elderly_data.columns:
                missing_year.append("elderly population")
            # if self.target_year not in education_data.columns:  # COMMENTED OUT: Not using education
            #     missing_year.append("education data")

            if missing_year:
                print(f"ERROR: Target year {self.target_year} not found in: {', '.join(missing_year)}")
                print(f"Available years: {[c for c in total_data.columns if isinstance(c, int)]}")
                return False

            # Extract and rename columns for target year
            print(f"\nExtracting data for year {self.target_year}...")
            self.vulnerability_data = {
                'total': total_data[['shapeISO', 'COUNTRY', self.target_year]].rename(
                    columns={self.target_year: 'total_pop'}
                ),
                'elderly': elderly_data[['shapeISO', 'COUNTRY', self.target_year]].rename(
                    columns={self.target_year: 'elderly_pop'}
                ),
                # 'education': education_data[['shapeISO', 'COUNTRY', self.target_year]].rename(  # COMMENTED OUT: Not using education
                #     columns={self.target_year: 'low_education_pop'}
                # )
            }

            print(f"Successfully extracted vulnerability data for {self.target_year}")
            return True

        except Exception as e:
            print(f"ERROR loading vulnerability data: {e}")
            import traceback
            traceback.print_exc()
            return False

    # ============= SECTION 2: VULNERABILITY CALCULATION METHODS ==================

    def _load_vulnerability_for_year(self, year):
        """
        Helper method to load vulnerability data for a specific year.
        Used when scenario year differs from the default target_year.
        """
        try:
            ssp_excel_path = self.ssp_data_path / "SSP_Comprehensive.xlsx"

            # Load total and elderly population for the specific year
            total_sheet = f"Total_{self.ssp_scenario}"
            elderly_sheet = f"65Plus_{self.ssp_scenario}"

            total_data = pd.read_excel(ssp_excel_path, sheet_name=total_sheet)
            elderly_data = pd.read_excel(ssp_excel_path, sheet_name=elderly_sheet)

            # Check if year exists
            if year not in total_data.columns or year not in elderly_data.columns:
                return None

            # Extract data for the specific year
            total_df = total_data[['shapeISO', 'COUNTRY', year]].rename(columns={year: 'total_pop'})
            elderly_df = elderly_data[['shapeISO', 'COUNTRY', year]].rename(columns={year: 'elderly_pop'})

            # Merge
            vuln_merged = total_df.merge(elderly_df, on=['shapeISO', 'COUNTRY'], how='inner')

            # Handle missing data
            vuln_merged['total_pop'] = vuln_merged['total_pop'].fillna(1)
            vuln_merged['elderly_pop'] = vuln_merged['elderly_pop'].fillna(0)

            # Calculate elderly ratio
            elderly_ratio = vuln_merged['elderly_pop'] / vuln_merged['total_pop']
            elderly_ratio = elderly_ratio.fillna(0)

            # Normalize for reference
            elderly_ratio_array = elderly_ratio.values
            elderly_min, elderly_max = elderly_ratio_array.min(), elderly_ratio_array.max()
            if elderly_max > elderly_min:
                V1_normalized = (elderly_ratio_array - elderly_min) / (elderly_max - elderly_min)
            else:
                V1_normalized = np.zeros_like(elderly_ratio_array)

            # Store results
            vuln_merged['elderly_ratio'] = elderly_ratio
            vuln_merged['V1_elderly_normalized'] = V1_normalized
            vuln_merged['vulnerability_index'] = elderly_ratio  # Use raw ratio

            return vuln_merged

        except Exception as e:
            print(f"    [ERROR] Error loading vulnerability for year {year}: {e}")
            return None

    def calculate_normalized_vulnerability(self):

        print("\n" + "="*80)
        print("STEP 3: Calculating Ratio-Based Vulnerability Index (Elderly Only)")
        print("="*80)
        print("\nThis process calculates vulnerability as elderly population RATIO")
        print("to avoid bias towards populous countries like China and India.")

        # Merge population datasets (total and elderly only)
        print("\nMerging population datasets...")
        vulnerability_merged = (
            self.vulnerability_data['total']
            .merge(self.vulnerability_data['elderly'], on=['shapeISO', 'COUNTRY'], how='inner')
            # .merge(self.vulnerability_data['education'], on=['shapeISO', 'COUNTRY'], how='inner')  # COMMENTED OUT: Not using education
        )

        # Handle missing data (fill with safe defaults)
        vulnerability_merged['total_pop'] = vulnerability_merged['total_pop'].fillna(1)  # Avoid division by zero
        vulnerability_merged['elderly_pop'] = vulnerability_merged['elderly_pop'].fillna(0)
        # vulnerability_merged['low_education_pop'] = vulnerability_merged['low_education_pop'].fillna(0)  # COMMENTED OUT: Not using education

        print(f"Merged data for {len(vulnerability_merged)} countries/regions")

        # ----------------------- STEP 1: Calculate Raw Ratios -----------------------
        print("\n" + "-"*80)
        print("STEP 1/3: Calculating vulnerability as elderly population RATIO")
        print("-"*80)

        # Calculate elderly ratio (percentage of population that is elderly)
        elderly_ratio = vulnerability_merged['elderly_pop'] / vulnerability_merged['total_pop']
        elderly_ratio = elderly_ratio.fillna(0)

        # # Calculate low education ratio (percentage with below-secondary education)  # COMMENTED OUT: Not using education
        # education_ratio = vulnerability_merged['low_education_pop'] / vulnerability_merged['total_pop']
        # education_ratio = education_ratio.fillna(0)

        print(f"Elderly ratio (65+):")
        print(f"  Range: {elderly_ratio.min():.4f} - {elderly_ratio.max():.4f}")
        print(f"  Mean: {elderly_ratio.mean():.4f} (= {elderly_ratio.mean()*100:.1f}% average)")
        print(f"  Example: 0.15 means 15% of population is elderly")

        # print(f"\nLow education ratio (below secondary):")  # COMMENTED OUT: Not using education
        # print(f"  Range: {education_ratio.min():.4f} - {education_ratio.max():.4f}")
        # print(f"  Mean: {education_ratio.mean():.4f} (= {education_ratio.mean()*100:.1f}% average)")
        # print(f"  Example: 0.25 means 25% have low education")

        # --------------- STEP 2: Calculate Normalized Versions (Reference Only) ----------------
        print("\n" + "-"*80)
        print("STEP 2/3: Normalizing ratios to 0-1 range (for reference only)")
        print("-"*80)
        print("Note: These normalized values are SAVED but NOT USED in risk calculation")

        # Normalize elderly ratio using min-max normalization
        elderly_ratio_array = elderly_ratio.values
        elderly_min, elderly_max = elderly_ratio_array.min(), elderly_ratio_array.max()
        if elderly_max > elderly_min:
            V1_normalized = (elderly_ratio_array - elderly_min) / (elderly_max - elderly_min)
        else:
            V1_normalized = np.zeros_like(elderly_ratio_array)

        # # Normalize education ratio using min-max normalization  # COMMENTED OUT: Not using education
        # education_ratio_array = education_ratio.values
        # education_min, education_max = education_ratio_array.min(), education_ratio_array.max()
        # if education_max > education_min:
        #     V2_normalized = (education_ratio_array - education_min) / (education_max - education_min)
        # else:
        #     V2_normalized = np.zeros_like(education_ratio_array)

        print(f"V1 (normalized elderly): {V1_normalized.min():.3f} - {V1_normalized.max():.3f}")
        # print(f"V2 (normalized education): {V2_normalized.min():.3f} - {V2_normalized.max():.3f}")  # COMMENTED OUT: Not using education

        # ---------- STEP 3: Create Combined Index Using RAW Ratios (THE KEY STEP) -------------
        print("\n" + "-"*80)
        print("STEP 3/3: Creating vulnerability index using RAW RATIO (elderly only)")
        print("-"*80)
        print("IMPORTANT: We use RAW ratio, NOT normalized value!")

        # Vulnerability index = elderly ratio only (no averaging needed with single factor)
        vulnerability_index_raw = elderly_ratio

        # # Combined vulnerability = average of two raw ratios  # COMMENTED OUT: Not using education
        # vulnerability_index_raw = (elderly_ratio + education_ratio) / 2

        # Also calculate normalized version (for comparison, but not used)
        vulnerability_index_normalized = V1_normalized
        # vulnerability_index_normalized = (V1_normalized + V2_normalized) / 2  # COMMENTED OUT: Not using education

        print(f"\nVulnerability index (RAW elderly ratio):")
        print(f"  Range: {vulnerability_index_raw.min():.4f} - {vulnerability_index_raw.max():.4f}")
        print(f"  Mean: {vulnerability_index_raw.mean():.4f}")
        print(f"  Interpretation: 0.20 means 20% of population is elderly (65+)")

        print(f"\nVulnerability (normalized - for reference only):")
        print(f"  Range: {vulnerability_index_normalized.min():.3f} - {vulnerability_index_normalized.max():.3f}")
        print(f"  This is NOT used in risk calculation")

        # ------------------------ Store All Results -----------------------------
        # Save all calculated fields to the merged dataframe
        vulnerability_merged['elderly_ratio'] = elderly_ratio
        # vulnerability_merged['education_ratio'] = education_ratio  # COMMENTED OUT: Not using education
        vulnerability_merged['V1_elderly_normalized'] = V1_normalized  # Reference only
        # vulnerability_merged['V2_education_normalized'] = V2_normalized  # Reference only  # COMMENTED OUT: Not using education
        vulnerability_merged['vulnerability_index'] = vulnerability_index_raw  # ← Used in risk calculation

        # Store in class attribute
        self.vulnerability_data['combined'] = vulnerability_merged

        # Print summary
        print("\n" + "="*80)
        print("Successfully calculated ratio-based vulnerability index (elderly only)")
        print(f"Processed {len(vulnerability_merged)} countries/regions")
        print(f"vulnerability_index = elderly_ratio (RAW, preserves absolute meaning)")
        print(f"This approach avoids bias towards populous countries")
        print("="*80)

        return True

    # ==================== SECTION 3: RISK CALCULATION METHODS ====================

    def clear_risk_cache(self):

        print("\nClearing cached risk results...")
        risk_cache_files = list(self.checkpoint_dir.glob(f"{self.output_prefix}risk_*.pkl"))

        if not risk_cache_files:
            print("  No cached files to clear")
            return

        for cache_file in risk_cache_files:
            cache_file.unlink()
            print(f"  [OK] Deleted: {cache_file.name}")

        print(f"Cleared {len(risk_cache_files)} cached risk files")

    def load_cached_risk_results(self, scenarios_to_load=None):
        """
        Load station-level risk GeoDataFrames from saved checkpoints:
            self.checkpoint_dir / risk_{scenario_name}.pkl

        This is the fastest path for generating new visualizations without re-running
        hazard/vulnerability/risk calculations.

        Args:
            scenarios_to_load: optional list of scenario names (without 'risk_' prefix).
                               If None, loads all risk_*.pkl in the checkpoint directory.

        Returns:
            True if at least one scenario was loaded, else False.
        """
        print("\n" + "="*80)
        print("FAST MODE: Loading Cached Risk Results")
        print("="*80)

        if scenarios_to_load is None:
            checkpoint_files = list(self.checkpoint_dir.glob(f"{self.output_prefix}risk_*.pkl"))
        else:
            checkpoint_files = [
                self.checkpoint_dir / self._risk_checkpoint_name(s)
                for s in scenarios_to_load
            ]

        if not checkpoint_files:
            print(f"[ERROR] No cached risk checkpoints found in: {self.checkpoint_dir}")
            print("        Expected files like: risk_<scenario_name>.pkl")
            return False

        loaded = 0
        for p in sorted(checkpoint_files):
            if not p.exists():
                print(f"  [WARNING] Missing checkpoint: {p.name}")
                continue
            try:
                expected_prefix = f"{self.output_prefix}risk_"
                if p.stem.startswith(expected_prefix):
                    scenario_name = p.stem[len(expected_prefix):]
                else:
                    scenario_name = p.stem.replace("risk_", "", 1)
                with open(p, "rb") as f:
                    self.risk_results[scenario_name] = pickle.load(f)
                loaded += 1
                print(f"  [OK] Loaded {scenario_name}: {len(self.risk_results[scenario_name]):,} stations")
            except Exception as e:
                print(f"  [ERROR] Failed to load {p.name}: {e}")

        print(f"[DONE] Loaded {loaded} cached risk scenarios")
        return loaded > 0

    def calculate_flood_risk(self, force_recalculate=False):

        print("\n" + "="*80)
        print(f"STEP 4: Calculating Flood Risk ({len(self.hazard_data)} scenarios)")
        print("="*80)

        if self.use_track_exposure and self.track_exposure_v4_data is None:
            self.load_track_exposure_v4()

        active_components = ["V1"]
        if self.gdp_v3_data is not None:
            active_components.append("V3")
        if self.use_track_exposure and self.track_exposure_v4_data is not None:
            active_components.append("V4")
        if self.use_track_exposure:
            print(
                f"Risk Formula: flood_risk = H^0.5 x "
                f"[({' + '.join(active_components)}) / {len(active_components)}]^0.5"
            )
            print(f"  Where V1 = elderly ratio (demographic vulnerability)")
            if "V3" in active_components:
                print(f"  Where V3 = GDP vulnerability (economic vulnerability)")
            if "V4" in active_components:
                print(f"  Where V4 = log-normalized total rail-track km per station")

        # Determine risk formula based on GDP data availability
        if (not self.use_track_exposure) and self.gdp_v3_data is not None:
            print(f"Risk Formula: flood_risk = H^0.5 × [(V1 + V3) / 2]^0.5")
            print(f"  Where V1 = elderly ratio (demographic vulnerability)")
            print(f"  Where V3 = GDP vulnerability (economic vulnerability)")
        elif not self.use_track_exposure:
            print(f"Risk Formula: flood_risk = H^0.5 × V1^0.5")
            print(f"  Where V1 = elderly ratio (GDP V3 not available)")

        print(f"Using RAW RATIOS for vulnerability (not normalized)")
        print(f"NOTE: Vulnerability year will be extracted from each scenario name")

        # Clear cache if requested
        if force_recalculate:
            self.clear_risk_cache()

        # Process each flood scenario
        for scenario_name, hazard_gdf in self.hazard_data.items():
            print("\n" + "-"*80)
            print(f"Processing: {scenario_name}")
            print("-"*80)

            # Extract year from scenario name (e.g., "coastalFlood_depth100yr_ssp245_2020_v2" -> 2020)
            import re
            year_match = re.search(r'_(\d{4})(?:_|$)', scenario_name)
            if year_match:
                scenario_year = int(year_match.group(1))
                print(f"  [YEAR] Detected scenario year: {scenario_year}")
            else:
                scenario_year = self.target_year
                print(f"  [WARNING] Could not extract year from scenario name, using default: {scenario_year}")

            # Load vulnerability data for the specific year
            if not hasattr(self, '_vulnerability_cache'):
                self._vulnerability_cache = {}

            if scenario_year not in self._vulnerability_cache:
                print(f"  Loading vulnerability data for year {scenario_year}...")
                # Load vulnerability for this specific year
                temp_vuln = self._load_vulnerability_for_year(scenario_year)
                if temp_vuln is not None:
                    self._vulnerability_cache[scenario_year] = temp_vuln
                    print(f"  [OK] Loaded and cached vulnerability for {scenario_year}")
                else:
                    print(f"  [WARNING] Failed to load vulnerability for {scenario_year}, using default year {self.target_year}")
                    scenario_year = self.target_year
                    if scenario_year not in self._vulnerability_cache:
                        self._vulnerability_cache[scenario_year] = self.vulnerability_data['combined']

            vulnerability_df = self._vulnerability_cache[scenario_year]

            # Load GDP V3 for this scenario (match SSP + Year)
            gdp_v3_array = None
            if self.gdp_v3_data is not None:
                # Round year to nearest GDP projection year (2030, 2040, 2050, ..., 2100)
                gdp_years = [2030, 2040, 2050, 2060, 2070, 2080, 2090, 2100]
                gdp_year = min(gdp_years, key=lambda x: abs(x - scenario_year))
                gdp_scenario = f"{self.ssp_scenario}_{gdp_year}"

                if gdp_scenario in self.gdp_v3_data:
                    gdp_v3_array = self.gdp_v3_data[gdp_scenario]
                    print(f"  [OK] Using GDP V3 from {gdp_scenario} (matched from year {scenario_year})")
                else:
                    print(f"  [WARNING] GDP scenario {gdp_scenario} not found, V3 will not be used")

            # Check for cached results
            checkpoint_file = self.checkpoint_dir / self._risk_checkpoint_name(scenario_name)
            if checkpoint_file.exists() and not force_recalculate:
                print(f"  [CACHE] Loading cached results from {checkpoint_file.name}")
                with open(checkpoint_file, 'rb') as f:
                    risk_gdf = pickle.load(f)
                    self.risk_results[scenario_name] = risk_gdf
                print(f"  [OK] Loaded {len(risk_gdf):,} stations from cache")
                continue

            # Verify required columns exist
            if 'country' not in hazard_gdf.columns:
                print(f"  [ERROR] 'country' column missing in hazard data. Skipping.")
                continue

            # ------------------------ Join Hazard + Vulnerability -----------------------
            print(f"  Merging hazard data ({len(hazard_gdf):,} stations) with vulnerability data (year {scenario_year})...")

            risk_gdf = hazard_gdf.merge(
                vulnerability_df,
                left_on='country',    # From hazard data
                right_on='COUNTRY',   # From vulnerability data
                how='left'            # Keep all stations even if country not in SSP data
            )

            # Handle missing vulnerability data (countries not in SSP database)
            missing_vuln_count = risk_gdf['vulnerability_index'].isna().sum()
            if missing_vuln_count > 0:
                median_vuln = vulnerability_df['vulnerability_index'].median()
                risk_gdf['vulnerability_index'] = risk_gdf['vulnerability_index'].fillna(median_vuln)
                print(f"  [INFO] Filled {missing_vuln_count} missing V1 values with median ({median_vuln:.4f})")

            # Add rail-track exposure V4 if requested and available for this flood scenario.
            v4_available = (
                self.use_track_exposure
                and self.track_exposure_v4_data is not None
                and scenario_name in self.track_exposure_v4_data
            )
            if self.use_track_exposure:
                if v4_available:
                    station_admin = self._load_or_build_station_admin_map(hazard_gdf)
                    v4_table = self.track_exposure_v4_data[scenario_name].copy()
                    v4_cols = [
                        "shapeID",
                        "v4_track_exposure",
                        "v4_track_km_per_station",
                        "v4_exposed_track_km_per_station",
                        "v4_exposed_track_per_station",
                        "v4_station_count",
                        "v4_track_length_km",
                        "v4_exposed_track_km",
                        "v4_total_track_km",
                        "v4_area_fraction_inundated",
                    ]
                    v4_cols = [c for c in v4_cols if c in v4_table.columns]
                    station_admin["station_id"] = station_admin["station_id"].astype(str)
                    risk_gdf["station_id"] = risk_gdf["station_id"].astype(str)
                    risk_gdf = risk_gdf.merge(station_admin, on="station_id", how="left")
                    risk_gdf = risk_gdf.merge(v4_table[v4_cols], on="shapeID", how="left")
                    for col in [
                        "v4_track_exposure",
                        "v4_track_km_per_station",
                        "v4_exposed_track_km_per_station",
                        "v4_exposed_track_per_station",
                        "v4_station_count",
                        "v4_track_length_km",
                        "v4_exposed_track_km",
                        "v4_total_track_km",
                        "v4_area_fraction_inundated",
                    ]:
                        if col not in risk_gdf.columns:
                            risk_gdf[col] = 0.0
                        risk_gdf[col] = pd.to_numeric(risk_gdf[col], errors="coerce").fillna(0.0)
                    print(
                        f"  [INFO] Added V4 total-track-per-station log index; "
                        f"range [{risk_gdf['v4_track_exposure'].min():.3f}, "
                        f"{risk_gdf['v4_track_exposure'].max():.3f}]"
                    )
                else:
                    risk_gdf["v4_track_exposure"] = 0.0
                    risk_gdf["v4_track_km_per_station"] = 0.0
                    risk_gdf["v4_exposed_track_km_per_station"] = 0.0
                    risk_gdf["v4_exposed_track_per_station"] = 0.0
                    risk_gdf["v4_station_count"] = 0.0
                    risk_gdf["v4_track_length_km"] = 0.0
                    risk_gdf["v4_exposed_track_km"] = 0.0
                    risk_gdf["v4_total_track_km"] = 0.0
                    risk_gdf["v4_area_fraction_inundated"] = 0.0
                    print(f"  [WARNING] V4 scenario {scenario_name} not found; using zero V4 total-track-per-station log index")

            # Add GDP V3 to risk calculation if available
            if gdp_v3_array is not None:
                # Add V3 column to GeoDataFrame
                risk_gdf['gdp_vulnerability'] = gdp_v3_array

                vulnerability_components = ['vulnerability_index', 'gdp_vulnerability']
                if self.use_track_exposure:
                    vulnerability_components.append('v4_track_exposure')
                risk_gdf['combined_vulnerability'] = risk_gdf[vulnerability_components].mean(axis=1)

                print(f"  [INFO] Combined vulnerability = mean({', '.join(vulnerability_components)})")
                print(f"    V1 range: [{risk_gdf['vulnerability_index'].min():.3f}, {risk_gdf['vulnerability_index'].max():.3f}]")
                print(f"    V3 range: [{risk_gdf['gdp_vulnerability'].min():.3f}, {risk_gdf['gdp_vulnerability'].max():.3f}]")
                if self.use_track_exposure:
                    print(f"    V4 range: [{risk_gdf['v4_track_exposure'].min():.3f}, {risk_gdf['v4_track_exposure'].max():.3f}]")
                print(f"    Combined range: [{risk_gdf['combined_vulnerability'].min():.3f}, {risk_gdf['combined_vulnerability'].max():.3f}]")
            else:
                # No GDP data - use V1 only
                risk_gdf['gdp_vulnerability'] = 1.0  # Neutral value
                vulnerability_components = ['vulnerability_index']
                if self.use_track_exposure:
                    vulnerability_components.append('v4_track_exposure')
                risk_gdf['combined_vulnerability'] = risk_gdf[vulnerability_components].mean(axis=1)
                print(f"  [INFO] Combined vulnerability = mean({', '.join(vulnerability_components)})")

            # -------------------------- Calculate Flood Risk ----------------------------
            # Apply the core risk formula with combined vulnerability
            risk_gdf['flood_risk'] = (
                (risk_gdf['hazard_level'] ** 0.5) *
                (risk_gdf['combined_vulnerability'] ** 0.5)
            )

            # Print sample calculation for transparency
            sample_idx = 0
            sample_hazard = risk_gdf['hazard_level'].iloc[sample_idx]
            sample_v1 = risk_gdf['vulnerability_index'].iloc[sample_idx]
            sample_v3 = risk_gdf['gdp_vulnerability'].iloc[sample_idx]
            sample_v4 = risk_gdf['v4_track_exposure'].iloc[sample_idx] if 'v4_track_exposure' in risk_gdf.columns else None
            sample_vuln = risk_gdf['combined_vulnerability'].iloc[sample_idx]
            sample_risk = risk_gdf['flood_risk'].iloc[sample_idx]

            print(f"\n  Sample calculation (station 0):")
            print(f"    Hazard (H): {sample_hazard:.4f} -> sqrt = {sample_hazard**0.5:.4f}")
            print(f"    Elderly (V1): {sample_v1:.4f}")
            if gdp_v3_array is not None:
                print(f"    GDP (V3): {sample_v3:.4f}")
                if sample_v4 is not None and self.use_track_exposure:
                    print(f"    Exposed-track-km-per-station index (V4): {sample_v4:.4f}")
                    print(f"    Combined V: mean(V1, V3, V4) = {sample_vuln:.4f}")
                else:
                    print(f"    Combined V: ({sample_v1:.4f} + {sample_v3:.4f}) / 2 = {sample_vuln:.4f}")
            else:
                if sample_v4 is not None and self.use_track_exposure:
                    print(f"    Exposed-track-km-per-station index (V4): {sample_v4:.4f}")
                    print(f"    Combined V: mean(V1, V4) = {sample_vuln:.4f}")
                else:
                    print(f"    Combined V: {sample_vuln:.4f} (V1 only)")
            print(f"    Combined V -> sqrt = {sample_vuln**0.5:.4f}")
            print(f"    Risk: {sample_hazard**0.5:.4f} × {sample_vuln**0.5:.4f} = {sample_risk:.4f}")

            # ----------------------- Categorize Risk Levels ----------------------------
            def categorize_risk(risk_value):
                """Assign risk category based on threshold values"""
                if risk_value < RISK_THRESHOLDS['VL']:
                    return 'VL'
                elif risk_value < RISK_THRESHOLDS['L']:
                    return 'L'
                elif risk_value < RISK_THRESHOLDS['M']:
                    return 'M'
                elif risk_value < RISK_THRESHOLDS['H']:
                    return 'H'
                else:
                    return 'VH'

            risk_gdf['risk_category'] = risk_gdf['flood_risk'].apply(categorize_risk)

            # --------------------------- Save and Report -------------------------------
            # Store in class attribute
            self.risk_results[scenario_name] = risk_gdf

            # Save checkpoint for future runs
            with open(checkpoint_file, 'wb') as f:
                pickle.dump(risk_gdf, f)

            # Print statistics
            risk_min, risk_max = risk_gdf['flood_risk'].min(), risk_gdf['flood_risk'].max()
            risk_mean = risk_gdf['flood_risk'].mean()
            risk_median = risk_gdf['flood_risk'].median()
            risk_counts = risk_gdf['risk_category'].value_counts().to_dict()

            print(f"\n  [OK] Calculated risk for {len(risk_gdf):,} stations")
            print(f"  Risk statistics:")
            print(f"    Range: {risk_min:.4f} - {risk_max:.4f}")
            print(f"    Mean: {risk_mean:.4f}, Median: {risk_median:.4f}")
            print(f"  Risk category distribution:")
            for cat in RISK_CATEGORY_ORDER:
                count = risk_counts.get(cat, 0)
                pct = (count / len(risk_gdf) * 100) if len(risk_gdf) > 0 else 0
                print(f"    {cat}: {count:,} stations ({pct:.1f}%)")

        print("\n" + "="*80)
        print(f"Risk calculation complete for all {len(self.risk_results)} scenarios")
        print("="*80)
        return True

    # ================= SECTION 4: SUMMARY STATISTICS METHODS ====================

    def generate_risk_summary(self):

        print("\n" + "="*80)
        print("STEP 5: Generating Summary Statistics and Comprehensive Data")
        print("="*80)

        summary_stats = {}

        for scenario_name, risk_gdf in self.risk_results.items():
            print(f"\nProcessing summary for: {scenario_name}")

            total_stations = len(risk_gdf)
            risk_category_counts = risk_gdf['risk_category'].value_counts().to_dict()

            # Calculate percentages for each category
            risk_percentages = {}
            for category in RISK_CATEGORY_ORDER:
                count = risk_category_counts.get(category, 0)
                percentage = (count / total_stations * 100) if total_stations > 0 else 0
                risk_percentages[f'{category}_pct'] = round(percentage, 2)

            # Compile statistics
            stats = {
                'total_stations': total_stations,
                'by_station_type': risk_gdf['station_type'].value_counts().to_dict(),
                'by_risk_category': risk_category_counts,
                'stations_at_high_risk': len(risk_gdf[risk_gdf['flood_risk'] > 0.6]),
                'mean_risk': risk_gdf['flood_risk'].mean(),
                'median_risk': risk_gdf['flood_risk'].median(),
                **risk_percentages
            }
            summary_stats[scenario_name] = stats

            print(f"  Total: {total_stations:,} stations")
            print(f"  High risk (>0.6): {stats['stations_at_high_risk']:,} stations")
            print(f"  Mean risk: {stats['mean_risk']:.3f}")

        # Convert to DataFrame and save
        summary_df = pd.DataFrame(summary_stats).T

        # Extract all years from scenarios to include in filename
        years_set = set()
        for scenario_name in summary_stats.keys():
            import re
            year_match = re.search(r'_(\d{4})(?:_|$)', scenario_name)
            if year_match:
                years_set.add(year_match.group(1))

        # Create filename with all years represented
        if years_set:
            years_str = "_".join(sorted(years_set))
            filename_base = f"flood_risk_summary_RATIO_{self.ssp_scenario}_{years_str}"
        else:
            filename_base = f"flood_risk_summary_RATIO_{self.ssp_scenario}_ALL"

        # Try to save as Excel with multiple sheets (requires openpyxl)
        try:
            import openpyxl
            output_path = self.results_path / self._summary_name(filename_base, "xlsx")

            with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
                # Sheet 1: Summary statistics (scenario-level)
                summary_df.to_excel(writer, sheet_name='Summary_Statistics')

                # Sheet 2: Comprehensive station-level data
                self._save_comprehensive_station_data(writer)

            print(f"\nSummary saved to: {output_path.name}")
            print(f"  - Sheet 'Summary_Statistics': Scenario-level statistics")
            print(f"  - Sheet 'Comprehensive_Data': Station-level details (all scenarios)")

        except ImportError:
            # Fallback to CSV if openpyxl not available
            output_path = self.results_path / self._summary_name(filename_base, "csv")
            summary_df.to_csv(output_path)
            print(f"\nSummary statistics saved to: {output_path.name} (CSV format)")
            print(f"Note: Install openpyxl for comprehensive Excel output with multiple sheets")

        return summary_stats

    def _save_comprehensive_station_data(self, excel_writer):
        """
        Save comprehensive station-level data, one sheet per scenario.
        Includes: country, station name, station type, V1, V3, H, R for easy checking.

        Note: Saves each scenario as a separate sheet due to Excel's 1M row limit.
        """
        print("\n  Generating comprehensive station-level data (one sheet per scenario)...")

        total_records = 0
        sheets_created = 0

        for scenario_name, risk_gdf in sorted(self.risk_results.items()):
            # Create a simplified DataFrame with key columns for verification
            scenario_data = pd.DataFrame({
                'country': risk_gdf['country'],
                'station_name': risk_gdf.get('name', 'N/A'),  # Station name if available
                'station_type': risk_gdf['station_type'],
                'V1_elderly': risk_gdf['vulnerability_index'].round(4),
                'V3_gdp': risk_gdf['gdp_vulnerability'].round(4),
                'V4_track_exposure': risk_gdf.get('v4_track_exposure', pd.Series(0.0, index=risk_gdf.index)).round(4),
                'V4_track_km_per_station': risk_gdf.get('v4_track_km_per_station', pd.Series(0.0, index=risk_gdf.index)).round(4),
                'V4_exposed_track_km_per_station': risk_gdf.get('v4_exposed_track_km_per_station', pd.Series(0.0, index=risk_gdf.index)).round(4),
                'V4_station_count': risk_gdf.get('v4_station_count', pd.Series(0.0, index=risk_gdf.index)),
                'V4_track_length_km': risk_gdf.get('v4_track_length_km', risk_gdf.get('v4_total_track_km', pd.Series(0.0, index=risk_gdf.index))).round(4),
                'V4_exposed_track_km': risk_gdf.get('v4_exposed_track_km', pd.Series(0.0, index=risk_gdf.index)).round(4),
                'V_combined': risk_gdf['combined_vulnerability'].round(4),
                'H_hazard': risk_gdf['hazard_level'].round(4),
                'R_risk': risk_gdf['flood_risk'].round(4),
                'risk_category': risk_gdf['risk_category'],
                'hazard_category': risk_gdf.get('hazard_category', 'N/A')
            })

            # Sort by risk (descending) for easy review of high-risk stations
            scenario_data = scenario_data.sort_values(by='R_risk', ascending=False)

            # Create sheet name (Excel limit: 31 characters)
            # Clean and truncate scenario name for sheet name
            sheet_name = scenario_name.replace('_', '').replace('Flood', '').replace('depth', 'd').replace('ssp', 's').replace('100yr', '100')[:31]

            # Save to Excel sheet
            scenario_data.to_excel(excel_writer, sheet_name=sheet_name, index=False)

            total_records += len(scenario_data)
            sheets_created += 1

            print(f"    [OK] {scenario_name[:50]}: {len(scenario_data):,} stations -> sheet '{sheet_name}'")

        print(f"\n    Total: {sheets_created} scenario sheets, {total_records:,} station records")
        print(f"    Columns: country, station_name, station_type, V1, V3, V4, V_combined, H, R, risk_category")

    # =================== SECTION 5: VISUALIZATION METHODS ========================

    def load_flood_rasters(self):

        print("\nLoading flood depth rasters for background maps...")

        flood_raster_dir = self.base_path / "results" / "flood"
        raster_files = list(flood_raster_dir.glob("flood_depth_*.tif"))

        if not raster_files:
            print(f"  [INFO] No flood raster files found in {flood_raster_dir}")
            print(f"  Maps will be generated without flood depth background")
            return False

        self.flood_rasters = {}
        for raster_file in raster_files:
            try:
                # Extract scenario name from filename
                # E.g., "flood_depth_pluvial_depth100yr_1km.tif" becomes "pluvial_depth100yr"
                scenario_name = (raster_file.stem
                                .replace('flood_depth_', '')
                                .replace('_1km', ''))

                # Load raster metadata (not the actual data - that's loaded during plotting)
                with rasterio.open(raster_file) as src:
                    self.flood_rasters[scenario_name] = {
                        'path': raster_file,
                        'meta': src.meta.copy(),
                        'bounds': src.bounds,
                        'crs': src.crs
                    }
                print(f"  [OK] {scenario_name}")
            except Exception as e:
                print(f"  [ERROR] Error loading {raster_file.name}: {e}")

        print(f"Total rasters loaded: {len(self.flood_rasters)}")
        return len(self.flood_rasters) > 0

    def plot_risk_maps(self, scenarios_to_plot=None, force_regenerate=False):

        print("\n" + "="*80)
        print("STEP 6: Generating Risk Maps (Flood + Admin Backgrounds)")
        print("="*80)

        # Determine which scenarios to plot
        if scenarios_to_plot is None:
            scenarios_to_plot = list(self.risk_results.keys())

        print(f"Generating maps for {len(scenarios_to_plot)} scenarios...")
        print(f"  - Flood background maps: risk_map_RATIO_*.png")
        print(f"  - Admin background maps: risk_map_ADMIN_*.png")

        # Load flood rasters for backgrounds
        if not hasattr(self, 'flood_rasters'):
            self.load_flood_rasters()

        # Generate maps for each scenario (both flood and admin backgrounds)
        for scenario in scenarios_to_plot:
            if scenario not in self.risk_results:
                print(f"  [WARNING] No risk data for '{scenario}'. Skipping.")
                continue

            risk_gdf = self.risk_results[scenario]

            # Generate flood background map
            # self._plot_risk_map_flood_background(scenario, risk_gdf, RISK_COLORS, force_regenerate)

            # Generate admin background map
            self._plot_risk_map_admin_background(scenario, risk_gdf, RISK_COLORS, force_regenerate)

    def plot_risk_maps_adm2(self, scenarios_to_plot=None, force_regenerate=False, agg_method="mean", min_stations=1):
        """
        Generate ADM2 choropleth maps where each second-level administrative polygon
        is colored by aggregated station flood risk within that polygon.

        Output: risk_map_ADM2_<scenario>.png

        Args:
            scenarios_to_plot: list of scenario names in self.risk_results. If None, uses all.
            force_regenerate: overwrite existing outputs if True.
            agg_method: aggregation for flood_risk ("mean", "median", "p95", "max", "sum").
            min_stations: polygons with fewer than this many joined stations will be left as NaN.
        """
        print("\n" + "="*80)
        print("STEP 6B: Generating ADM2 Risk Choropleth Maps")
        print("="*80)

        if scenarios_to_plot is None:
            scenarios_to_plot = list(self.risk_results.keys())

        print(f"Generating ADM2 maps for {len(scenarios_to_plot)} scenarios...")
        print(f"  - Output: risk_map_ADM2_*.png")
        print(f"  - ADM2 file: {self.base_path / 'data' / 'collected' / 'geoBoundaries' / 'geoBoundariesCGAZ_ADM2' / 'geoBoundariesCGAZ_ADM2.shp'}")
        print(f"  - Aggregation: {agg_method} (min_stations={min_stations})")

        for scenario in scenarios_to_plot:
            if scenario not in self.risk_results:
                print(f"  [WARNING] No risk data for '{scenario}'. Skipping.")
                continue
            risk_gdf = self.risk_results[scenario]
            self._plot_risk_map_adm2_background(
                scenario=scenario,
                risk_gdf=risk_gdf,
                force_regenerate=force_regenerate,
                agg_method=agg_method,
                min_stations=min_stations,
            )

    def plot_risk_maps_adm1(self, scenarios_to_plot=None, force_regenerate=False, agg_method="mean", min_stations=1):
        """
        Generate ADM1 choropleth maps where each first-level administrative polygon
        is colored by aggregated station flood risk within that polygon.

        Output: risk_map_ADM1_<scenario>.png

        Args:
            scenarios_to_plot: list of scenario names in self.risk_results. If None, uses all.
            force_regenerate: overwrite existing outputs if True.
            agg_method: aggregation for flood_risk ("mean", "median", "p95", "max", "sum").
            min_stations: polygons with fewer than this many joined stations will be left as NaN.
        """
        print("\n" + "="*80)
        print("STEP 6C: Generating ADM1 Risk Choropleth Maps")
        print("="*80)

        if scenarios_to_plot is None:
            scenarios_to_plot = list(self.risk_results.keys())

        print(f"Generating ADM1 maps for {len(scenarios_to_plot)} scenarios...")
        print(f"  - Output: risk_map_ADM1_*.png")
        print(f"  - ADM1 file: {self.base_path / 'data' / 'collected' / 'geoBoundaries' / 'geoBoundariesCGAZ_ADM1' / 'geoBoundariesCGAZ_ADM1.shp'}")
        print(f"  - Aggregation: {agg_method} (min_stations={min_stations})")

        for scenario in scenarios_to_plot:
            if scenario not in self.risk_results:
                print(f"  [WARNING] No risk data for '{scenario}'. Skipping.")
                continue
            risk_gdf = self.risk_results[scenario]
            self._plot_risk_map_adm1_background(
                scenario=scenario,
                risk_gdf=risk_gdf,
                force_regenerate=force_regenerate,
                agg_method=agg_method,
                min_stations=min_stations,
            )

    def _plot_risk_map_flood_background(self, scenario, risk_gdf, risk_colors, force_regenerate):

        # Check if map already exists
        output_path = self.results_path / f"risk_map_RATIO_{scenario}.png"
        if output_path.exists() and not force_regenerate:
            print(f"  [INFO] Map already exists: {output_path.name}")
            return

        print(f"  Generating map: {scenario}")

        # Create figure and axis
        fig, ax = plt.subplots(1, 1, figsize=(20, 12))
        ax.set_facecolor("white")

        # -------------------- Plot Flood Depth Background ------------------------
        raster_info = self.flood_rasters.get(scenario) if hasattr(self, 'flood_rasters') else None
        if raster_info:
            try:
                with rasterio.open(raster_info['path']) as src:
                    # Read flood depth data
                    flood_data = src.read(1)
                    flood_data = np.where(flood_data == src.nodata, np.nan, flood_data)

                    # Plot as image with purple color scheme
                    extent = [src.bounds.left, src.bounds.right, src.bounds.bottom, src.bounds.top]
                    im = ax.imshow(flood_data, extent=extent, cmap='BuPu', alpha=0.3, vmin=0, vmax=2.0)

                    # Add colorbar for flood depth
                    cbar = plt.colorbar(im, ax=ax, shrink=0.4, pad=0.02)
                    cbar.set_label('Flood Depth (m)', rotation=270, labelpad=20, fontsize=22)
                    cbar.ax.tick_params(labelsize=20)
            except Exception as e:
                print(f"    [WARNING] Could not load flood raster: {e}")

        # -------------------- Plot ADM0 Boundaries ------------------------------
        self._plot_adm0_boundaries(ax, target_crs=getattr(risk_gdf, "crs", None))

        # ----------------------- Plot Risk Stations ------------------------------
        self._plot_risk_stations(ax, risk_gdf, risk_colors)

        # ----------------------- Add Map Decorations -----------------------------
        # Title
        ax.set_title(
            f'Global Metro Station Flood Risk (RATIO-BASED)\n{scenario.replace("_", " ").title()}',
            fontsize=24, fontweight='bold', pad=20
        )

        # Axis labels and ticks
        ax.set_xlabel('Longitude', fontsize=24)
        ax.set_ylabel('Latitude', fontsize=24)
        ax.tick_params(axis='both', labelsize=22)

        # No grid (clean background)
        ax.grid(False)

        # Set global extent
        ax.set_xlim(-180, 180)
        ax.set_ylim(-60, 75)

        # Add border
        for spine in ax.spines.values():
            spine.set_edgecolor('gray')
            spine.set_linewidth(0.8)

        # Add pie chart showing risk distribution
        self._add_risk_pie_chart(ax, risk_gdf, risk_colors)

        # ----------------------- Save Figure -------------------------------------
        # Set exact figure size and margins - NO bbox_inches to ensure consistent dimensions
        fig.set_size_inches(20, 12)
        fig.subplots_adjust(left=0.07, right=0.95, top=0.95, bottom=0.07)
        plt.savefig(output_path, dpi=300, facecolor='white', bbox_inches='tight', pad_inches=0.08)
        plt.close()

        print(f"    [OK] Saved: {output_path.name}")

    def _plot_risk_map_admin_background(self, scenario, risk_gdf, risk_colors, force_regenerate):
        """
        Internal method to create a risk map with administrative boundary background.
        Uses geopandas naturalearth_lowres dataset for country boundaries.
        """
        # Check if map already exists
        output_path = self.results_path / f"{self.output_prefix}risk_map_ADMIN_{scenario}.png"
        if output_path.exists() and not force_regenerate:
            print(f"  [INFO] Admin map already exists: {output_path.name}")
            return

        print(f"  Generating admin base map: {scenario}")

        # Create figure and axis
        fig, ax = plt.subplots(1, 1, figsize=(20, 12))

        # -------------------- Plot Administrative Boundaries (ADM0) -------------
        self._plot_adm0_boundaries(ax, target_crs=getattr(risk_gdf, "crs", None))

        # ----------------------- Plot Risk Stations ------------------------------
        self._plot_risk_stations(ax, risk_gdf, risk_colors)

        # ----------------------- Add Map Decorations -----------------------------
        # Title
        ax.set_title(
            f'Global Metro Station Flood Risk (ADMIN BASE)\n{scenario.replace("_", " ").title()}',
            fontsize=24, fontweight='bold', pad=20
        )

        # Axis labels and ticks
        ax.set_xlabel('Longitude', fontsize=24)
        ax.set_ylabel('Latitude', fontsize=24)
        ax.tick_params(axis='both', labelsize=22)

        # No grid (clean background)
        ax.grid(False)

        # Set global extent
        ax.set_xlim(-180, 180)
        ax.set_ylim(-60, 75)

        # Add border
        for spine in ax.spines.values():
            spine.set_edgecolor('gray')
            spine.set_linewidth(0.8)

        # White background as requested
        ax.set_facecolor("white")

        # Add pie chart showing risk distribution
        self._add_risk_pie_chart(ax, risk_gdf, risk_colors)

        # ----------------------- Save Figure -------------------------------------
        # Set exact figure size and margins - NO bbox_inches to ensure consistent dimensions
        fig.set_size_inches(20, 12)
        fig.subplots_adjust(left=0.07, right=0.95, top=0.95, bottom=0.07)
        plt.savefig(output_path, dpi=300, facecolor='white', bbox_inches='tight', pad_inches=0.08)
        plt.close()

        print(f"    [OK] Saved: {output_path.name}")

    def _plot_risk_map_adm2_background(self, scenario, risk_gdf, force_regenerate, agg_method="mean", min_stations=1):
        """
        Internal method to create an ADM2 choropleth map of aggregated station flood risk.
        """
        output_path = self.results_path / f"risk_map_ADM2_{scenario}.png"
        if output_path.exists() and not force_regenerate:
            print(f"  [INFO] ADM2 map already exists: {output_path.name}")
            return

        print(f"  Generating ADM2 risk map: {scenario}")

        # Load ADM2 polygons (cache in-memory on first use)
        if not hasattr(self, "_adm2_gdf_cache"):
            self._adm2_gdf_cache = None

        if self._adm2_gdf_cache is None:
            adm2_path = self.base_path / "data" / "collected" / "geoBoundaries" / "geoBoundariesCGAZ_ADM2" / "geoBoundariesCGAZ_ADM2.shp"
            if not adm2_path.exists():
                print(f"    [ERROR] ADM2 shapefile not found: {adm2_path}")
                print(f"    [HINT] Expected boundary file: {self.base_path / 'data' / 'collected' / 'geoBoundaries' / 'geoBoundariesCGAZ_ADM2' / 'geoBoundariesCGAZ_ADM2.shp'}")
                return
            try:
                self._adm2_gdf_cache = gpd.read_file(adm2_path)
                print(f"    [OK] Loaded ADM2 polygons: {len(self._adm2_gdf_cache):,}")
            except Exception as e:
                print(f"    [ERROR] Failed to read ADM2 shapefile: {e}")
                return

        adm2 = self._adm2_gdf_cache.copy()

        # Pick a stable ID column for grouping/merging
        if "shapeID" in adm2.columns:
            adm2_id_col = "shapeID"
        else:
            adm2_id_col = "__adm2_id__"
            adm2 = adm2.reset_index(drop=False).rename(columns={"index": adm2_id_col})

        # Prepare station points
        stations = risk_gdf[["flood_risk", "geometry"]].copy()
        stations = stations[stations["geometry"].notna()]

        # Ensure CRS alignment
        if stations.crs is None:
            stations = stations.set_crs("EPSG:4326")
        if adm2.crs is None:
            adm2 = adm2.set_crs("EPSG:4326")
        if stations.crs != adm2.crs:
            try:
                adm2 = adm2.to_crs(stations.crs)
            except Exception as e:
                print(f"    [ERROR] CRS reprojection failed: {e}")
                return

        # Spatial join stations -> ADM2
        try:
            joined = gpd.sjoin(
                stations,
                adm2[[adm2_id_col, "geometry"]],
                how="left",
                predicate="within",
            )
        except Exception as e:
            print(f"    [ERROR] Spatial join failed: {e}")
            print("    [HINT] If you see an error about spatial indexes, install 'rtree' or 'pygeos' in your env.")
            return

        # Aggregate risks per ADM2
        if agg_method == "mean":
            agg = joined.groupby(adm2_id_col)["flood_risk"].agg(["mean", "count"]).rename(columns={"mean": "adm2_risk", "count": "n_stations"})
        elif agg_method == "median":
            agg = joined.groupby(adm2_id_col)["flood_risk"].agg(["median", "count"]).rename(columns={"median": "adm2_risk", "count": "n_stations"})
        elif agg_method == "max":
            agg = joined.groupby(adm2_id_col)["flood_risk"].agg(["max", "count"]).rename(columns={"max": "adm2_risk", "count": "n_stations"})
        elif agg_method == "sum":
            agg = joined.groupby(adm2_id_col)["flood_risk"].agg(["sum", "count"]).rename(columns={"sum": "adm2_risk", "count": "n_stations"})
        elif agg_method == "p95":
            agg = joined.groupby(adm2_id_col)["flood_risk"].apply(lambda s: float(np.nanpercentile(s.values, 95))).to_frame("adm2_risk")
            agg["n_stations"] = joined.groupby(adm2_id_col)["flood_risk"].count().astype(int)
        else:
            print(f"    [WARNING] Unknown agg_method='{agg_method}', falling back to mean")
            agg = joined.groupby(adm2_id_col)["flood_risk"].agg(["mean", "count"]).rename(columns={"mean": "adm2_risk", "count": "n_stations"})

        # Apply minimum station threshold
        agg.loc[agg["n_stations"] < int(min_stations), "adm2_risk"] = np.nan

        adm2_plot = adm2.merge(agg.reset_index(), on=adm2_id_col, how="left")

        # Plot choropleth
        fig, ax = plt.subplots(1, 1, figsize=(20, 12))
        ax.set_facecolor('white')  # base map background

        adm2_plot.plot(
            ax=ax,
            column="adm2_risk",
            cmap="Spectral_r",
            vmin=0.0,
            vmax=1.0,
            linewidth=0.12,
            edgecolor="#f0f0f0",
            alpha=0.9,
            legend=True,
            missing_kwds={"color": "gainsboro", "label": "No stations"},
            legend_kwds={"shrink": 0.4, "pad": 0.02},
        )

        # Enlarge colorbar tick labels (GeoPandas creates a separate colorbar axis)
        try:
            cax = next((a for a in fig.axes if a is not ax), None)
            if cax is not None:
                cax.tick_params(labelsize=20)
                if cax.yaxis.label is not None:
                    cax.yaxis.label.set_size(22)
        except Exception:
            pass

        # Overlay ADM0 boundaries for global country divisions
        self._plot_adm0_boundaries(ax, target_crs=adm2_plot.crs)

        # Decorations (match ADMIN layout)
        ax.set_title(
            f'Global Metro Flood Risk Aggregated to ADM2 ({agg_method})\n{scenario.replace("_", " ").title()}',
            fontsize=24, fontweight='bold', pad=20
        )
        ax.set_xlabel('Longitude', fontsize=24)
        ax.set_ylabel('Latitude', fontsize=24)
        ax.tick_params(axis='both', labelsize=22)
        ax.grid(False)
        ax.set_xlim(-180, 180)
        ax.set_ylim(-60, 75)
        for spine in ax.spines.values():
            spine.set_edgecolor('gray')
            spine.set_linewidth(0.8)

        fig.set_size_inches(20, 12)
        fig.subplots_adjust(left=0.05, right=0.95, top=0.95, bottom=0.05)
        plt.savefig(output_path, dpi=300, facecolor='white')
        plt.close()

        print(f"    [OK] Saved: {output_path.name}")

    def _plot_risk_map_adm1_background(self, scenario, risk_gdf, force_regenerate, agg_method="mean", min_stations=1):
        """
        Internal method to create an ADM1 choropleth map of aggregated station flood risk.
        Styling matches the ADM2 choropleth maps (fixed 0-1 colorbar, Spectral_r).
        """
        output_path = self.results_path / f"risk_map_ADM1_{scenario}.png"
        if output_path.exists() and not force_regenerate:
            print(f"  [INFO] ADM1 map already exists: {output_path.name}")
            return

        print(f"  Generating ADM1 risk map: {scenario}")

        # Load ADM1 polygons (cache in-memory on first use)
        if not hasattr(self, "_adm1_gdf_cache"):
            self._adm1_gdf_cache = None

        if self._adm1_gdf_cache is None:
            adm1_path = self.base_path / "data" / "collected" / "geoBoundaries" / "geoBoundariesCGAZ_ADM1" / "geoBoundariesCGAZ_ADM1.shp"
            if not adm1_path.exists():
                print(f"    [ERROR] ADM1 shapefile not found: {adm1_path}")
                print(f"    [HINT] Expected boundary file: {self.base_path / 'data' / 'collected' / 'geoBoundaries' / 'geoBoundariesCGAZ_ADM1' / 'geoBoundariesCGAZ_ADM1.shp'}")
                return
            try:
                self._adm1_gdf_cache = gpd.read_file(adm1_path)
                print(f"    [OK] Loaded ADM1 polygons: {len(self._adm1_gdf_cache):,}")
            except Exception as e:
                print(f"    [ERROR] Failed to read ADM1 shapefile: {e}")
                return

        adm1 = self._adm1_gdf_cache.copy()

        # Pick a stable ID column for grouping/merging
        if "shapeID" in adm1.columns:
            adm1_id_col = "shapeID"
        else:
            adm1_id_col = "__adm1_id__"
            adm1 = adm1.reset_index(drop=False).rename(columns={"index": adm1_id_col})

        # Prepare station points
        stations = risk_gdf[["flood_risk", "geometry"]].copy()
        stations = stations[stations["geometry"].notna()]

        # Ensure CRS alignment
        if stations.crs is None:
            stations = stations.set_crs("EPSG:4326")
        if adm1.crs is None:
            adm1 = adm1.set_crs("EPSG:4326")
        if stations.crs != adm1.crs:
            try:
                adm1 = adm1.to_crs(stations.crs)
            except Exception as e:
                print(f"    [ERROR] CRS reprojection failed: {e}")
                return

        # Spatial join stations -> ADM1
        try:
            joined = gpd.sjoin(
                stations,
                adm1[[adm1_id_col, "geometry"]],
                how="left",
                predicate="within",
            )
        except Exception as e:
            print(f"    [ERROR] Spatial join failed: {e}")
            print("    [HINT] If you see an error about spatial indexes, install 'rtree' or 'pygeos' in your env.")
            return

        # Aggregate risks per ADM1
        if agg_method == "mean":
            agg = joined.groupby(adm1_id_col)["flood_risk"].agg(["mean", "count"]).rename(columns={"mean": "adm1_risk", "count": "n_stations"})
        elif agg_method == "median":
            agg = joined.groupby(adm1_id_col)["flood_risk"].agg(["median", "count"]).rename(columns={"median": "adm1_risk", "count": "n_stations"})
        elif agg_method == "max":
            agg = joined.groupby(adm1_id_col)["flood_risk"].agg(["max", "count"]).rename(columns={"max": "adm1_risk", "count": "n_stations"})
        elif agg_method == "sum":
            agg = joined.groupby(adm1_id_col)["flood_risk"].agg(["sum", "count"]).rename(columns={"sum": "adm1_risk", "count": "n_stations"})
        elif agg_method == "p95":
            agg = joined.groupby(adm1_id_col)["flood_risk"].apply(lambda s: float(np.nanpercentile(s.values, 95))).to_frame("adm1_risk")
            agg["n_stations"] = joined.groupby(adm1_id_col)["flood_risk"].count().astype(int)
        else:
            print(f"    [WARNING] Unknown agg_method='{agg_method}', falling back to mean")
            agg = joined.groupby(adm1_id_col)["flood_risk"].agg(["mean", "count"]).rename(columns={"mean": "adm1_risk", "count": "n_stations"})

        # Apply minimum station threshold
        agg.loc[agg["n_stations"] < int(min_stations), "adm1_risk"] = np.nan

        adm1_plot = adm1.merge(agg.reset_index(), on=adm1_id_col, how="left")

        # Plot choropleth
        fig, ax = plt.subplots(1, 1, figsize=(20, 12))
        ax.set_facecolor('white')  # base map background

        adm1_plot.plot(
            ax=ax,
            column="adm1_risk",
            cmap="Spectral_r",
            vmin=0.0,
            vmax=1.0,
            linewidth=0.2,
            edgecolor="#e6e6e6",
            alpha=0.95,
            legend=True,
            missing_kwds={"color": "gainsboro", "label": "No stations"},
            legend_kwds={"shrink": 0.4, "pad": 0.02},
        )

        # Enlarge colorbar tick labels (GeoPandas creates a separate colorbar axis)
        try:
            cax = next((a for a in fig.axes if a is not ax), None)
            if cax is not None:
                cax.tick_params(labelsize=20)
                if cax.yaxis.label is not None:
                    cax.yaxis.label.set_size(22)
        except Exception:
            pass

        # Overlay ADM0 boundaries for global country divisions
        self._plot_adm0_boundaries(ax, target_crs=adm1_plot.crs)

        # Decorations (match ADMIN/ADM2 layout)
        ax.set_title(
            f'Global Metro Flood Risk Aggregated to ADM1 ({agg_method})\n{scenario.replace("_", " ").title()}',
            fontsize=24, fontweight='bold', pad=20
        )
        ax.set_xlabel('Longitude', fontsize=24)
        ax.set_ylabel('Latitude', fontsize=24)
        ax.tick_params(axis='both', labelsize=22)
        ax.grid(False)
        ax.set_xlim(-180, 180)
        ax.set_ylim(-60, 75)
        for spine in ax.spines.values():
            spine.set_edgecolor('gray')
            spine.set_linewidth(0.8)

        fig.set_size_inches(20, 12)
        fig.subplots_adjust(left=0.05, right=0.95, top=0.95, bottom=0.05)
        plt.savefig(output_path, dpi=300, facecolor='white')
        plt.close()

        print(f"    [OK] Saved: {output_path.name}")

    def _plot_adm0_boundaries(self, ax, target_crs=None):
        """
        Draw ADM0 country boundaries (no fill) for consistent world divisions.
        """
        try:
            admin0_path = self.base_path / "data" / "collected" / "geoBoundaries" / "geoBoundariesCGAZ_ADM0" / "geoBoundariesCGAZ_ADM0.shp"
            if not admin0_path.exists():
                return
            world0 = gpd.read_file(admin0_path)
            if world0.crs is None:
                world0 = world0.set_crs("EPSG:4326")
            if target_crs is not None and world0.crs != target_crs:
                world0 = world0.to_crs(target_crs)
            world0.boundary.plot(ax=ax, linewidth=0.35, edgecolor="gray", alpha=0.7, zorder=2)
        except Exception as e:
            print(f"    [WARNING] Could not overlay ADM0 boundaries: {e}")

    def _plot_risk_stations(self, ax, risk_gdf, risk_colors):
        """
        Plot station points colored by risk category.

        Plots in order VL->L->M->H->VH so high-risk stations appear on top.
        """
        # Category-specific marker sizes to improve visual balance:
        # - enlarge L
        # - reduce H and VH
        marker_size_by_category = {
            "VL": 6.0,
            "L": 6.0,
            "M": 1,
            "H": 1.0,
            "VH": 1,
        }
        for risk_category in RISK_CATEGORY_ORDER:
            subset = risk_gdf[risk_gdf['risk_category'] == risk_category]
            if not subset.empty:
                subset.plot(
                    ax=ax,
                    color=risk_colors[risk_category],
                    markersize=marker_size_by_category.get(risk_category, 3.0),
                    alpha=0.8,
                    edgecolors='white',
                    linewidth=0.1,
                    zorder=10  # Ensure points appear above background
                )

    def _add_risk_pie_chart(self, ax, risk_gdf, risk_colors):
        """
        Add an inset pie chart showing risk category distribution.

        Args:
            ax: Matplotlib axis to add pie chart to
            risk_gdf: GeoDataFrame with risk results
            risk_colors: Dictionary of risk colors
        """
        # Prepare data for pie chart
        pie_data, pie_colors_list, pie_labels = [], [], []
        total_stations = len(risk_gdf)

        for risk_category in RISK_CATEGORY_ORDER:
            subset = risk_gdf[risk_gdf['risk_category'] == risk_category]
            if not subset.empty:
                count = len(subset)
                percentage = (count / total_stations) * 100

                pie_data.append(percentage)
                pie_colors_list.append(risk_colors[risk_category])
                pie_labels.append(f'{risk_category}\n{percentage:.1f}%')

        # Only create pie chart if there's data to show
        if not pie_data:
            return

        # Create inset axes for pie chart (bottom-left corner)
        from mpl_toolkits.axes_grid1.inset_locator import inset_axes
        pie_ax = inset_axes(
            ax,
            width="30%",
            height="30%",
            loc='lower left',
            bbox_to_anchor=(0.02, 0.02, 1, 1),
            bbox_transform=ax.transAxes
        )

        # Create pie chart
        wedges, texts, autotexts = pie_ax.pie(
            pie_data,
            labels=pie_labels,
            colors=pie_colors_list,
            startangle=90,
            counterclock=False,
            wedgeprops=dict(width=0.8),  # Create donut chart
            autopct='',
            labeldistance=1.5,
            textprops=dict(fontsize=16, ha='center')
        )

        # Add title to pie chart
        pie_ax.set_title('Risk Distribution', fontsize=18, fontweight='bold', y=1.16, pad=16)

        # Add white background to labels for readability
        for txt in texts:
            txt.set_bbox(dict(
                boxstyle='round,pad=0.1',
                facecolor='white',
                alpha=0.9,
                edgecolor='none'
            ))

    # ================== SECTION 6: OUTPUT/EXPORT METHODS =========================

    def save_detailed_results(self):

        print("\n" + "="*80)
        print("STEP 7: Saving Detailed Results")
        print("="*80)

        for scenario, risk_gdf in self.risk_results.items():
            print(f"\nSaving: {scenario}")

            # Save as shapefile (with geometry)
            shp_path = self.results_path / self._risk_shp_name(scenario)
            try:
                risk_gdf.to_file(shp_path)
                print(f"  [OK] Shapefile: {shp_path.name}")
            except PermissionError as exc:
                print(f"  [WARNING] Could not overwrite shapefile {shp_path.name}: {exc}")

            # Save as CSV (without geometry, for easier analysis in Excel/R/Python)
            csv_data = risk_gdf.drop('geometry', axis=1) if 'geometry' in risk_gdf.columns else risk_gdf
            csv_path = self.results_path / self._risk_csv_name(scenario)
            try:
                csv_data.to_csv(csv_path, index=False)
                print(f"  [OK] CSV: {csv_path.name}")
            except PermissionError as exc:
                print(f"  [WARNING] Could not overwrite CSV {csv_path.name}: {exc}")

        print(f"\nAll detailed results saved to: {self.results_path}")


# ============================= MAIN EXECUTION =================================
def main():
    """
    Main execution function - orchestrates the entire workflow.

    Workflow:
        1. Load hazard data from FH_calculation.py
        2. Load population vulnerability data from SSP database
        3. Calculate ratio-based vulnerability indices
        4. Calculate flood risk by combining hazard and vulnerability
        5. Generate summary statistics
        6. Create risk maps
        7. Save detailed results

    To modify parameters:
        - Change SSP_SCENARIO to use different population projections (SSP1-SSP5)
        - Change TARGET_YEAR to analyze different time periods (2020-2100)
    """
    # Print header
    print("\n" + "="*80)
    print("GLOBAL METRO FLOOD RISK ASSESSMENT")
    print("Ratio-Based Vulnerability Approach")
    print("="*80)
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # ========================= CONFIGURATION =================================
    SSP_SCENARIO = 'SSP2'  # Population scenario (SSP1/SSP2/SSP3/SSP4/SSP5)
    TARGET_YEAR = 2050     # Target year for vulnerability (2020/2030/2050/2100)
    FAST_PLOT_FROM_CACHE = True   # False for full pipeline rerun after station-data updates
    FAST_PLOT_MODE = "STATION"    # "STATION" for point maps; "ADM1"/"ADM2" for aggregation maps
    ADMIN_LEVEL = "ADM1"          # Used only when FAST_PLOT_MODE is "ADM1" or "ADM2"
    ADMIN_AGG_METHOD = "mean"     # "mean" | "median" | "p95" | "max" | "sum"
    ADMIN_MIN_STATIONS = 1        # Polygons with fewer stations will be treated as NaN (no color)
    # =========================================================================

    # Initialize the risk assessment system
    print(f"\nConfiguration:")
    print(f"  SSP Scenario: {SSP_SCENARIO}")
    print(f"  Target Year: {TARGET_YEAR}")

    risk_calculator = GlobalFloodRiskRatioBased(
        ssp_scenario=SSP_SCENARIO,
        target_year=TARGET_YEAR
    )

    # ---------------------- FAST MODE: Plot from cached risk_*.pkl ------------
    if FAST_PLOT_FROM_CACHE:
        if not risk_calculator.load_cached_risk_results():
            print("\n ERROR: Failed to load cached risk results. Exiting.")
            return

        key_scenarios = [
            scenario for scenario in risk_calculator.risk_results.keys()
            if not scenario.startswith('admin_') and 'depth100yr' in scenario
        ]

        print(f"\nSelected {len(key_scenarios)} scenarios for {FAST_PLOT_MODE} mapping:")
        for scenario in key_scenarios:
            print(f"  - {scenario}")

        plot_mode = str(FAST_PLOT_MODE).upper()
        if plot_mode == "STATION":
            # Station-level maps: no ADM1/ADM2 aggregation, points are plotted directly.
            risk_calculator.plot_risk_maps(
                scenarios_to_plot=key_scenarios,
                force_regenerate=False,
            )
        elif plot_mode == "ADM1":
            risk_calculator.plot_risk_maps_adm1(
                scenarios_to_plot=key_scenarios,
                force_regenerate=False,
                agg_method=ADMIN_AGG_METHOD,
                min_stations=ADMIN_MIN_STATIONS,
            )
        elif plot_mode == "ADM2":
            risk_calculator.plot_risk_maps_adm2(
                scenarios_to_plot=key_scenarios,
                force_regenerate=False,
                agg_method=ADMIN_AGG_METHOD,
                min_stations=ADMIN_MIN_STATIONS,
            )
        else:
            print(f"\n ERROR: Unknown FAST_PLOT_MODE='{FAST_PLOT_MODE}'. Use 'STATION', 'ADM1' or 'ADM2'.")
        return

    # ------------------------- STEP 1: Load Hazard Data ----------------------
    if not risk_calculator.load_hazard_data():
        print("\n ERROR: Failed to load hazard data. Exiting.")
        return

    # ---------------------- STEP 2A: Load GDP Vulnerability (V3) -------------
    # Note: This is optional - if GDP data is not available, V1 will be used alone
    risk_calculator.load_gdp_vulnerability()

    # ---------------------- STEP 2B: Load Population Vulnerability (V1) ------
    if not risk_calculator.load_vulnerability_data():
        print("\n ERROR: Failed to load vulnerability data. Exiting.")
        return

    # -------------------- STEP 3: Calculate Vulnerability --------------------
    if not risk_calculator.calculate_normalized_vulnerability():
        print("\n ERROR: Failed to calculate vulnerability. Exiting.")
        return

    # ------------------------- STEP 4: Calculate Risk ------------------------
    # Force recalculation to ensure we're using the latest formula
    if not risk_calculator.calculate_flood_risk(force_recalculate=True):
        print("\n ERROR: Failed to calculate flood risk. Exiting.")
        return

    # ---------------------- STEP 5: Generate Statistics ----------------------
    summary_stats = risk_calculator.generate_risk_summary()

    # ------------------------- STEP 6: Create Maps ---------------------------
    # Select only 100-year return period scenarios for mapping
    # (Exclude admin scenarios and other return periods to reduce output)
    key_scenarios = [
        scenario for scenario in risk_calculator.risk_results.keys()
        if not scenario.startswith('admin_') and 'depth100yr' in scenario
    ]

    print(f"\nSelected {len(key_scenarios)} scenarios for mapping:")
    for scenario in key_scenarios:
        print(f"  - {scenario}")

    risk_calculator.plot_risk_maps(
        scenarios_to_plot=key_scenarios,
        force_regenerate=False  # Set to True to regenerate all maps
    )

    # ---------------------- STEP 7: Save Detailed Results --------------------
    risk_calculator.save_detailed_results()

    # ========================== COMPLETION SUMMARY ===========================
    print("\n" + "="*80)
    print("FLOOD RISK ASSESSMENT COMPLETE")
    print("="*80)
    print(f"End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"\nConfiguration:")
    print(f"  SSP Scenario: {SSP_SCENARIO}")
    print(f"  Target Year: {TARGET_YEAR}")
    print(f"\nResults:")
    print(f"  Scenarios processed: {len(risk_calculator.risk_results)}")
    print(f"  Results saved to: {risk_calculator.results_path}")

    # Print brief summary for each scenario
    print(f"\n" + "-"*80)
    print("RISK SUMMARY BY SCENARIO")
    print("-"*80)
    for scenario, stats in summary_stats.items():
        print(f"\n{scenario}:")
        print(f"  Total stations: {stats['total_stations']:,}")
        print(f"  High risk (>0.6): {stats['stations_at_high_risk']:,}")
        print(f"  Mean risk: {stats['mean_risk']:.3f}")
        print(f"  Distribution: " +
              f"VL={stats['VL_pct']}%, L={stats['L_pct']}%, " +
              f"M={stats['M_pct']}%, H={stats['H_pct']}%, VH={stats['VH_pct']}%")

    print("\n" + "="*80)


# ============================= SCRIPT ENTRY POINT =============================
if __name__ == "__main__":
    main()
