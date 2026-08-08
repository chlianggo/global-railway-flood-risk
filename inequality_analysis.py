#!/usr/bin/env python3
"""
Global Metro Flood Risk Inequality Analysis
Calculates Gini coefficient to measure inequality in flood risk distribution
across metro stations globally, by continent, and by station type.
"""

import pandas as pd
import numpy as np
import pickle
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from datetime import datetime
import os
import warnings

SEABORN_AVAILABLE = False
try:
    import seaborn as sns  # type: ignore
    SEABORN_AVAILABLE = True
except Exception as _e:
    print(f"[INFO] seaborn import failed inside Inequality_calculation.py: {_e}")

warnings.filterwarnings('ignore')

RESULT_PREFIX = os.environ.get("GLOBAL_METRO_RESULT_PREFIX", "")


def _prefixed(filename: str) -> str:
    return f"{RESULT_PREFIX}{filename}"


def _scenario_from_checkpoint(path: Path) -> str:
    expected_prefix = f"{RESULT_PREFIX}risk_"
    if path.stem.startswith(expected_prefix):
        return path.stem[len(expected_prefix):]
    return path.stem.replace("risk_", "", 1)

# ========================= CONTINENT MAPPING =================================
# Map countries to continents for regional analysis
CONTINENT_MAPPING = {
    # Africa
    'Algeria': 'Africa', 'Angola': 'Africa', 'Benin': 'Africa', 'Botswana': 'Africa',
    'Burkina Faso': 'Africa', 'Burundi': 'Africa', 'Cameroon': 'Africa', 'Cape Verde': 'Africa',
    'Central African Republic': 'Africa', 'Chad': 'Africa', 'Comoros': 'Africa', 'Congo': 'Africa',
    'Democratic Republic of the Congo': 'Africa', 'Djibouti': 'Africa', 'Egypt': 'Africa',
    'Equatorial Guinea': 'Africa', 'Eritrea': 'Africa', 'Ethiopia': 'Africa', 'Gabon': 'Africa',
    'Gambia': 'Africa', 'Ghana': 'Africa', 'Guinea': 'Africa', 'Guinea-Bissau': 'Africa',
    'Ivory Coast': 'Africa', 'Kenya': 'Africa', 'Lesotho': 'Africa', 'Liberia': 'Africa',
    'Libya': 'Africa', 'Madagascar': 'Africa', 'Malawi': 'Africa', 'Mali': 'Africa',
    'Mauritania': 'Africa', 'Mauritius': 'Africa', 'Morocco': 'Africa', 'Mozambique': 'Africa',
    'Namibia': 'Africa', 'Niger': 'Africa', 'Nigeria': 'Africa', 'Rwanda': 'Africa',
    'Senegal': 'Africa', 'Seychelles': 'Africa', 'Sierra Leone': 'Africa', 'Somalia': 'Africa',
    'South Africa': 'Africa', 'South_Africa': 'Africa',  # Underscore variant
    'South Sudan': 'Africa', 'South_Sudan': 'Africa',  # Underscore variant
    'Sudan': 'Africa', 'Tanzania': 'Africa',
    'Togo': 'Africa', 'Tunisia': 'Africa', 'Uganda': 'Africa', 'Zambia': 'Africa', 'Zimbabwe': 'Africa',

    # Asia
    'Afghanistan': 'Asia', 'Armenia': 'Asia', 'Azerbaijan': 'Asia', 'Bahrain': 'Asia',
    'Bangladesh': 'Asia', 'Bhutan': 'Asia', 'Brunei': 'Asia', 'Cambodia': 'Asia',
    'China': 'Asia', 'Cyprus': 'Asia', 'Georgia': 'Asia', 'India': 'Asia',
    'Indonesia': 'Asia', 'Iran': 'Asia', 'Iraq': 'Asia', 'Israel': 'Asia',
    'Japan': 'Asia', 'Jordan': 'Asia', 'Kazakhstan': 'Asia', 'Kuwait': 'Asia',
    'Kyrgyzstan': 'Asia', 'Laos': 'Asia', 'Lebanon': 'Asia', 'Malaysia': 'Asia',
    'Maldives': 'Asia', 'Mongolia': 'Asia', 'Myanmar': 'Asia', 'Nepal': 'Asia',
    'North Korea': 'Asia', 'North_Korea': 'Asia',  # Underscore variant
    'Oman': 'Asia', 'Pakistan': 'Asia', 'Palestine': 'Asia',
    'Philippines': 'Asia', 'Qatar': 'Asia', 'Russia': 'Asia',
    'Saudi Arabia': 'Asia', 'Saudi_Arabia': 'Asia',  # Underscore variant
    'Singapore': 'Asia', 'South Korea': 'Asia', 'South_Korea': 'Asia',  # Underscore variant
    'Sri Lanka': 'Asia', 'Sri_Lanka': 'Asia',  # Underscore variant
    'Syria': 'Asia',
    'Taiwan': 'Asia', 'Tajikistan': 'Asia', 'Thailand': 'Asia', 'Timor-Leste': 'Asia',
    'Turkey': 'Asia', 'Turkmenistan': 'Asia',
    'United Arab Emirates': 'Asia', 'United_Arab_Emirates': 'Asia',  # Underscore variant
    'Uzbekistan': 'Asia', 'Vietnam': 'Asia', 'Yemen': 'Asia',

    # Europe
    'Albania': 'Europe', 'Andorra': 'Europe', 'Austria': 'Europe', 'Belarus': 'Europe',
    'Belgium': 'Europe', 'Bosnia and Herzegovina': 'Europe', 'Bosnia_and_Herzegovina': 'Europe',  # Underscore variant
    'Bulgaria': 'Europe',
    'Croatia': 'Europe', 'Czech Republic': 'Europe', 'Czech_Republic': 'Europe',  # Underscore variant
    'Denmark': 'Europe', 'Estonia': 'Europe',
    'Finland': 'Europe', 'France': 'Europe', 'Germany': 'Europe', 'Greece': 'Europe',
    'Hungary': 'Europe', 'Iceland': 'Europe', 'Ireland': 'Europe', 'Italy': 'Europe',
    'Kosovo': 'Europe', 'Latvia': 'Europe', 'Liechtenstein': 'Europe', 'Lithuania': 'Europe',
    'Luxembourg': 'Europe', 'Malta': 'Europe', 'Moldova': 'Europe', 'Monaco': 'Europe',
    'Montenegro': 'Europe', 'Netherlands': 'Europe',
    'North Macedonia': 'Europe', 'North_Macedonia': 'Europe',  # Underscore variant
    'Norway': 'Europe', 'Poland': 'Europe', 'Portugal': 'Europe', 'Romania': 'Europe',
    'San Marino': 'Europe', 'San_Marino': 'Europe',  # Underscore variant
    'Serbia': 'Europe', 'Slovakia': 'Europe', 'Slovenia': 'Europe',
    'Spain': 'Europe', 'Sweden': 'Europe', 'Switzerland': 'Europe', 'Ukraine': 'Europe',
    'United Kingdom': 'Europe', 'United_Kingdom': 'Europe',  # Underscore variant
    'Vatican City': 'Europe',

    # North America
    'Canada': 'North America', 'Mexico': 'North America', 'United States': 'North America',
    'United_States': 'North America',  # Underscore variant
    'Antigua and Barbuda': 'North America', 'Bahamas': 'North America', 'Barbados': 'North America',
    'Belize': 'North America', 'Costa Rica': 'North America', 'Cuba': 'North America',
    'Dominica': 'North America', 'Dominican Republic': 'North America', 'El Salvador': 'North America',
    'Grenada': 'North America', 'Guatemala': 'North America', 'Haiti': 'North America',
    'Honduras': 'North America', 'Jamaica': 'North America', 'Nicaragua': 'North America',
    'Panama': 'North America', 'Saint Kitts and Nevis': 'North America', 'Saint Lucia': 'North America',
    'Saint Vincent and the Grenadines': 'North America', 'Trinidad and Tobago': 'North America',

    # South America
    'Argentina': 'South America', 'Bolivia': 'South America', 'Brazil': 'South America',
    'Chile': 'South America', 'Colombia': 'South America', 'Ecuador': 'South America',
    'Guyana': 'South America', 'Paraguay': 'South America', 'Peru': 'South America',
    'Suriname': 'South America', 'Uruguay': 'South America', 'Venezuela': 'South America',

    # Oceania
    'Australia': 'Oceania', 'Fiji': 'Oceania', 'Kiribati': 'Oceania', 'Marshall Islands': 'Oceania',
    'Micronesia': 'Oceania', 'Nauru': 'Oceania',
    'New Zealand': 'Oceania', 'New_Zealand': 'Oceania',  # Underscore variant
    'Palau': 'Oceania',
    'Papua New Guinea': 'Oceania', 'Papua_New_Guinea': 'Oceania',  # Underscore variant
    'Samoa': 'Oceania',
    'Solomon Islands': 'Oceania', 'Solomon_Islands': 'Oceania',  # Underscore variant
    'Tonga': 'Oceania', 'Tuvalu': 'Oceania', 'Vanuatu': 'Oceania'
}

# Additional aliases observed in integrated datasets.
COUNTRY_ALIASES = {
    "Czechia": "Czech Republic",
    "Burma": "Myanmar",
    "Korea_North": "North Korea",
    "Korea_South": "South Korea",
    "new-zealand": "New Zealand",
    "Vatican_City": "Vatican City",
    "Swaziland": "South Africa",  # pragmatic fallback in continent-only use
    "Costa_Rica": "Costa Rica",
    "costa-rica": "Costa Rica",
    "Burkina_Faso": "Burkina Faso",
    "Cote_dIvoire": "Ivory Coast",
    "Congo_Dem_Rep_of_the": "Democratic Republic of the Congo",
    "Congo_Rep_of_the": "Congo",
    "Korea, North": "North Korea",
    "Korea, South": "South Korea",
    "Congo, Dem Rep of the": "Democratic Republic of the Congo",
    "Congo, Rep of the": "Congo",
    "Bosnia & Herzegovina": "Bosnia and Herzegovina",
    "Cote d'Ivoire": "Ivory Coast",
    "Macedonia": "North Macedonia",
    # '&' / 'St.' spelling variants occasionally produced by OSM/ADM0 joins.
    "St Kitts & Nevis": "Saint Kitts and Nevis",
    "St. Kitts and Nevis": "Saint Kitts and Nevis",
    "St. Kitts & Nevis": "Saint Kitts and Nevis",
    "St Lucia": "Saint Lucia",
    "St. Lucia": "Saint Lucia",
    "St Vincent & the Grenadines": "Saint Vincent and the Grenadines",
    "St. Vincent and the Grenadines": "Saint Vincent and the Grenadines",
    "St. Vincent & the Grenadines": "Saint Vincent and the Grenadines",
    "Antigua & Barbuda": "Antigua and Barbuda",
    "Trinidad & Tobago": "Trinidad and Tobago",
    "Sao Tome & Principe": "Sao Tome and Principe",
}
# Patch continents for country spellings not already in CONTINENT_MAPPING.
CONTINENT_MAPPING.setdefault("Sao Tome and Principe", "Africa")


def _normalize_country_key(val) -> str:
    s = str(val).strip().lower()
    s = s.replace("_", " ").replace("-", " ")
    s = "".join(ch for ch in s if ch.isalnum() or ch == " ")
    s = " ".join(s.split())
    return s


_NORM_CONTINENT_MAPPING = {_normalize_country_key(k): v for k, v in CONTINENT_MAPPING.items()}
_NORM_ALIAS_TO_CANON = {_normalize_country_key(k): v for k, v in COUNTRY_ALIASES.items()}


def map_countries_to_continent(country_series: pd.Series) -> pd.Series:
    """
    Map country names to continent with robust fallback:
    1) exact CONTINENT_MAPPING
    2) explicit alias mapping
    3) normalized-key mapping (handles case/_/- variants)
    """
    raw = country_series.astype(str)
    out = raw.map(CONTINENT_MAPPING)

    # Alias fallback
    missing = out.isna()
    if missing.any():
        aliased = raw[missing].map(COUNTRY_ALIASES)
        out.loc[missing] = aliased.map(CONTINENT_MAPPING)

    # Normalized fallback
    missing = out.isna()
    if missing.any():
        norm = raw[missing].map(_normalize_country_key)
        canon = norm.map(_NORM_ALIAS_TO_CANON).fillna(norm)
        out.loc[missing] = canon.map(_NORM_CONTINENT_MAPPING)

    return out


# ====================== MAIN CLASS: InequalityAnalysis =======================
class FloodRiskInequalityAnalysis:
    """
    Analyzes flood risk inequality using Gini coefficient.

    The Gini coefficient measures inequality in risk distribution:
    - 0 = Perfect equality (all stations have same risk)
    - 1 = Perfect inequality (one station has all the risk)
    """

    def __init__(self):
        """Initialize inequality analysis"""
        workflow_dir = Path(__file__).resolve().parent
        self.base_path = Path(os.environ.get('GLOBAL_RAIL_DATA_DIR', workflow_dir / 'data'))
        self.risk_results_path = self.base_path / "results" / "flood_risk"
        self.output_path = self.base_path / "results" / "inequality"

        # Create output directory
        self.output_path.mkdir(parents=True, exist_ok=True)

        # Data containers
        self.risk_data = {}
        self.gini_results = {}

        print("="*80)

    @staticmethod
    def _extract_year_from_name(name: str):
        """Utility to extract 4-digit year from scenario filename."""
        import re
        match = re.search(r'_(\d{4})(?:_|$)', name)
        return int(match.group(1)) if match else None
        print("GLOBAL FLOOD RISK INEQUALITY ANALYSIS")
        print("Using Gini Coefficient")
        print("="*80)

    def load_risk_checkpoints(self):
        """Load risk data from checkpoint files"""
        print("\nLoading risk data from checkpoints...")

        checkpoint_dir = self.risk_results_path / "checkpoints"
        if not checkpoint_dir.exists():
            print(f"ERROR: Checkpoint directory not found: {checkpoint_dir}")
            return False

        checkpoint_files = list(checkpoint_dir.glob(f"{RESULT_PREFIX}risk_*.pkl"))
        if not checkpoint_files:
            print(f"ERROR: No risk checkpoint files found for prefix '{RESULT_PREFIX}'")
            return False

        print(f"Found {len(checkpoint_files)} risk scenarios")

        for checkpoint_file in checkpoint_files:
            scenario_name = _scenario_from_checkpoint(checkpoint_file)
            try:
                with open(checkpoint_file, 'rb') as f:
                    risk_gdf = pickle.load(f)

                    # Add continent information (robust mapping with alias/normalization fallback)
                    risk_gdf['continent'] = map_countries_to_continent(risk_gdf['country'])

                    # Handle unmapped countries
                    unmapped = risk_gdf['continent'].isna().sum()
                    if unmapped > 0:
                        print(f"  [WARNING] {scenario_name}: {unmapped} stations with unmapped countries")
                        risk_gdf['continent'] = risk_gdf['continent'].fillna('Unknown')

                    self.risk_data[scenario_name] = risk_gdf
                    print(f"  [OK] {scenario_name}: {len(risk_gdf):,} stations")
            except Exception as e:
                print(f"  [ERROR] Failed to load {scenario_name}: {e}")

        print(f"\nSuccessfully loaded {len(self.risk_data)} scenarios")
        return True

    def calculate_gini_coefficient(self, risk_values):
        """
        Calculate Gini coefficient for a set of risk values.

        Formula: G = (2 * sum(i * x_i)) / (n * sum(x_i)) - (n + 1) / n

        Where:
        - x_i are risk values sorted in ascending order
        - i is the rank (1, 2, 3, ...)
        - n is the number of observations

        Args:
            risk_values: Array-like of risk values

        Returns:
            float: Gini coefficient (0-1)
        """
        # Remove NaN and negative values
        risk_values = np.array(risk_values)
        risk_values = risk_values[~np.isnan(risk_values)]
        risk_values = risk_values[risk_values >= 0]

        if len(risk_values) == 0:
            return np.nan

        # Sort values in ascending order
        sorted_values = np.sort(risk_values)
        n = len(sorted_values)

        # Calculate cumulative sum
        cumsum = np.cumsum(sorted_values)

        # Gini coefficient formula
        # G = (2 * sum(i * x_i)) / (n * sum(x_i)) - (n + 1) / n
        index = np.arange(1, n + 1)
        gini = (2 * np.sum(index * sorted_values)) / (n * cumsum[-1]) - (n + 1) / n

        return gini

    def calculate_inequality_metrics(self):
        """Calculate Gini coefficients for all scenarios and groupings"""
        print("\n" + "="*80)
        print("CALCULATING GINI COEFFICIENTS")
        print("="*80)

        results = []

        for scenario_name, risk_gdf in self.risk_data.items():
            print(f"\nProcessing: {scenario_name}")

            # Extract year and flood type from scenario name
            import re
            year_match = re.search(r'_(\d{4})_', scenario_name)
            year = int(year_match.group(1)) if year_match else None

            flood_type = 'unknown'
            if 'coastal' in scenario_name.lower():
                flood_type = 'coastal'
            elif 'pluvial' in scenario_name.lower():
                flood_type = 'pluvial'
            elif 'fluvial' in scenario_name.lower():
                flood_type = 'fluvial'
            elif 'combined' in scenario_name.lower():
                flood_type = 'combined'

            # 1. GLOBAL GINI
            global_gini = self.calculate_gini_coefficient(risk_gdf['flood_risk'])
            print(f"  Global Gini: {global_gini:.4f}")

            results.append({
                'scenario': scenario_name,
                'year': year,
                'flood_type': flood_type,
                'grouping': 'Global',
                'subgroup': 'All',
                'gini': global_gini,
                'n_stations': len(risk_gdf),
                'mean_risk': risk_gdf['flood_risk'].mean(),
                'std_risk': risk_gdf['flood_risk'].std()
            })

            # 2. GINI BY CONTINENT
            print(f"  By Continent:")
            for continent in ['Africa', 'Asia', 'Europe', 'North America', 'South America', 'Oceania']:
                subset = risk_gdf[risk_gdf['continent'] == continent]
                if len(subset) > 0:
                    continent_gini = self.calculate_gini_coefficient(subset['flood_risk'])
                    print(f"    {continent}: {continent_gini:.4f} (n={len(subset):,})")

                    results.append({
                        'scenario': scenario_name,
                        'year': year,
                        'flood_type': flood_type,
                        'grouping': 'Continent',
                        'subgroup': continent,
                        'gini': continent_gini,
                        'n_stations': len(subset),
                        'mean_risk': subset['flood_risk'].mean(),
                        'std_risk': subset['flood_risk'].std()
                    })

            # 3. GINI BY STATION TYPE
            print(f"  By Station Type:")
            for station_type in ['ug', 'ag', 'elv']:
                subset = risk_gdf[risk_gdf['station_type'] == station_type]
                if len(subset) > 0:
                    type_gini = self.calculate_gini_coefficient(subset['flood_risk'])
                    type_name = {'ug': 'Underground', 'ag': 'Aboveground', 'elv': 'Elevated'}[station_type]
                    print(f"    {type_name}: {type_gini:.4f} (n={len(subset):,})")

                    results.append({
                        'scenario': scenario_name,
                        'year': year,
                        'flood_type': flood_type,
                        'grouping': 'Station Type',
                        'subgroup': type_name,
                        'gini': type_gini,
                        'n_stations': len(subset),
                        'mean_risk': subset['flood_risk'].mean(),
                        'std_risk': subset['flood_risk'].std()
                    })

            # 4. GINI BY CONTINENT × STATION TYPE (for detailed analysis)
            for continent in ['Africa', 'Asia', 'Europe', 'North America', 'South America', 'Oceania']:
                for station_type in ['ug', 'ag', 'elv']:
                    subset = risk_gdf[
                        (risk_gdf['continent'] == continent) &
                        (risk_gdf['station_type'] == station_type)
                    ]
                    if len(subset) >= 10:  # Only calculate if sufficient sample size
                        cross_gini = self.calculate_gini_coefficient(subset['flood_risk'])
                        type_name = {'ug': 'Underground', 'ag': 'Aboveground', 'elv': 'Elevated'}[station_type]

                        results.append({
                            'scenario': scenario_name,
                            'year': year,
                            'flood_type': flood_type,
                            'grouping': 'Continent × Type',
                            'subgroup': f"{continent} - {type_name}",
                            'gini': cross_gini,
                            'n_stations': len(subset),
                            'mean_risk': subset['flood_risk'].mean(),
                            'std_risk': subset['flood_risk'].std()
                        })

        # Convert to DataFrame
        self.gini_results = pd.DataFrame(results)

        print("\n" + "="*80)
        print(f"Calculated Gini coefficients for {len(results)} groupings")
        print("="*80)

        return True

    def save_results(self):
        """Save Gini coefficient results to Excel"""
        print("\nSaving inequality analysis results...")

        output_file = self.output_path / _prefixed("flood_risk_inequality_gini.xlsx")

        with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
            # Sheet 1: All results
            self.gini_results.to_excel(writer, sheet_name='All_Results', index=False)

            # Sheet 2: Global summary
            global_summary = self.gini_results[self.gini_results['grouping'] == 'Global'].copy()
            global_summary = global_summary.sort_values(['flood_type', 'year'])
            global_summary.to_excel(writer, sheet_name='Global_Gini', index=False)

            # Sheet 3: Continental summary
            continent_summary = self.gini_results[self.gini_results['grouping'] == 'Continent'].copy()
            continent_summary = continent_summary.sort_values(['subgroup', 'flood_type', 'year'])
            continent_summary.to_excel(writer, sheet_name='Continental_Gini', index=False)

            # Sheet 4: Station type summary
            type_summary = self.gini_results[self.gini_results['grouping'] == 'Station Type'].copy()
            type_summary = type_summary.sort_values(['subgroup', 'flood_type', 'year'])
            type_summary.to_excel(writer, sheet_name='StationType_Gini', index=False)

        print(f"  [OK] Saved to: {output_file.name}")

    def plot_gini_trends(self):
        """
        Generate visualization of Gini coefficient temporal trends.
        Line plots with separate lines for each flood type to show temporal evolution.
        """
        print("\nGenerating Gini coefficient temporal trend visualizations...")

        # Filter for 100-year return period scenarios only
        plot_data = self.gini_results[
            self.gini_results['scenario'].str.contains('depth100yr')
        ].copy()

        # Get unique years and flood types
        years = sorted(plot_data['year'].dropna().unique())
        flood_types = ['coastal', 'pluvial', 'fluvial', 'combined']

        # Colors for flood types
        colors_flood = {
            'coastal': '#1f77b4',
            'pluvial': '#ff7f0e',
            'fluvial': '#2ca02c',
            'combined': '#d62728'
        }
        markers_flood = {
            'coastal': 'o',
            'pluvial': 's',
            'fluvial': '^',
            'combined': 'D'
        }

        # Create 2×2 figure
        fig, axes = plt.subplots(2, 2, figsize=(18, 14))
        fig.suptitle('Flood Risk Inequality (Gini Coefficient) Analysis\nTemporal trends by flood type across different spatial scales',
                     fontsize=16, fontweight='bold')

        # Plot 1: GLOBAL inequality (within entire global dataset)
        ax = axes[0, 0]
        global_data = plot_data[plot_data['grouping'] == 'Global']

        for flood_type in flood_types:
            gini_by_year = []
            for year in years:
                subset = global_data[
                    (global_data['year'] == year) &
                    (global_data['flood_type'] == flood_type)
                ]
                if len(subset) > 0:
                    gini_by_year.append(subset['gini'].values[0])
                else:
                    gini_by_year.append(np.nan)

            ax.plot(years, gini_by_year, marker=markers_flood[flood_type],
                   linewidth=2.5, markersize=8, label=flood_type.capitalize(),
                   color=colors_flood[flood_type])

        ax.set_xlabel('Year', fontsize=12, fontweight='bold')
        ax.set_ylabel('Gini Coefficient', fontsize=12, fontweight='bold')
        ax.set_title('(A) Global Inequality\n(Risk distribution across all stations)', fontsize=14, fontweight='bold', loc='left')
        ax.legend(loc='best', fontsize=11, framealpha=0.9, title='Flood Type')
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1)
        ax.set_xticks(years)

        # Plot 2: CONTINENTAL inequality (within each continent separately)
        # Show ONE line per continent (for combined flood only, to avoid clutter)
        ax = axes[0, 1]
        continent_data = plot_data[plot_data['grouping'] == 'Continent']
        continents = ['Africa', 'Asia', 'Europe', 'North America', 'South America', 'Oceania']

        # Use combined flood type only for clarity
        flood_type = 'combined'
        continent_colors = {
            'Africa': '#e41a1c',
            'Asia': '#377eb8',
            'Europe': '#4daf4a',
            'North America': '#984ea3',
            'South America': '#ff7f00',
            'Oceania': '#a65628'
        }

        for continent in continents:
            continent_gini_by_year = []
            for year in years:
                subset = continent_data[
                    (continent_data['subgroup'] == continent) &
                    (continent_data['year'] == year) &
                    (continent_data['flood_type'] == flood_type)
                ]
                if len(subset) > 0:
                    continent_gini_by_year.append(subset['gini'].values[0])
                else:
                    continent_gini_by_year.append(np.nan)

            ax.plot(years, continent_gini_by_year, marker='o',
                   linewidth=2.5, markersize=8, label=continent,
                   color=continent_colors[continent])

        ax.set_xlabel('Year', fontsize=12, fontweight='bold')
        ax.set_ylabel('Gini Coefficient', fontsize=12, fontweight='bold')
        ax.set_title('(B) Continental Inequality\n(Risk distribution within each continent, Combined Flood)', fontsize=14, fontweight='bold', loc='left')
        ax.legend(loc='best', fontsize=10, framealpha=0.9, ncol=2)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1)
        ax.set_xticks(years)

        # Plot 3: STATION TYPE inequality (within each station type separately)
        # Show ONE line per station type (for combined flood only)
        ax = axes[1, 0]
        type_data = plot_data[plot_data['grouping'] == 'Station Type']
        station_types = ['Underground', 'Aboveground', 'Elevated']

        # Use combined flood type only for clarity
        flood_type = 'combined'
        type_colors = {
            'Underground': '#d73027',
            'Aboveground': '#fee08b',
            'Elevated': '#2166ac'
        }
        type_markers = {
            'Underground': 'v',
            'Aboveground': 's',
            'Elevated': '^'
        }

        for st in station_types:
            st_gini_by_year = []
            for year in years:
                subset = type_data[
                    (type_data['subgroup'] == st) &
                    (type_data['year'] == year) &
                    (type_data['flood_type'] == flood_type)
                ]
                if len(subset) > 0:
                    st_gini_by_year.append(subset['gini'].values[0])
                else:
                    st_gini_by_year.append(np.nan)

            ax.plot(years, st_gini_by_year, marker=type_markers[st],
                   linewidth=2.5, markersize=8, label=st,
                   color=type_colors[st])

        ax.set_xlabel('Year', fontsize=12, fontweight='bold')
        ax.set_ylabel('Gini Coefficient', fontsize=12, fontweight='bold')
        ax.set_title('(C) Station Type Inequality\n(Risk distribution within each station type, Combined Flood)', fontsize=14, fontweight='bold', loc='left')
        ax.legend(loc='best', fontsize=11, framealpha=0.9)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1)
        ax.set_xticks(years)

        # Plot 4: CONTINENT × STATION TYPE inequality (within each continent-type combination)
        # Show selected continent-type combinations (too many to show all 18)
        # Focus on major continents × Underground stations for combined flood
        ax = axes[1, 1]
        cross_data = plot_data[plot_data['grouping'] == 'Continent × Type']

        # Use combined flood type only
        flood_type = 'combined'

        # Select representative combinations (major continents × Underground)
        selected_combinations = [
            'Asia - Underground',
            'Europe - Underground',
            'North America - Underground',
            'Asia - Aboveground',
            'Europe - Aboveground',
            'North America - Aboveground'
        ]

        combo_colors = {
            'Asia - Underground': '#377eb8',
            'Europe - Underground': '#4daf4a',
            'North America - Underground': '#984ea3',
            'Asia - Aboveground': '#a6cee3',
            'Europe - Aboveground': '#b2df8a',
            'North America - Aboveground': '#cab2d6'
        }

        combo_markers = {
            'Asia - Underground': 'o',
            'Europe - Underground': 's',
            'North America - Underground': '^',
            'Asia - Aboveground': 'o',
            'Europe - Aboveground': 's',
            'North America - Aboveground': '^'
        }

        for combo in selected_combinations:
            combo_gini_by_year = []
            for year in years:
                subset = cross_data[
                    (cross_data['subgroup'] == combo) &
                    (cross_data['year'] == year) &
                    (cross_data['flood_type'] == flood_type)
                ]
                if len(subset) > 0:
                    combo_gini_by_year.append(subset['gini'].values[0])
                else:
                    combo_gini_by_year.append(np.nan)

            # Only plot if we have data
            if not all(np.isnan(combo_gini_by_year)):
                ax.plot(years, combo_gini_by_year, marker=combo_markers[combo],
                       linewidth=2, markersize=7, label=combo,
                       color=combo_colors[combo])

        ax.set_xlabel('Year', fontsize=12, fontweight='bold')
        ax.set_ylabel('Gini Coefficient', fontsize=12, fontweight='bold')
        ax.set_title('(D) Continent × Station Type Inequality\n(Selected combinations, Combined Flood)', fontsize=14, fontweight='bold', loc='left')
        ax.legend(loc='best', fontsize=9, framealpha=0.9, ncol=2)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1)
        ax.set_xticks(years)

        plt.tight_layout()

        # Save figure
        output_file = self.output_path / _prefixed("gini_coefficient_analysis.png")
        plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()

        print(f"  [OK] Saved visualization: {output_file.name}")

    # ------------------------------------------------------------------
    # ACCESSIBILITY-INSPIRED VISUALISATIONS
    # ------------------------------------------------------------------
    def _load_combined_risk_geodata(self, year=2020, flood_keyword='combined'):
        """Load GeoDataFrame for combined flood scenario to reuse across spatial plots."""
        checkpoint_dir = self.risk_results_path / "checkpoints"
        # Allow flexible file naming: search all combined-depth100yr checkpoints and filter by year
        wildcard = f"{RESULT_PREFIX}risk_*{flood_keyword}*depth100yr*.pkl"
        candidates = list(checkpoint_dir.glob(wildcard))
        if not candidates:
            print(f"  [WARNING] No checkpoint found for pattern {wildcard}")
            return None

        import re
        selected = None
        for checkpoint_file in candidates:
            year_match = re.search(r'_(\d{4})_', checkpoint_file.stem)
            if year_match and int(year_match.group(1)) == year:
                selected = checkpoint_file
                break
        if selected is None:
            # Fallback to first candidate if exact year not found
            selected = candidates[0]

        try:
            with open(selected, 'rb') as f:
                risk_gdf = pickle.load(f)
                risk_gdf['continent'] = risk_gdf['country'].map(CONTINENT_MAPPING)
                risk_gdf = risk_gdf.dropna(subset=['continent'])
                print(f"  [OK] Loaded spatial data: {selected.name}")
                return risk_gdf
        except Exception as exc:
            print(f"  [WARNING] Failed to load {selected.name}: {exc}")
            return None

    def plot_spatial_accessibility_maps(self, year=2020):
        """
        Global hexbin map on world base map showing metro-station flood risk.
        Blue = safer (risk < 0.3), red = higher risk (>0.7).
        """
        print("\nGenerating spatial accessibility-style maps...")
        risk_gdf = self._load_combined_risk_geodata(year=year)
        if risk_gdf is None:
            print("  [WARNING] Spatial data unavailable; skipping maps.")
            return

        try:
            import geopandas as gpd  # type: ignore
        except ImportError:
            print("  [WARNING] geopandas not installed; cannot draw basemap.")
            return

        # Use the same administrative boundary shapefile as FR_calculation_glb.py
        admin_shp_path = self.base_path / "data" / "collected" / "geoBoundaries" / "geoBoundariesCGAZ_ADM0" / "geoBoundariesCGAZ_ADM0.shp"
        try:
            if admin_shp_path.exists():
                world = gpd.read_file(admin_shp_path)
            else:
                # Fallback: Natural Earth from online source (no deprecated local dataset)
                world = gpd.read_file("https://naciscdn.org/naturalearth/110m/cultural/ne_110m_admin_0_countries.zip")
        except Exception as e:
            print(f"  [WARNING] Could not load world boundaries: {e}")
            return
        fig, ax = plt.subplots(figsize=(18, 9))
        world.boundary.plot(ax=ax, linewidth=0.5, color='dimgray')
        world.plot(ax=ax, color='#1b1b1b', edgecolor='dimgray', linewidth=0.3, alpha=0.4)

        x = risk_gdf.geometry.x.values
        y = risk_gdf.geometry.y.values
        vals = risk_gdf['flood_risk'].values
        hb = ax.hexbin(x, y, C=vals, gridsize=180, cmap='RdBu_r',
                       vmin=0, vmax=1, reduce_C_function=np.mean, linewidths=0.0)
        ax.set_title(f'Combined Flood Risk Surfaces ({year})\nBlue = <0.3 risk, Red = >0.7 risk',
                     fontsize=16, fontweight='bold', loc='center')
        ax.set_xlabel('Longitude')
        ax.set_ylabel('Latitude')
        ax.set_xlim(-180, 180)
        ax.set_ylim(-60, 80)
        ax.set_facecolor('black')
        cbar = fig.colorbar(hb, ax=ax, pad=0.02)
        cbar.set_label('Average Flood Risk', fontsize=12, fontweight='bold')

        plt.tight_layout()
        output_file = self.output_path / _prefixed(f"spatial_risk_maps_{year}.png")
        plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"  [OK] Saved: {output_file.name}")

    def plot_cumulative_population_curves(self, years=(2020, 2050, 2100),
                                          flood_types=('combined', 'pluvial', 'fluvial', 'coastal')):
        """
        Cumulative distribution of station risk across continents.
        3×4 grid: rows = years, columns = flood types (combined, pluvial, fluvial, coastal).
        """
        print("\nGenerating cumulative risk distribution curves (multi-year, multi-type)...")

        continents = ['Africa', 'Asia', 'Europe', 'North America', 'South America', 'Oceania']
        fig, axes = plt.subplots(len(years), len(flood_types), figsize=(18, 10), sharex=True, sharey=True)
        palette = plt.cm.tab10.colors

        for row_idx, year in enumerate(years):
            for col_idx, ftype in enumerate(flood_types):
                ax = axes[row_idx, col_idx] if len(years) > 1 else axes[col_idx]
                risk_gdf = self._load_combined_risk_geodata(year=year, flood_keyword=ftype)
                if risk_gdf is None:
                    ax.text(0.5, 0.5, 'No data', ha='center', va='center', fontsize=9)
                    ax.axis('off')
                    continue

                for idx, continent in enumerate(continents):
                    subset = risk_gdf[risk_gdf['continent'] == continent]
                    if len(subset) == 0:
                        continue
                    risks = np.sort(subset['flood_risk'].values)
                    cumulative = np.arange(1, len(risks) + 1) / len(risks) * 100
                    ax.plot(risks, cumulative, linewidth=2.0,
                            color=palette[idx % len(palette)], label=continent if (row_idx == 0 and col_idx == 0) else "")

                threshold = 0.5
                ax.axvline(threshold, linestyle='--', color='gray', linewidth=1.0)
                if row_idx == 0 and col_idx == 0:
                    ax.text(threshold + 0.01, 5, 'Risk = 0.5', rotation=90, color='gray', fontsize=8)
                if row_idx == len(years) - 1:
                    ax.set_xlabel('Flood risk', fontsize=11)
                if col_idx == 0:
                    ax.set_ylabel('Stations below risk (%)', fontsize=11)
                ax.set_xlim(0, 1)
                ax.set_ylim(0, 100)
                ax.grid(True, alpha=0.25)
                ax.set_title(f'{year}, {ftype}', fontsize=10, fontweight='bold')

        # One legend for all continents
        handles, labels = axes[0, 0].get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels, loc='lower center', ncol=len(continents), fontsize=9)

        plt.tight_layout(rect=[0, 0.05, 1, 1])
        output_file = self.output_path / _prefixed("cumulative_curves.png")
        plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"  [OK] Saved: {output_file.name}")

    def plot_risk_scatter(self, years=(2020, 2050, 2100), flood_type='combined', risk_threshold=0.5):
        """
        Scatter of mean risk vs population share below threshold across years.
        Bubble size ∝ number of stations; color encodes Gini.
        """
        print("\nGenerating multi-year risk scatter plot...")

        records = []
        for year in years:
            risk_gdf = self._load_combined_risk_geodata(year=year, flood_keyword=flood_type)
            if risk_gdf is None:
                continue
            continent_stats = risk_gdf.groupby('continent')['flood_risk'].agg(['mean', 'std', 'count'])
            continent_stats.columns = ['mean_risk', 'std_risk', 'station_count']
            gini_df = self.gini_results[
                (self.gini_results['grouping'] == 'Continent') &
                (self.gini_results['year'] == year) &
                (self.gini_results['flood_type'] == flood_type)
            ][['subgroup', 'gini']].set_index('subgroup')
            merged = continent_stats.join(gini_df, how='inner')
            merged['fraction_safe'] = merged.index.map(
                lambda continent: (risk_gdf[risk_gdf['continent'] == continent]['flood_risk'] <= risk_threshold).mean() * 100
            )
            merged['year'] = year
            records.append(merged.reset_index().rename(columns={'index': 'continent'}))

        if not records:
            print("  [WARNING] Spatial data unavailable; skipping risk scatter plot.")
            return

        merged_all = pd.concat(records, ignore_index=True)
        colors_year = {2020: '#1f77b4', 2050: '#ff7f0e', 2100: '#d62728'}
        markers_year = {2020: 'o', 2050: 's', 2100: '^'}

        fig, ax = plt.subplots(figsize=(10, 7))
        for year in sorted(merged_all['year'].unique()):
            subset = merged_all[merged_all['year'] == year]
            ax.scatter(
                subset['mean_risk'], subset['fraction_safe'],
                s=np.clip(subset['station_count'] / 50, 60, 800),
                c=subset['gini'], cmap='plasma_r', vmin=merged_all['gini'].min(), vmax=merged_all['gini'].max(),
                edgecolors='black', linewidths=1, marker=markers_year.get(year, 'o'),
                label=str(year)
            )
            for _, row in subset.iterrows():
                ax.text(row['mean_risk'] + 0.008, row['fraction_safe'] + 1.2,
                        row['continent'], fontsize=8)

        ax.fill_between([0, 0.25], [0, 0], [100, 80], color='gray', alpha=0.15, hatch='///')
        #ax.text(0.02, 65, 'Infeasible zone', color='gray', fontsize=10)
        ax.set_xlabel('Mean Flood Risk', fontsize=14, fontweight='bold')
        ax.set_ylabel(f'Fraction below risk {risk_threshold:.2f} (%)', fontsize=14, fontweight='bold')
        ax.set_title(f'Inequality vs Accessibility across years ({flood_type.capitalize()} flood)', fontsize=16, fontweight='bold')
        x_label_values = (merged_all['mean_risk'] + 0.008).to_numpy(dtype=float)
        y_label_values = (merged_all['fraction_safe'] + 1.2).to_numpy(dtype=float)
        x_values = np.concatenate([merged_all['mean_risk'].to_numpy(dtype=float), x_label_values])
        y_values = np.concatenate([merged_all['fraction_safe'].to_numpy(dtype=float), y_label_values])
        x_values = x_values[np.isfinite(x_values)]
        y_values = y_values[np.isfinite(y_values)]
        if x_values.size:
            x_range = max(float(np.nanmax(x_values) - np.nanmin(x_values)), 1e-6)
            x_pad = max(0.025, x_range * 0.18)
            ax.set_xlim(max(0.0, float(np.nanmin(x_values)) - x_pad), min(1.0, float(np.nanmax(x_values)) + x_pad))
        if y_values.size:
            y_range = max(float(np.nanmax(y_values) - np.nanmin(y_values)), 1e-6)
            y_pad = max(6.0, y_range * 0.20)
            ax.set_ylim(max(0.0, float(np.nanmin(y_values)) - y_pad), min(100.0, float(np.nanmax(y_values)) + y_pad))
        ax.grid(True, alpha=0.3)

        # Colorbar for Gini
        sm = plt.cm.ScalarMappable(cmap='plasma_r',
                                   norm=plt.Normalize(vmin=merged_all['gini'].min(),
                                                      vmax=merged_all['gini'].max()))
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, pad=0.02)
        cbar.set_label('Gini coefficient', fontsize=12)
        ax.legend(title='Year', loc='lower left', fontsize=10, labelspacing=1.3)

        plt.tight_layout()
        output_file = self.output_path / _prefixed("risk_scatter.png")
        plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"  [OK] Saved: {output_file.name}")

    def plot_violin_plots(self):
        """
        Composite figure combining temporal and distribution views.
        Panel A (left): Global Gini vs year by flood type.
        Panel B (top-right): Continental Gini distribution (horizontal box plots).
        Panel C (bottom-right): Station-type Gini distribution (horizontal box plots).
        """
        print("\nGenerating combined temporal + distribution inequality figure...")
        plot_data = self.gini_results[
            self.gini_results['scenario'].str.contains('depth100yr')
        ].copy()

        fig = plt.figure(figsize=(14, 9))
        gs = fig.add_gridspec(2, 2, width_ratios=[1.2, 1.0], height_ratios=[1, 1.2])

        # Panel A - left column (occupies both rows)
        axA = fig.add_subplot(gs[:, 0])
        years = sorted(plot_data['year'].dropna().unique())
        flood_types = ['coastal', 'pluvial', 'fluvial', 'combined']
        colors_flood = {
            'coastal': '#1f77b4',
            'pluvial': '#ff7f0e',
            'fluvial': '#2ca02c',
            'combined': '#d62728'
        }
        markers_flood = {'coastal': 'o', 'pluvial': 's', 'fluvial': '^', 'combined': 'D'}
        global_data = plot_data[plot_data['grouping'] == 'Global']
        for ft in flood_types:
            series = []
            for y in years:
                sub = global_data[(global_data['flood_type'] == ft) & (global_data['year'] == y)]
                series.append(sub['gini'].values[0] if len(sub) > 0 else np.nan)
            axA.plot(years, series, marker=markers_flood[ft],
                     color=colors_flood[ft], linewidth=2.5, markersize=8,
                     label=ft.capitalize())
        axA.set_xlabel('Year', fontsize=12, fontweight='bold')
        axA.set_ylabel('Global Gini', fontsize=12, fontweight='bold')
        axA.set_title('(A) Global flood risk inequality over time', fontsize=14, fontweight='bold', loc='left')
        axA.grid(True, alpha=0.3)
        axA.set_ylim(0, 1)
        axA.set_xticks(years)
        axA.legend(loc='best', ncol=4, fontsize=9)

        # Panel B - continental distributions (top-right, horizontal boxes)
        axB = fig.add_subplot(gs[0, 1])
        cont_data = plot_data[plot_data['grouping'] == 'Continent']
        continents = ['Africa', 'Asia', 'Europe', 'North America', 'South America', 'Oceania']
        cont_vals = []
        cont_labels = []
        for cont in continents:
            vals = cont_data[cont_data['subgroup'] == cont]['gini'].values
            if len(vals) > 0:
                cont_vals.append(vals)
                cont_labels.append(cont.replace(' ', '\n'))
        positions = np.arange(len(cont_vals))
        if cont_vals:
            bp = axB.boxplot(
                cont_vals, positions=positions, vert=False, widths=0.6, patch_artist=True,
                boxprops=dict(facecolor='lightsteelblue', edgecolor='navy'),
                medianprops=dict(color='darkred', linewidth=1.5),
                whiskerprops=dict(color='navy'),
                capprops=dict(color='navy'),
                flierprops=dict(marker='o', markerfacecolor='white',
                                markeredgecolor='navy', markersize=4, alpha=0.8)
            )
            rng = np.random.default_rng(3)
            for i, vals in enumerate(cont_vals):
                jitter = rng.uniform(-0.18, 0.18, size=len(vals))
                axB.scatter(vals,
                            np.full_like(vals, positions[i]) + jitter,
                            color='navy', alpha=0.6, s=18, edgecolors='none')
            means = [np.mean(v) for v in cont_vals]
            max_idx = int(np.argmax(means))
            min_idx = int(np.argmin(means))

            axB.set_yticks(positions)
            axB.set_yticklabels(cont_labels, fontsize=9)
        axB.set_xlabel('Gini coefficient', fontsize=12, fontweight='bold')
        axB.set_title('(B) Inequality within continents\n(all years & flood types)', fontsize=13, fontweight='bold', loc='left')
        axB.set_xlim(0, 1)
        axB.grid(True, axis='x', alpha=0.3)

        # Panel C - station-type distributions (bottom-right, horizontal boxes)
        axC = fig.add_subplot(gs[1, 1])
        type_data = plot_data[plot_data['grouping'] == 'Station Type']
        types_order = ['Underground', 'Aboveground', 'Elevated']
        type_vals = []
        type_labels = []
        for t in types_order:
            vals = type_data[type_data['subgroup'] == t]['gini'].values
            if len(vals) > 0:
                type_vals.append(vals)
                type_labels.append(t)
        posT = np.arange(len(type_vals))
        if type_vals:
            bp2 = axC.boxplot(
                type_vals, positions=posT, vert=False, widths=0.5, patch_artist=True,
                boxprops=dict(facecolor='peachpuff', edgecolor='saddlebrown'),
                medianprops=dict(color='darkred', linewidth=1.5),
                whiskerprops=dict(color='saddlebrown'),
                capprops=dict(color='saddlebrown'),
                flierprops=dict(marker='o', markerfacecolor='white',
                                markeredgecolor='saddlebrown', markersize=4, alpha=0.8)
            )
            rng2 = np.random.default_rng(11)
            for i, vals in enumerate(type_vals):
                jitter = rng2.uniform(-0.17, 0.17, size=len(vals))
                axC.scatter(vals,
                            np.full_like(vals, posT[i]) + jitter,
                            color='saddlebrown', alpha=0.6, s=18, edgecolors='none')
            axC.set_yticks(posT)
            axC.set_yticklabels(type_labels, fontsize=10)
        axC.set_xlabel('Gini coefficient', fontsize=12, fontweight='bold')
        axC.set_title('(C) Inequality within station types\n(all years & flood types)', fontsize=13, fontweight='bold', loc='left')
        axC.set_xlim(0, 1)
        axC.grid(True, axis='x', alpha=0.3)

        fig.tight_layout(rect=[0, 0.02, 1, 0.96])
        output_file = self.output_path / _prefixed("gini_box.png")
        plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"  [OK] Saved: {output_file.name}")

    def plot_lorenz_curves(self, years=(2020, 2050, 2100), flood_type='combined'):
        """
        Lorenz curves for each continent with multiple years overlaid.
        Generates one figure per flood type, e.g. lorenz_continent_combined.png.
        """
        print(f"\nGenerating Lorenz curves for {flood_type} flood...")

        risk_by_year = {}
        for year in years:
            gdf = self._load_combined_risk_geodata(year=year, flood_keyword=flood_type)
            if gdf is not None:
                risk_by_year[year] = gdf

        if not risk_by_year:
            print("  [WARNING] Spatial data unavailable; skipping Lorenz curves.")
            return

        continents = ['Africa', 'Asia', 'Europe', 'North America', 'South America', 'Oceania']
        fig, axes = plt.subplots(2, 3, figsize=(20, 12))
        fig.suptitle(f'Lorenz Curves for Flood Risk ({flood_type.capitalize()} flood)', fontsize=18, fontweight='bold')

        colors_year = {2020: '#1f77b4', 2050: '#ff7f0e', 2100: '#d62728'}

        for ax, continent in zip(axes.ravel(), continents):
            has_data = False
            for year in years:
                if year not in risk_by_year:
                    continue
                subset = risk_by_year[year][risk_by_year[year]['continent'] == continent]
                if len(subset) == 0:
                    continue
                risks = np.sort(subset['flood_risk'].values)
                risks = risks[~np.isnan(risks)]
                if len(risks) == 0:
                    continue
                cumulative_risk = np.cumsum(risks)
                cumulative_risk /= cumulative_risk[-1]
                cumulative_share = np.arange(1, len(risks)+1) / len(risks)

                ax.plot(cumulative_share, cumulative_risk,
                        color=colors_year.get(year, 'gray'),
                        linewidth=2.5, label=str(year))
                has_data = True

            if not has_data:
                ax.text(0.5, 0.5, 'No data', ha='center', va='center')
                ax.set_title(continent, fontsize=14, fontweight='bold')
                ax.axis('off')
                continue

            ax.plot([0, 1], [0, 1], 'k--', linewidth=1.8, label='Equality')
            ax.set_title(continent, fontsize=14, fontweight='bold')
            ax.set_xlabel('Cumulative share of stations')
            ax.set_ylabel('Cumulative share of risk')
            ax.grid(True, alpha=0.3)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)

        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', ncol=len(years)+1)
        plt.tight_layout()
        output_file = self.output_path / _prefixed(f"lorenz_continent_{flood_type}.png")
        plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"  [OK] Saved: {output_file.name}")

    def plot_correlation_heatmap(self, year=None, flood_type=None, output_name="gini_correlation_heatmap.png"):
        """
        Correlation heatmap between Gini and key attributes.
        Uses all available scenarios by default (all years x all flood types).
        """
        print("\nGenerating correlation heatmap...")

        def infer_flood_type(name: str):
            name_l = name.lower()
            for ftype_name in ['coastal', 'pluvial', 'fluvial', 'combined']:
                if ftype_name in name_l:
                    return ftype_name
            return 'other'

        # Continent-level Gini rows form the base sample units:
        # one row per (continent, year, flood_type).
        continent_gini = self.gini_results[
            self.gini_results['grouping'] == 'Continent'
        ][['subgroup', 'year', 'flood_type', 'gini', 'mean_risk', 'n_stations']].copy()
        if year is not None:
            continent_gini = continent_gini[continent_gini['year'] == year]
        if flood_type is not None:
            continent_gini = continent_gini[continent_gini['flood_type'] == flood_type]
        if continent_gini.empty:
            print("  [WARNING] Insufficient continent-level data for heatmap.")
            return
        continent_gini = continent_gini.rename(columns={'subgroup': 'continent'})

        # Build scenario-level raw frame from checkpoints for requested scope.
        target_frames = []
        for scenario_name, risk_gdf in self.risk_data.items():
            scenario_year = self._extract_year_from_name(scenario_name)
            scenario_ftype = infer_flood_type(scenario_name)
            if year is not None and scenario_year != year:
                continue
            if flood_type is not None and scenario_ftype != flood_type:
                continue
            if scenario_ftype == 'other':
                continue

            needed_cols = ['continent', 'flood_risk', 'station_type']
            for candidate in ['vulnerability_index', 'gdp_vulnerability', 'hazard_level']:
                if candidate in risk_gdf.columns:
                    needed_cols.append(candidate)

            temp = risk_gdf[needed_cols].copy()
            temp['year'] = scenario_year
            temp['flood_type'] = scenario_ftype
            target_frames.append(temp)

        if not target_frames:
            print("  [WARNING] No risk frames available for requested heatmap scope.")
            return

        combined_risk = pd.concat(target_frames, ignore_index=True).dropna(subset=['continent'])

        agg_map = {'flood_risk': 'mean'}
        if 'vulnerability_index' in combined_risk.columns:
            agg_map['vulnerability_index'] = 'mean'
        if 'gdp_vulnerability' in combined_risk.columns:
            agg_map['gdp_vulnerability'] = 'mean'
        if 'hazard_level' in combined_risk.columns:
            agg_map['hazard_level'] = 'mean'

        agg = combined_risk.groupby(['continent', 'year', 'flood_type']).agg(agg_map).reset_index()
        agg = agg.rename(columns={
            'flood_risk': 'mean_risk_ft',
            'vulnerability_index': 'mean_v1',
            'gdp_vulnerability': 'mean_v3',
            'hazard_level': 'mean_hazard',
        })

        # Station-type shares from raw scenario data (normalize aliases first).
        stype_alias = {
            'ug': 'ug', 'underground': 'ug',
            'ag': 'ag', 'aboveground': 'ag', 'above_ground': 'ag',
            'elv': 'elv', 'elevated': 'elv', 'elev': 'elv'
        }
        combined_risk['_stype_key'] = (
            combined_risk['station_type'].astype(str).str.strip().str.lower().map(stype_alias)
        )
        combined_risk = combined_risk.dropna(subset=['_stype_key'])
        type_share = (
            combined_risk.groupby(['continent', 'year', 'flood_type', '_stype_key'])
            .size()
            .unstack(fill_value=0)
        )
        if not type_share.empty:
            type_share = type_share.div(type_share.sum(axis=1), axis=0).fillna(0)
            type_share = type_share.rename(columns={'ug': 'share_ug', 'ag': 'share_ag', 'elv': 'share_elv'}).reset_index()
        else:
            type_share = pd.DataFrame(columns=['continent', 'year', 'flood_type', 'share_ug', 'share_ag', 'share_elv'])

        features = continent_gini.copy()
        features = features.merge(agg, on=['continent', 'year', 'flood_type'], how='left')
        features = features.merge(type_share, on=['continent', 'year', 'flood_type'], how='left')

        for col in ['share_ug', 'share_ag', 'share_elv']:
            if col not in features.columns:
                features[col] = 0.0
        features = features.fillna(0)

        corr_columns = [c for c in [
            'gini', 'mean_risk',
            'mean_v1', 'mean_v3', 'mean_hazard',
            'share_ug', 'share_ag', 'share_elv'
        ] if c in features.columns]
        features = features[corr_columns].astype(float)
        if features.shape[0] < 3 or features.shape[1] < 2:
            print("  [WARNING] Not enough samples/features to compute correlation heatmap.")
            return
        corr_method = 'spearman'
        if all(c in features.columns for c in ['share_ug', 'share_ag', 'share_elv']):
            share_sum = (features['share_ug'] + features['share_ag'] + features['share_elv'])
            print(
                "  [INFO] share_* are compositional variables (sum to ~1). "
                f"Mean share sum={share_sum.mean():.4f}, "
                f"corr(UG,ELV)={features['share_ug'].corr(features['share_elv'], method=corr_method):.3f}"
            )
        corr_matrix = features.corr(method=corr_method)
        label_map = {
            'gini': 'Gini',
            'mean_risk': 'Risk',
            'mean_v1': 'Elderly',
            'mean_v3': 'GDP',
            'mean_hazard': 'Hazard',
            'share_ug': 'UG',
            'share_ag': 'AG',
            'share_elv': 'ELV',
        }
        corr_matrix = corr_matrix.rename(index=label_map, columns=label_map)
        corr_plot = corr_matrix.copy()
        # UG/AG/ELV are compositional shares constrained to sum to 1; their
        # internal 3x3 block is structurally dependent and not interpreted.
        comp_labels = [c for c in ['UG', 'AG', 'ELV'] if c in corr_plot.columns]
        if comp_labels:
            corr_plot.loc[comp_labels, comp_labels] = np.nan
        annot_vals = corr_plot.applymap(lambda x: f"{x:.3f}" if pd.notna(x) else "")

        if not SEABORN_AVAILABLE:
            print("  [INFO] seaborn not installed; correlation heatmap skipped.")
            return

        fig, ax = plt.subplots(figsize=(17, 13))
        cbar_ax = fig.add_axes([0.89, 0.18, 0.018, 0.46])  # smaller, slightly lower colorbar
        cmap = plt.cm.get_cmap('RdBu_r').copy()
        cmap.set_bad('#d9d9d9')
        sns.heatmap(
            corr_plot, annot=annot_vals, cmap=cmap, vmin=-1, vmax=1,
            linewidths=0.6, ax=ax, fmt="",
            annot_kws={"size": 15},
            cbar_ax=cbar_ax,
            cbar_kws={"label": "Correlation"}
        )
        if year is None and flood_type is None:
            title_suffix = "all scenarios"
        else:
            title_suffix = f"year={year if year is not None else 'all'}, flood_type={flood_type if flood_type is not None else 'all'}"
        ax.set_title(
            f'{corr_method.capitalize()} correlation between inequality and drivers ({title_suffix})',
            fontsize=24, fontweight='normal', pad=14
        )
        ax.tick_params(axis='both', labelsize=18)
        cbar_ax.tick_params(labelsize=17)
        cbar_ax.yaxis.label.set_size(20)
        fig.subplots_adjust(left=0.08, right=0.86, bottom=0.10, top=0.92)
        output_file = self.output_path / _prefixed(output_name)
        plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"  [OK] Saved: {output_file.name}")



    def plot_lorenz_all(self, years=(2020, 2050, 2100)):
        """
        Global Lorenz curves for all non-combined flood types across multiple years.
        Flood types: coastal, pluvial, fluvial.
        """
        print("\nGenerating global Lorenz curves for all flood types (lorenz_all.png)...")
        flood_types = ['coastal', 'pluvial', 'fluvial']
        colors = {'coastal': '#1f77b4', 'pluvial': '#ff7f0e', 'fluvial': '#2ca02c'}
        line_styles = {2020: '-', 2050: '--', 2100: ':'}
        alpha_map = {2020: 0.9, 2050: 0.7, 2100: 0.5}

        curves = []
        for ftype in flood_types:
            for year in years:
                gdf = self._load_combined_risk_geodata(year=year, flood_keyword=ftype)
                if gdf is None:
                    continue
                risks = np.sort(gdf['flood_risk'].values)
                risks = risks[~np.isnan(risks)]
                if len(risks) == 0:
                    continue
                cumulative_risk = np.cumsum(risks)
                cumulative_risk /= cumulative_risk[-1]
                cumulative_share = np.arange(1, len(risks)+1) / len(risks)
                curves.append((ftype, year, cumulative_share, cumulative_risk))

        if not curves:
            print("  [WARNING] No curves could be computed for lorenz_all.")
            return

        fig, ax = plt.subplots(figsize=(10, 7))
        for ftype, year, share, crepr in curves:
            color = colors[ftype]
            alpha = alpha_map.get(year, 0.6)
            ax.plot(share, crepr, color=color, alpha=alpha, linewidth=2.5,
                    linestyle=line_styles.get(year, '-'),
                    label=f'{ftype.capitalize()} {year}')
            ax.fill_between(share, share, crepr, color=color, alpha=alpha*0.15)

        ax.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Equality')
        ax.set_xlabel('Cumulative share of stations', fontsize=13, fontweight='bold')
        ax.set_ylabel('Cumulative share of risk', fontsize=13, fontweight='bold')
        ax.set_title('Global Lorenz curves by flood type and year', fontsize=15, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend(loc='lower right', fontsize=10, ncol=2)

        # Zoom inset for detailed differences
        from mpl_toolkits.axes_grid1.inset_locator import inset_axes
        inset = inset_axes(ax, width="45%", height="45%", loc='upper left')
        for ftype, year, share, crepr in curves:
            color = colors[ftype]
            alpha = alpha_map.get(year, 0.6)
            inset.plot(share, crepr, color=color, alpha=alpha,
                       linewidth=2, linestyle=line_styles.get(year, '-'))
        inset.plot([0, 1], [0, 1], 'k--', linewidth=1.5)
        inset.set_xlim(0, 0.4)
        inset.set_ylim(0, 0.6)
        inset.grid(True, alpha=0.3)
        inset.set_title('Zoom 0–0.4 risk band', fontsize=9)

        plt.tight_layout()
        output_file = self.output_path / _prefixed("lorenz_all.png")
        plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"  [OK] Saved: {output_file.name}")

    def apply_publication_style(self):
        """Apply consistent publication-ready matplotlib styling."""
        plt.style.use('seaborn-v0_8-paper')
        plt.rcParams.update({
            'font.size': 12,
            'axes.labelsize': 13,
            'axes.titlesize': 14,
            'xtick.labelsize': 11,
            'ytick.labelsize': 11,
            'legend.fontsize': 10,
            'figure.titlesize': 16,
            'lines.linewidth': 2.5,
            'lines.markersize': 8,
            'axes.linewidth': 1.5,
            'grid.linewidth': 0.8,
            'font.family': 'sans-serif',
            'font.sans-serif': ['Arial', 'DejaVu Sans'],
            'pdf.fonttype': 42,
            'ps.fonttype': 42
        })


# ============================= MAIN EXECUTION =================================
def main():
    """Main execution function"""
    print(f"\nStart time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    analysis = FloodRiskInequalityAnalysis()
    analysis.apply_publication_style()

    if not analysis.load_risk_checkpoints():
        print("\nERROR: Failed to load risk data. Exiting.")
        return
    if not analysis.calculate_inequality_metrics():
        print("\nERROR: Failed to calculate inequality metrics. Exiting.")
        return

    analysis.save_results()

    print("\n" + "="*80)
    print("GENERATING MULTI-LAYER VISUALISATIONS")
    print("="*80)
    analysis.plot_correlation_heatmap()

    #'''
    analysis.plot_spatial_accessibility_maps()
    analysis.plot_cumulative_population_curves()
    analysis.plot_risk_scatter()
    analysis.plot_violin_plots()
    # Lorenz curves for each flood type
    for ftype in ['combined', 'coastal', 'pluvial', 'fluvial']:
        analysis.plot_lorenz_curves(flood_type=ftype)
    analysis.plot_lorenz_all()
    analysis.plot_correlation_heatmap()

    print("\n" + "="*80)
    print("INEQUALITY ANALYSIS COMPLETE")
    print("="*80)
    print(f"End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"\nResults saved to: {analysis.output_path}")
    global_mean = analysis.gini_results[analysis.gini_results['grouping'] == 'Global']['gini'].mean()
    print(f"Average global Gini: {global_mean:.4f}")
    continent_rank = analysis.gini_results[
        analysis.gini_results['grouping'] == 'Continent'
    ].groupby('subgroup')['gini'].mean().sort_values(ascending=False)
    if not continent_rank.empty:
        print(f"Most unequal continent: {continent_rank.index[0]} ({continent_rank.iloc[0]:.4f})")
        print(f"Most equal continent: {continent_rank.index[-1]} ({continent_rank.iloc[-1]:.4f})")
    print("\n" + "="*80)
#'''

if __name__ == "__main__":
    main()
