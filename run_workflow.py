#!/usr/bin/env python3
"""Run the flood-risk workflow with V4 total-track-per-station exposure enabled."""

from __future__ import annotations

import argparse
import os

from global_flood_risk import GlobalFloodRiskRatioBased


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--prefix",
        default=os.environ.get("GLOBAL_METRO_RESULT_PREFIX", "v4_"),
        help="Prefix for regenerated V4 risk outputs. Default: v4_",
    )
    args = parser.parse_args()

    calc = GlobalFloodRiskRatioBased(
        ssp_scenario="SSP2",
        target_year=2050,
        use_track_exposure=True,
        output_prefix=args.prefix,
    )

    if not calc.load_hazard_data():
        raise RuntimeError("Failed to load hazard data.")
    calc.load_gdp_vulnerability()
    if not calc.load_vulnerability_data():
        raise RuntimeError("Failed to load population vulnerability data.")
    if not calc.load_track_exposure_v4():
        raise RuntimeError("Failed to load V4 total-track-per-station exposure data.")

    if not calc.calculate_flood_risk(force_recalculate=True):
        raise RuntimeError("Failed to calculate V4 flood risk.")
    calc.generate_risk_summary()
    calc.save_detailed_results()


if __name__ == "__main__":
    main()
