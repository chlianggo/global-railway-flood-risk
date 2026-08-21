# Global railway flood risk

This project records the connected Python workflows used to prepare global railway data, map flood exposure, estimate network risk and examine the distribution of mobility and socioeconomic burdens.

The workflow covers OpenStreetMap station cleaning, railway geometry preparation, exposure calculation, risk assessment, mapping and inequality analysis.

## Data and paths

External railway, flood and socioeconomic datasets are excluded from the repository. Scripts use repository-relative locations by default; the external data root can be supplied through the `GLOBAL_RAIL_DATA_DIR` environment variable.
