# Data Sources And Calibration Priors

This folder is for prior ingestion, not for claiming process validation.

- Public and literature data are used as model priors.
- User-provided etch rates are the primary calibration data for material-rate tuning.
- User SEM and profile data are the primary calibration data for taper, bow, gouge, and microtrench behavior.
- User OES data are calibration inputs for endpoint and plasma-state features.
- The model is not validated until it has been compared against real process results from the target flow.

## Source Quality Tags

- `A`: same chemistry, same material, numerical etch-rate or profile data
- `B`: same chemistry family, partial numerical data
- `C`: same material or process family, qualitative trends only
- `D`: background plasma or surface-chemistry reference only

## Intended Use

- `literature_seed_list.yaml` stores search themes for a later literature pass.
- `public_data_registry.csv` tracks candidate public sources and source-quality tags.
- `extracted_etch_data_template.csv` is the row-based template for manually extracted public or user etch data.
- `extracted_profile_data_template.csv` is the coordinate template for digitized SEM or profile traces.
- `oes_lines_seed.csv` is a placeholder list of OES features to verify against real references.
- `notes/` is for extraction notes, screenshots, and manual interpretation logs.

Do not assume any public source exactly matches the final chamber, stack, or wafer conditions. Treat public values as defensible priors until they are replaced or corrected by real tool data.
