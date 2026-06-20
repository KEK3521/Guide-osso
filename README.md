# Guide-osso
Ons eerste model

## Environment setup

The recommended setup is to use Conda, Miniconda, or Mamba. Full Anaconda is not required.

Create the environment from `environment.yml`:

```bash
conda env create -f environment.yml
conda activate guidehouse-peakmodel
```

If the environment already exists, update it with:

```bash
conda env update -f environment.yml --prune
conda activate guidehouse-peakmodel
```

After creating or updating the environment, open the project in VS Code and select the `guidehouse-peakmodel` environment as the Python interpreter and notebook kernel.

If `conda` is not recognized in the VS Code terminal on Windows, open Anaconda Prompt or Miniconda Prompt and run the commands there.

Large raw data files are not stored on GitHub. Place them locally in:

```text
data/raw/
```

## Command-line model run

Run the base-case model for a selected CBS buurt code with:

```bash
conda activate guidehouse-peakmodel
python main.py --mode base --area-code BU19631000
```

Run the full selected-buurt workflow with:

```bash
python main.py --mode all --area-code BU19631000
```

Replace `BU19631000` with another CBS buurt code to run the same pipeline for another area. You can also use a CBS wijk code such as `WK044800`; the model then aggregates all underlying buurten in that wijk before running the pipeline. The command rebuilds the hourly demand/PV profile, recalculates baseline grid exceedance, runs HT-ATES, modular community battery and aggregated home battery sizing, and writes results to:

```text
outputs/results/
```

`--mode all` first runs the base case for the selected buurt, then runs the economic sensitivity and technical sensitivity for that same buurt. The sensitivity CSV files in `outputs/results/` are overwritten on each run, so they do not keep stale results from a previous area.

For a new buurt, the model uses a cached PVGIS profile if available in `data/processed/pv_cache/`. If no cache exists yet, the first run fetches a PVGIS profile and saves it locally for later runs.

## Local Streamlit app

The local Streamlit app provides a simple interface around the same pipeline. It does not change the scientific model logic.

After activating the environment, start the app with:

```bash
streamlit run app.py
```

In the app, enter a CBS buurt code such as `BU19631000` or a wijk code such as `WK044800`. The app first checks whether cached results already exist for that selected area. If they do, the tables and figures load directly without rerunning the model. If not, press **Run / refresh base case** or **Run / refresh full analysis** to calculate and save a new scenario.

Streamlit scenario outputs are stored per area code:

```text
outputs/scenarios/<AREA_CODE>/results/
outputs/scenarios/<AREA_CODE>/figures/
```

This keeps the app responsive when switching back to an area that was already analysed. Rerunning the same area overwrites that area's cached outputs instead of creating duplicate result folders.
