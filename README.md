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
