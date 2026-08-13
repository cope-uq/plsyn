# plsyn

`plsyn` fits statistical baseline/noise models and a physics-based quenching
model to photoluminescence (PL) time-series, then generates synthetic sensor
traces. The repository includes example simulated datasets for two sensor
compounds.

## Installation

Python 3.10 or later is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy pandas scipy pywavelets matplotlib seaborn tqdm numba
```

Run commands from the repository directory. Use `python plsyn.py --help` or
`python plsyn.py <command> --help` for the complete command reference.

## Quick start

Plot the bundled baseline and quenching datasets:

```bash
python plsyn.py plot-data-baseline \
  --baseline data/compound1_baselines.csv --normalize

python plsyn.py plot-data-quench \
  --quench data/compound1_quenches.csv --normalize
```

Fit a complete Compound 1 sensor model:

```bash
python plsyn.py fit-sensor \
  --baseline data/compound1_baselines.csv \
  --quench data/compound1_quenches.csv \
  --sensor compound1.npz \
  --density 1.23 \
  --molecular-weight 580.703 \
  --film-thickness 20 \
  --intro-duration 2 \
  --seed 42
```

Generate ten complete 400-s traces, with a 200-s quenching segment at the end:

```bash
python plsyn.py save-full \
  --sensor compound1.npz \
  --out compound1_generated.csv \
  --length 400 \
  --quench-length 200 \
  --n 10 \
  --seed 42
```

Plot generated traces or the fitted PCA/KDE distributions:

```bash
python plsyn.py plot-generated-full \
  --sensor compound1.npz \
  --length 400 \
  --quench-length 200 \
  --n 10 \
  --seed 42 \
  --normalize

python plsyn.py plot-kde --sensor compound1.npz --model baseline
python plsyn.py plot-kde --sensor compound1.npz --model quench
```

For Compound 2, use `data/compound2_*.csv`, density `1.02`, molecular weight
`2444.6`, and film thickness `20`.

## Data and outputs

Input CSV files must contain a strictly increasing time axis in the first
column and one PL trace per remaining column. Fitted sensor objects and all
generated CSV files are written under `data/out/`, which is created
automatically.
