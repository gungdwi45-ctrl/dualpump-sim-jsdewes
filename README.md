# dualpump-sim-jsdewes

Hourly simulation code for off-grid PV irrigation with a reservoir. This repository reproduces the simulation results of the manuscript
"Stored Water, Not a Second Pump: Reliability of Reservoir-Based Off-Grid Solar
Irrigation under Intermittent Water Access in Bali, Indonesia" (submitted to the
Journal of Sustainable Development of Energy, Water and Environment Systems, 2026).

## Contents

| Path | What it is |
|---|---|
| `dualpump_sim.py` | Hourly electrical-hydraulic model (dual-pump reservoir, direct, gravity-tank and shifted-schedule systems), forward and reverse sizing, and all analyses in the paper |
| `data/POWER_Point_Hourly_20200101_20241231_008d65S_115d22E_LST.csv` | NASA POWER hourly data, 1 Jan 2020 to 31 Dec 2024, local solar time, latitude -8.65, longitude 115.22 (Badung, Bali): global horizontal irradiance, 2 m temperature, relative humidity, wind speed. Source: https://power.larc.nasa.gov |
| `results/` | Output of the full run used in the paper (see below) |
| `requirements.txt` | Python packages needed |

## How to run

Python 3.9 or later with numpy and matplotlib:

    pip install -r requirements.txt
    python dualpump_sim.py --weather data/POWER_Point_Hourly_20200101_20241231_008d65S_115d22E_LST.csv --all --out results_new

The full run takes about 3 minutes on a standard PC. `--quick` runs every analysis
on smaller grids for a fast test. All model parameters are in the `Params` class at
the top of the script (Table 1 of the paper).

## Output files and where they appear in the paper

| File | Content | Paper |
|---|---|---|
| `A_scenarios.csv` | C1-C4 and the three single-pump baselines under scenarios S1-S8 | Tables 8, 9, 12 |
| `B_forward_monotonicity.csv` | Unmet ratio versus number of polybags for C1 under S1 | Forward sizing |
| `C_reverse_grid.csv`, `C_reverse_best.csv` | Reverse-sizing grid and lexicographic minima | Table 6, Figure 3 |
| `D_nominal_autonomy.csv` | Nominal hydraulic, electrical and system autonomy | Table 7 |
| `E_critical_window.csv` | Critical water-access threshold, windows [0,h) and centred on 12:00 | Table 10 |
| `F_heat_*.png` | Sensitivity heatmaps: buffer days versus access window, and buffer days versus PV capacity | Figure 7a, 7b (Figure 7c, number of polybags versus access window, is not part of `--all`) |
| `G_gravity_PV_vs_tank.csv/.png` | Battery-free gravity tank, PV capacity versus tank size, S5 and S8 | Figure 6 |
| `H_initial_conditions.csv` | Half-full versus full initial reservoir | Initial-conditions results |
| `RUN_LOG.txt` | Weather summary, sizing results and all parameter values of the run | |

A new run with the same inputs gives CSV files identical to those in `results/`.

## Data source

The weather file was downloaded from the NASA Prediction of Worldwide Energy Resources
(POWER) project, https://power.larc.nasa.gov (hourly API, local solar time). Users of
these data should acknowledge NASA POWER as the source.

## Code authorship

The code was written with AI assistance (Claude, Anthropic) from the model equations in
the paper and was checked by the authors, as stated in the paper's declaration of
generative AI use.

## How to cite

Please cite the paper and this repository. GitHub's "Cite this repository" button uses
`CITATION.cff`. If the repository is archived on Zenodo, cite the Zenodo DOI of the
release used.

## Licence

See `LICENSE`.
