---
output:
  pdf_document: default
  html_document: default
---

# Multinomial Analysis: Code and Reproducibility Guide

This folder contains the Python scripts used to implement the Skewed Multinomial Probit (SMNP) model and the standard Multinomial Probit (MNP) comparison model.
This README gives the end-to-end workflow for reproducing the multinomial results and then describes the individual scripts.
The analyses use multiple MCMC chains and can be computationally intensive. The full simulation study is therefore best run on a multicore machine or computing cluster.


## 1. Quick Example

Before running the full simulation study, a small example can be used to verify that the code executes correctly.
For example, the following runs the half-normal SMNP simulation at N = 300 using only 2 replications, 2 chains, and reduced MCMC settings:

```bash
python run_sim.py --cell-index 4 --R 2 --n-samples 2000 --burn-in 1000 
--n-chains 2 --thin 1 --out-root ./example_results
```
The command creates output under: 
```text
example_results/smnp_multinomial/halfnormal/result_N_300_unconstrained/
``` 
The output contains the replicate-level results and the saved MCMC chain files needed by the post-processing scripts (unless `--no-save-draws` is used).
For this reduced example, because only one simulation cell and two MCMC chains are run, post-process the cell directly using ``postprocess_smnp_recovery.py``
with --expected-chains 2 as follows

```bash
python postprocess_smnp_recovery.py 
  --cell-dir ./example_results/smnp_multinomial/halfnormal/result_N_300_unconstrained/ 
  --N 300 --g-dist halfnormal --expected-chains 2
```
and the result is written to 

```text
./example_results/smnp_multinomial/halfnormal/result_N_300_unconstrained/postprocess_recovery/
```
To extract results for the single simulation cell, run

```bash
python extract_recovery_tables.py 
  --component-path "./example_results/smnp_multinomial/halfnormal/
  result_N_300_unconstrained/postprocess_recovery" 
  --component-name recovery_component_summary.csv 
```

for parameter recovery and

```bash
python extract_predictive_tables.py  
  --sim-root "./example_results/" 
  --g-dists halfnormal 
  --sample-sizes 300
```

for predictive-performance tables.

## 2. Reproducing the multinomial simulation study

### 2.1 Simulation grid

The simulation driver is `run_sim.py`. The current simulation grid is defined by two mixing distributions (exponential, halfnormal) and four sample sizes (300, 500, 1000, 1500).
`run_sim.py` uses a cell index to select one combination of mixing distribution and sample size (referred to as a cell). The mapping is:

| Cell index | Mixing distribution | N |
| ---: | --- | ---: |
| 0 | exponential | 300 |
| 1 | exponential | 500 |
| 2 | exponential | 1000 |
| 3 | exponential | 1500 |
| 4 | halfnormal | 300 |
| 5 | halfnormal | 500 |
| 6 | halfnormal | 1000 |
| 7 | halfnormal | 1500 |

### 2.2 Full manuscript simulation settings

For one simulation cell, use:

```bash
python run_sim.py --cell-index cell_index --R 50 --n-samples 60000 --burn-in 20000 
--n-chains 4 --thin 1 --base-seed 1000 --out-root ./results
```

Replace `cell_index` with the desired value ``0, 1, 2, 3, 4, 5, 6, 7`` corresponding to the 8 combinations we have in our work.
Each simulation cell is independent and can be run separately. On a computing cluster, these cells can be submitted as separate array jobs.
The results of these runs are saved in a directory of the form 
```text
./results/smnp_multinomial/{mixing_distribution}/result_N_{N}_unconstrained/
```
The simulation workflow creates a seed manifest and separate folders for the simulation replications. 
The saved outputs include the MCMC chain files used by the post-processing code. The chain files follow the pattern:

```text
<fit_name>_chain1.npz
<fit_name>_chain2.npz
...
```

The four model/data combinations used in the recovery study are ``smnp_on_smnp_recov, mnp_on_smnp_recov, smnp_on_mnp_recov, and mnp_on_mnp_recov,``
while ``smnp_on_smnp, mnp_on_smnp, smnp_on_mnp and mnp_on_mnp`` are used in the predictive study.
The saved chain files are required for later parameter-recovery summaries.
Therefore, we do not use `--no-save-draws` when the goal is to reproduce the manuscript recovery results.
The per-observation latent `g` draws can be large. They are not saved by default. 
However, we can use `--save-g` only when those draws are specifically needed.
The saved outputs are then passed to the post-processing step.

## 3. Post-processing and parameter recovery
After all the simulation cells have completed, run:

```bash
python run_all_postprocess.py --scratch-root ./results
```

The post-processing code calls the ``postprocess_smnp_recovery.py`` which computes parameter-recovery and MCMC diagnostic summaries for each simulation cell, 
writes the cell-level outputs to 
```text
./results/smnp_multinomial/{mixing_distribution}/result_N_{N}_unconstrained/postprocess_recovery/
```
and combines the summaries across simulation cells in
``results/smnp_multinomial/recovery_all_cells/``. The consolidated files in the ``recovery_all_cells`` folder are named ``recovery_component_summary_all.csv`` and
``recovery_block_summary_all.csv``. These files contain recovery summaries at different levels of aggregation and are the main files used to construct the simulation parameter-recovery tables reported in the manuscript.

To extract the recovery result tables (Tables 1-3, B1,B2,B4,B7), we run the script ``extract_recovery_tables.py`` as 

```bash
python extract_recovery_tables.py --component-path "./results/"
```

which takes ``recovery_component_summary_all.csv`` as input, while ``extract_predictive_tables.py`` which takes per-cell ``aggregate/all-replicates.csv`` as input,
is used to extract the predictive-performance tables (Tables 4, B5,B6) implemented as

```bash
python extract_predictive_tables.py  --sim-root "./results/"
```

## 4. Simulation workflow summary

The simulation workflow is as follows:

```text
run_sim.py -> replication_runner.py -> saved replicate results and MCMC draws ->
run_all_postprocess.py -> postprocess_smnp_recovery.py -> 
combine recovery CSV files -> extract_recovery_tables.py / extract_predictive_tables.py
```

## 5. Reproducing the real-data analysis

The driver is `run_real.py`. This script supports repeated train-test splits for predictive comparison of SMNP and MNP,
and full-data fitting for posterior inference on model parameters. The MIMIC-IV-ED data used in the manuscript are 
available through PhysioNet to credentialed users and therefore cannot be redistributed with this repository.
Below is the guide on how to implement the real-data code.

### 5.1 Repeated train-test predictive analysis
To run the SMNP analysis with both mixing distributions over 50 repeated stratified train-test splits:

```bash
python run_real.py \
    --data-path /path/to/processed_real_data \
    --g-dist both \
    --out-dir ./smnp_real \
    --test-size 0.30 \
    --n-reps 50 \
    --base-seed 1000 \
    --n-samples 50000 \
    --burn-in 20000 \
    --n-chains 4 \
    --thin 1
```

For each repetition, the MNP and SMNP models are evaluated on the same held-out split so that 
their predictive differences are paired within a repetition. To run either mixing distribution 
separately, use ``--g-dist exponential`` or ``--g-dist halfnormal.`` The repeated-split outputs are stored under:

```text
./smnp_real/prediction/both/run_000,run_001.../
```

If repeated splits are run independently on a computing cluster using `--cell-index`, 
the completed repetitions can be aggregated afterward with:


```bash
python run_real.py \
    --data-path /path/to/processed_real_data \
    --g-dist both \
    --out-dir ./smnp_real \
    --aggregate-only \
    --n-reps 50
```

The `aggregate` directory created in the ``prediction folder`` contains the main files used for reporting the repeated-split comparison, including:

```text
all_splits.csv
summary.csv
smnp_{mixing distribution}_vs_mnp_paired_test.csv
smnp_{mixing distribution}_vs_mnp_recall_by_class.csv
```


### 5.2 Full-data posterior inference

The full-data analysis fits the requested model to all observations in the supplied analysis file 
and produces posterior parameter summaries. To implement, run:

```bash
python run_real.py \
    --data-path /path/to/processed_real_data \
    --g-dist both \
    --out-dir ./smnp_real \
    --inference-only \
    --n-samples 50000 \
    --burn-in 20000 \
    --n-chains 4 \
    --thin 1
```

The full-data results are written under: ``./smnp_real/inference/mnp, smnp_halfnormal, smnp_exponential/``.
The inference directories contain posterior summaries such as regression coefficients on the original covariate scale, covariance parameters, skewness loadings, and derived asymmetry summaries.
To extract the real-data result tables (Tables 6, B8,B9), we run 

```bash
python extract_realdata_tables.py
```


## 6. Main model files

### `smnp_implementation.py`

This is the main SMNP sampler class that brings together the Gibbs sampling steps and controls the overall model fitting process. The same class can also be used to fit the standard multinomial probit model by turning off the skewness component.

### `parameter_initialization.py`

This defines the default prior settings and initializes the model parameters before Gibbs sampling begins.

### `w_initialization.py`

This creates initial values for the latent utility matrix `W`.

### `sample_w.py`

This updates the latent utilities `W` during Gibbs sampling.

### `g_sampling.py`

This updates the shared latent mixing variable `g_i` for each observation. The code supports the mixing distribution used in the model, such as half-normal or exponential.

### `beta_sampling.py`

This updates the regression coefficient matrix `beta`.

### `delta.py`

This updates the skewness loading vector `delta`. The parameter controls how strongly the shared latent mixing variable affects the non-reference alternatives.

### `psi_construction.py`

This handles the covariance structure of the latent utilities. It updates the covariance-related parameters and reconstructs the full covariance matrix `Psi`.

### `truncated_normal.py`

This contains helper functions used for drawing from truncated normal distributions when sampling the latent utilities and latent mixing variables.

### `sampling_gibbs.py`

This runs the Gibbs sampler.

## 7. Simulation files

### `data_generation.py`

This generates simulated multinomial data from both the SMNP and standard MNP models.

### `run_sim.py`

This is the main command-line script for running one cell of the multinomial simulation study.

### `replication_runner.py`

This runs repeated simulation experiments, saves replicate-level outputs, and combines information across replications.

## 8. Diagnostics and prediction

### `smnp_with_diagnostics.py`

This fits the model and connects the sampler with the diagnostic and prediction procedures. It is used by the replication and real-data code to run the model and collect the required output.

### `smnp_diagnostics.py`

This computes posterior and predictive diagnostics.

## 9. Post-processing files

### `postprocess_smnp_recovery.py`

This reads saved posterior draws after the simulation has finished. It summarizes parameter recovery for quantities such as `beta`, `delta`, `Psi`, and derived skewness measures for each simulation cell. It also computes convergence summaries such as R-hat and effective sample size.

### `run_all_postprocess.py`

This runs `postprocess_smnp_recovery.py` across the manuscript simulation cells and combines the cell-level recovery summaries into consolidated output files.

## 10. Real-data analysis

### `run_real.py`

This is the main script for the real-data analysis. It loads the processed real dataset and compares the SMNP and MNP models on the observed data.

The repeated train-test analysis is used for predictive performance, while the full-data analysis is used for posterior inference on the model parameters.

## 11.Results extraction 

### `extract_predictive_tables.py`
Creates the recovery Tables 1-3, B1, B2, B4, and B7.

### `extract_predictive_tables.py`
Creates the predictive Tables 4, B5, and B6.

### `extract_realdata_tables.py`
Creates the real data Tables 6, B8, and B9.

