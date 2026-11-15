# Synthetic dataset metadata

This directory contains synthetic examples for GSGxSCALES workflows.
## File format

The datasets are headerless, comma-separated numeric tables:

- 1D files contain columns ordered as `x,y`, where `x` is the coordinate and
  `y` is the observed value.
- 2D files contain columns ordered as `x,y,z`, where `x` and `y` are the
  coordinates and `z` is the observed value.

Coordinates are expressed in grid units, and observed values are expressed in
arbitrary units. The observation counts below refer to data rows; the files do
not contain header rows.

## Dataset inventory

| File | Model workflow | Layout | Observations |
| --- | --- | --- | ---: |
| [`Y_unimodal.csv`](Y_unimodal.csv) | Unimodal GSG | Regular 2D, $256\times256$ | 65,536 |
| [`Y_unimodal_irregular.csv`](Y_unimodal_irregular.csv) | Unimodal GSG | Irregular 2D | 130,865 |
| [`Y_bimodal.csv`](Y_bimodal.csv) | Bimodal GSG-MIX | Regular 2D, $256\times256$ | 65,536 |
| [`Y_bimodal_irregular.csv`](Y_bimodal_irregular.csv) | Bimodal GSG-MIX | Irregular 2D | 131,016 |
| [`Y_unimodal_1d.csv`](Y_unimodal_1d.csv) | Unimodal GSG | Regular 1D series | 16,384 |
| [`Y_unimodal_1d_irregular.csv`](Y_unimodal_1d_irregular.csv) | Unimodal GSG | Irregular 1D series | 16,333 |
| [`Y_bimodal_1d.csv`](Y_bimodal_1d.csv) | Bimodal GSG-MIX | Regular 1D series | 16,384 |
| [`Y_bimodal_1d_irregular.csv`](Y_bimodal_1d_irregular.csv) | Bimodal GSG-MIX | Irregular 1D series | 16,354 |

The regular 2D datasets are complete $256\times256$ grids with unit spacing.
The regular 1D datasets contain 16,384 unit-spaced locations.

## Irregular-data construction

The irregular datasets were obtained by randomly retaining approximately 50%
of the locations from denser regular source realizations generated with the
same model parameters reported below. The 2D sources contain $512\times512$
observations, while the 1D sources contain 32,768 observations.

## Generating parameters

Underlying Gaussian fields were generated unconditionally with Sequential
Gaussian Simulation through its Python implementation in
[GeostatsPy](https://github.com/GeostatsGuy/GeostatsPy). 
We rely on an exponential correlation with correlation length $\lambda_G$.

GSG fields are obtained as $Y=\mu+UG$, with independent lognormal
subordinators satisfying $\ln U\sim\mathcal{N}\left(0,(2-\alpha)^2\right)$.

### 2D examples

| Field or mode | $\mu$ | $\alpha$ | $\sigma_G^2$ | $\lambda_G$ |
| --- | ---: | ---: | ---: | ---: |
| Unimodal GSG | 2.0 | 1.5 | 0.25 | 6.0 |
| GSG-MIX Mode 1 | 1.75 | 1.55 | 0.05 | 8.0 |
| GSG-MIX Mode 2 | -2.5 | 1.7 | 0.15 | 10.0 |

### 1D examples

| Series or mode | $\mu$ | $\alpha$ | $\sigma_G^2$ | $\lambda_G$ |
| --- | ---: | ---: | ---: | ---: |
| Unimodal GSG | 3.0 | 1.45 | 0.35 | 15.0 |
| GSG-MIX Mode 1 | -2.25 | 1.65 | 0.10 | 11.0 |
| GSG-MIX Mode 2 | 2.0 | 1.75 | 0.25 | 13.0 |


## Mixture indicators

Mode 1 is selected by indicator value one and Mode 2 by underlying indicator value zero.  
Both GSG-MIX examples have target Mode 1 proportion $p=0.30$.

- The 2D indicator contains one dominant irregular cluster and two
  detached smaller polygon clusters.

- The 1D indicator contains two disconnected intervals.
