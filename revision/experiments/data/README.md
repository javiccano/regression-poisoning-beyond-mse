# Datasets and credits

This folder contains the inputs for all six real-world regression datasets.
`raw/` contains five original UCI ZIP archives; `processed/` contains the
California Housing NumPy snapshot. With the dependencies installed, the
experiments load these files without network access.

From the `experiments/` folder, load the inputs and print the sample and
feature counts with:

```bash
python -m baseline.real_world_datasets
```

## Preparation

The transformations below precede the training, validation and test splits.
Feature counts exclude the intercept added by the regression model.

| Dataset | Samples | Features | Label | Preparation |
|---|---:|---:|---|---|
| California Housing | 20,640 | 8 | Median house value in units of $100,000 | Store the arrays returned by scikit-learn's `fetch_california_housing`. Rooms, bedrooms and occupancy are averages per household. |
| Concrete Strength | 1,030 | 8 | Compressive strength (MPa) | Read `Concrete_Data.xls`; retain the eight features in their original order, named `x0` through `x7`. |
| Appliances Energy | 19,735 | 25 | Appliance energy use (Wh) | Sort by timestamp; remove the timestamp and generated random columns `rv1` and `rv2`; retain the other features, including lighting energy use. |
| Seoul Bike | 8,760 | 27 | Hourly rented-bike count | Sort by date and hour. Encode hour and month with sine/cosine pairs, weekday with seven indicators, and season, holiday and functioning-day categories with indicators; retain eight weather features. |
| Parkinsons Telemonitoring | 5,875 | 19 | `motor_UPDRS` score | Retain age, sex, time since recruitment and sixteen voice measurements. Remove `total_UPDRS`; reserve `subject#` for separating people across subsets. |
| Abalone | 4,177 | 10 | Number of shell rings | Encode sex with three indicators (`F`, `I`, `M`) and retain seven physical measurements. Do not convert rings to age. |

For Concrete, `x0` through `x7` correspond to cement, blast furnace slag, fly
ash, water, superplasticizer, coarse aggregate, fine aggregate and age. The
loader rejects non-finite values. Both temporally sourced datasets, Appliances
and Seoul, use the offline random splits described in the experiment protocol.
Standardization uses clean training statistics and remains fixed after poisoning.

## Dataset notices

The datasets belong to their respective providers. Their licenses apply
separately from any license for the code. Keep these notices and the providers'
descriptions when redistributing the data.

The source records below identify Creative Commons Attribution 4.0
International (CC BY 4.0) for the supplied data releases. See the
[license summary](https://creativecommons.org/licenses/by/4.0/) and
[legal text](https://creativecommons.org/licenses/by/4.0/legalcode).
The preparation described above does not imply endorsement by the providers.
These source and license records were checked for the original experiment
release on September 30, 2026.

### California Housing

Original attribution: R. Kelley Pace and Ronald Barry, *Sparse Spatial
Autoregressions*, Statistics & Probability Letters, 33(3), 291-297, 1997,
[DOI 10.1016/S0167-7152(96)00140-X](https://doi.org/10.1016/S0167-7152(96)00140-X).
The data were derived from the 1990 U.S. Census and distributed through StatLib.

The included snapshot was produced by scikit-learn's
`fetch_california_housing`. Its
[dataset description](https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset)
records the provenance and feature/label meanings. The
[version 1.8.0 loader](https://github.com/scikit-learn/scikit-learn/blob/1.8.0/sklearn/datasets/_california_housing.py)
downloads `cal_housing.tgz`, Figshare file 5976036.

That file belongs to Nelson Liu's 2016 release, *scikit-learn california
housing dataset cal_housing.tgz*, version 2,
[DOI 10.6084/m9.figshare.3829992.v2](https://doi.org/10.6084/m9.figshare.3829992.v2).
The [Figshare record](https://figshare.com/articles/dataset/cal_housing_tgz/3829992)
and [metadata](https://api.figshare.com/v2/articles/3829992) list the file and
CC BY 4.0 license. This data-release license is separate from scikit-learn's
BSD software license. `processed/california.npz` stores the loader's eight
features and scaled house-value label.

### UCI datasets

Each linked UCI source page records CC BY 4.0 and the attribution below.
The five ZIP archives are unchanged copies of the UCI downloads.

| Included archive | Attribution and dataset DOI | UCI source and license record |
|---|---|---|
| `raw/concrete_strength.zip` | I-Cheng Yeh (1998), *Concrete Compressive Strength*. [10.24432/C5PK67](https://doi.org/10.24432/C5PK67) | [Dataset 165](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength) |
| `raw/appliances_energy.zip` | Luis Candanedo (2017), *Appliances Energy Prediction*. [10.24432/C5VC8G](https://doi.org/10.24432/C5VC8G) | [Dataset 374](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction) |
| `raw/seoul_bike.zip` | *Seoul Bike Sharing Demand* (2020), UCI Machine Learning Repository. [10.24432/C5F62R](https://doi.org/10.24432/C5F62R) | [Dataset 560](https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand) |
| `raw/parkinsons_telemonitoring.zip` | Athanasios Tsanas and Max Little (2009), *Parkinsons Telemonitoring*. [10.24432/C5ZS3N](https://doi.org/10.24432/C5ZS3N) | [Dataset 189](https://archive.ics.uci.edu/dataset/189/parkinsons+telemonitoring) |
| `raw/abalone.zip` | Warwick Nash, Tracy Sellers, Simon Talbot, Andrew Cawthorn and Wes Ford (1994), *Abalone*. [10.24432/C55C7W](https://doi.org/10.24432/C55C7W) | [Dataset 1](https://archive.ics.uci.edu/dataset/1/abalone) |

The Parkinsons source also requests citation of Athanasios Tsanas, Max A.
Little, Patrick E. McSharry and Lorraine O. Ramig, *Accurate Telemonitoring of
Parkinson's Disease Progression by Noninvasive Speech Tests*, IEEE Transactions
on Biomedical Engineering (2010). Original descriptions within the UCI archives
retain the providers' additional acknowledgments and references.
