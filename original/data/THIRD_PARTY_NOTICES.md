# Third-party dataset notices

The datasets belong to their respective providers. Their licenses apply
separately from any license for this repository's code. Keep these notices and
the dataset providers' descriptions when redistributing the data.

The source records below identify **Creative Commons Attribution 4.0
International (CC BY 4.0)** for the supplied data releases. The license permits
sharing and adaptation subject to attribution and its other terms. See the
[license summary](https://creativecommons.org/licenses/by/4.0/) and
[legal text](https://creativecommons.org/licenses/by/4.0/legalcode).
The included NumPy file uses the California Housing arrays supplied by
scikit-learn. Preprocessing for the other datasets is implemented in
`experiments/real_world_datasets.py`. These changes do not imply endorsement
by the providers.
Source and license records were checked on September 30, 2026.

## California Housing

Original data attribution: R. Kelley Pace and Ronald Barry, *Sparse Spatial
Autoregressions*, Statistics & Probability Letters, 33(3), 291–297, 1997,
[DOI 10.1016/S0167-7152(96)00140-X](https://doi.org/10.1016/S0167-7152(96)00140-X).
The data were derived from the 1990 U.S. Census and distributed through StatLib.

The included snapshot was produced by scikit-learn's
`fetch_california_housing`. The
[scikit-learn dataset description](https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset)
records this provenance and the feature/label meanings. Its
[version 1.8.0 loader](https://github.com/scikit-learn/scikit-learn/blob/1.8.0/sklearn/datasets/_california_housing.py)
downloads `cal_housing.tgz`, Figshare file **5976036**.

That exact file belongs to Nelson Liu's 2016 release, *scikit-learn california
housing dataset cal_housing.tgz*, version 2,
[DOI 10.6084/m9.figshare.3829992.v2](https://doi.org/10.6084/m9.figshare.3829992.v2).
The [Figshare record](https://figshare.com/articles/dataset/cal_housing_tgz/3829992)
and its [public metadata](https://api.figshare.com/v2/articles/3829992) list the
file and CC BY 4.0 license. This is the data-release license; scikit-learn's BSD
software license is separate. The included `processed/california.npz` stores the
loader's eight features and scaled house-value label. The original Figshare
archive is retrieved by scikit-learn if the snapshot must be restored.

## UCI datasets

Each linked UCI source page states CC BY 4.0 and supplies the attribution below.
The five supplied ZIP archives are unchanged copies of the pinned UCI downloads.
The dataset loader lists the download URLs and applies the preprocessing used in the experiments.

| Included archive | Attribution and dataset DOI | UCI source and license record |
|---|---|---|
| `raw/concrete_strength.zip` | I-Cheng Yeh (1998), *Concrete Compressive Strength*. [10.24432/C5PK67](https://doi.org/10.24432/C5PK67) | [Dataset 165](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength) |
| `raw/appliances_energy.zip` | Luis Candanedo (2017), *Appliances Energy Prediction*. [10.24432/C5VC8G](https://doi.org/10.24432/C5VC8G) | [Dataset 374](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction) |
| `raw/seoul_bike.zip` | *Seoul Bike Sharing Demand* (2020), UCI Machine Learning Repository. [10.24432/C5F62R](https://doi.org/10.24432/C5F62R) | [Dataset 560](https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand) |
| `raw/parkinsons_telemonitoring.zip` | Athanasios Tsanas and Max Little (2009), *Parkinsons Telemonitoring*. [10.24432/C5ZS3N](https://doi.org/10.24432/C5ZS3N) | [Dataset 189](https://archive.ics.uci.edu/dataset/189/parkinsons+telemonitoring) |
| `raw/abalone.zip` | Warwick Nash, Tracy Sellers, Simon Talbot, Andrew Cawthorn, and Wes Ford (1994), *Abalone*. [10.24432/C55C7W](https://doi.org/10.24432/C55C7W) | [Dataset 1](https://archive.ics.uci.edu/dataset/1/abalone) |

The Parkinsons source also requests citation of Athanasios Tsanas, Max A.
Little, Patrick E. McSharry, and Lorraine O. Ramig, *Accurate Telemonitoring of
Parkinson's Disease Progression by Noninvasive Speech Tests*, IEEE Transactions
on Biomedical Engineering (2010). The original descriptions within the UCI
archives retain the providers' additional acknowledgments and references.
