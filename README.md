# EVG: Exposure-Visibility Geometry

EVG estimates exposure-related quadratic information in DNA methylation,
its projection onto clock portfolios, and the slope bias introduced by
missing-probe reconstruction. It also provides family random-intercept models
for exposure-by-age trajectories.

Version 1.0.1 requires Python 3.10 or later. The core depends on NumPy and SciPy.

## Installation

```bash
git clone https://github.com/hyu020/EVG.git
cd EVG
git checkout v1.0.1
pip install ".[analysis]"
python examples/quickstart_synthetic.py
```

Private repositories require an authorized GitHub account. From a source archive,
run the pip command in the extracted project directory. For editable development,
use `pip install -e ".[analysis]"`.

## Analysis modules

- `core`: covariate residualization, reusable family folds, factor covariance
  metrics, cross-fitted quadratic energy, clock projection, enrichment, alignment
  and Wald-ellipsoid geometry.
- `subspace`: score-space portfolio energy, full-covariance LOCO projections,
  family-clustered CR1 or independent-sample HC3 covariance, and candidate-locus
  decomposition.
- `reconstruction`: conditional-mean slope bias, Schur information loss and its
  Cauchy–Schwarz envelope for complete linear weights.
- `longitudinal`: Gaussian family random-intercept ML/REML models for linear
  interactions and exponential trajectories.
- `io`: validated loading of MethylOmni CSV bundles.

Fit covariance metrics on independent reference data. Cross-fitted energies can
be negative; this reflects estimation uncertainty. Normalized ratios retain a
`point_ratio` but report an interval only when bootstrap denominator uncertainty
supports it. LOCO intervals describe held-out projections, not simultaneous
bounds on every clock combination. See [methods and assumptions](docs/methods_and_assumptions.md).

## MethylOmni and DEVCLOCK

[MethylOmni](https://github.com/hyu020/MethylOmni) 0.4.1 exports native score tables
or complete linear-clock inputs. Named exposure and family vectors are matched
by sample ID. Absent required probes remain NaN columns with their weights and
missingness masks. [DEVCLOCK](https://github.com/hyu020/DEVCLOCK) supplies scoring,
uncertainty calibration and related inference.

```python
from evg import read_methylomni_bundle
bundle = read_methylomni_bundle("evg_inputs")
scores = bundle["scores"]          # samples x native clock outputs
exposure = bundle["exposure"]      # in the same sample order
```

Native outputs may include inverse links or CABRP reconstruction. They need not
equal `B @ W + intercept`; consult `clock_metadata`. Nonlinear clocks use the
scores-only path. The exported probe basis is the union of requested linear
clock probes, not the whole epigenome.

## Examples and documentation

- [User guide](docs/EVG_User_Guide.md)
- [Methods and assumptions](docs/methods_and_assumptions.md)
- [R Markdown guide](vignettes/EVG.Rmd)
- [Executed notebook](notebooks/EVG_Workflow_Tutorial.ipynb)
- [MethylOmni export example](examples/methylomni_bridge_example.R)
- [Monte Carlo benchmark](examples/benchmark_calibration.py)

```bash
python -m unittest discover -s tests -v
conda env create -f environment.yml
docker build -t evg:1.0.1 .
docker run --rm evg:1.0.1
```

See [CITATION.cff](CITATION.cff) for citation metadata and [LICENSE](LICENSE) for
the MIT license. Classical regression, matrix identities and meta-analysis are
the foundations; EVG combines them for exposure visibility and reconstruction
analysis. Synthetic examples do not establish biomedical effects.
