# Fuzzy C-Means Clustering

A dependency-free unsupervised-learning mini-project implementing fuzzy c-means clustering. Instead of assigning each observation to exactly one cluster, it estimates a membership degree for every cluster and exposes ambiguity at cluster boundaries.

## Overview

Hard clustering forces a single label even when an observation lies between groups. Fuzzy c-means minimizes a weighted distance objective by alternating between soft memberships and membership-weighted cluster centers.

## Problem statement

Group numeric observations while preserving how strongly each observation belongs to every cluster.

## Features

- Soft membership probabilities for every point.
- Configurable cluster count and fuzziness exponent.
- Deterministic membership initialization.
- Membership-weighted centers and new-point prediction.
- CSV input, CLI output, sample data, and unit tests.
- Standard library only.

## Technology stack

- Python 3.10+
- Unsupervised machine learning
- Fuzzy c-means optimization
- Euclidean distance and soft assignments
- Python `math`, `csv`, and `argparse`

## Installation

```bash
git clone https://github.com/mohan843/fuzzy-c-means-clustering.git
cd fuzzy-c-means-clustering
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

No third-party dependencies are required.

## Input format

The CSV must contain an `id` column and numeric `x` and `y` columns:

```csv
id,x,y
A1,0.0,0.1
A2,0.2,-0.1
```

## Execution

```bash
python fuzzy_cmeans.py data/points.csv --clusters 3 --fuzziness 2.0
```

## Sample output

```text
Points: 9 | clusters: 3 | fuzziness: 2.0
  A1: label=2, membership=[0.0, 0.0, 1.0]
  A2: label=2, membership=[0.001, 0.001, 0.998]
  A3: label=2, membership=[0.001, 0.0, 0.999]
```

Cluster labels and exact membership values depend on input order and parameters.

## Testing

```bash
python -m unittest discover -s tests -v
```

## How it works

The algorithm initializes a membership matrix. It computes each center as a weighted average using membership raised to the fuzziness exponent. It then updates each membership inversely to the relative distance from the centers. Iteration stops when the largest membership change is below the tolerance.

## Limitations and responsible use

Fuzzy c-means depends on feature scaling, initial memberships, cluster count, and fuzziness. Membership values describe geometric fit rather than calibrated probabilities. Validate cluster stability and domain meaning before using memberships in decisions.

## Future improvements

- Add feature standardization and arbitrary-dimensional CSV input.
- Support multiple restarts and objective-value tracking.
- Add fuzzy validity indices and convergence plots.
- Implement noise-aware fuzzy clustering.
- Compare soft memberships with Gaussian mixture posterior probabilities.
