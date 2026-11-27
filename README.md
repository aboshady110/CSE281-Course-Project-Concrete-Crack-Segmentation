# CSE281 Course Project: Concrete Crack Segmentation

**Classical image processing pipeline that finds cracks in concrete photos and measures
the cracked area. No machine learning.**

Alamein International University, Faculty of Computer Science & Engineering
Course: **CSE281 Digital Image Processing**

## Team

| Student | Role (work package) |
|---|---|
| Ahmed Abdelrahman | Tech Lead, Data & Baseline and Enhancement Engineer: problem formulation, repo, data loading, split, metrics, baselines, histograms, point transformations, equalization, smoothing and sharpening, final pipeline selection |
| Mohamed Tamer | Restoration & Frequency Engineer: noise models, restoration filters, DFT and frequency-domain filters |
| Yousef Walled | Segmentation Engineer: edge, point and line detection, thresholding, Hough transform |
| Omar Ashraf Elsaed | Morphology & Evaluation Engineer: morphology, measurement, test-set evaluation, failure analysis, demo |

Roles follow the course specification. With four members, the Tech Lead, Data and Enhancement roles are combined.

## The task

**User:** a structural-inspection engineer who photographs concrete surfaces.

**Input:** one RGB photo of a concrete surface (loaded as 8-bit grayscale, resized to 512x512).

**Output:** a binary crack mask (1 = crack) and the cracked-area ratio
(cracked pixels / total pixels).

**Cost of errors:** a missed crack (false negative) is the costly error, because an
unreported crack stays unrepaired. A false alarm only causes an extra manual check.

**Primary metric:** IoU = |A ∩ B| / |A ∪ B| against the ground-truth mask. Cracks cover only
about 1% of each image, so plain pixel accuracy would be about 99% for an empty mask. IoU
ignores the large background and penalises both missed and spurious crack pixels.

**Why it is hard:** uneven lighting, low contrast, textured concrete that looks like noise,
very thin cracks, and cracks that break into pieces after thresholding.

## Dataset

| | |
|---|---|
| Name | Concrete Crack Segmentation Dataset |
| Author | Çağlar Fırat Özgenel (Middle East Technical University) |
| Source | [Mendeley Data, doi:10.17632/jwsn7tfbrp.1](https://data.mendeley.com/datasets/jwsn7tfbrp/1) |
| Licence | CC BY 4.0 (academic use allowed, cite the author) |
| Size | 458 photos, each with a black-and-white crack mask (916 files, 746 MB archive) |
| Photo size | 3264 x 2448 pixels, colour JPEG |
| Ground truth | Pixel-level binary mask for every photo, same file name as the photo |

**Split:** fixed, seeded 70/30 split (seed 42): **321 development** images and
**137 test** images. All tuning uses the development set only. The test set is used once,
at the end.

The raw data is not stored in git (too large). Download instructions are in
[`data/README.md`](data/README.md). Four small examples are in `data/samples/`.

## Baselines (Milestone 2)

Mean IoU over the 321 development images:

| Baseline | Method | Dev mean IoU |
|---|---|---|
| Trivial | Fixed threshold at 127 on raw grayscale | **0.423** |
| Simple | Otsu threshold, then one 3x3 opening | **0.056** |

![Baseline examples](docs/baseline_examples.png)

**Finding:** the simple baseline is worse than the trivial one. Cracks cover only about
0.5 to 1.5% of each photo, but Otsu picks a threshold (about 140 to 185) that splits the
whole concrete surface into two halves and marks 40 to 60% of the pixels as crack. One
global threshold cannot isolate thin cracks on an unevenly lit, textured surface. This
motivates local contrast correction and adaptive thresholding in the pipelines below.

## Planned pipelines

| Pipeline | Stages |
|---|---|
| A | Spatial enhancement (contrast stretching, gamma), then global or Otsu threshold |
| B | A plus smoothing, and adaptive thresholding or edge-based segmentation |
| C | B plus tuned morphology (opening, closing), hole filling, small-object removal, and area measurement |

Every pipeline is reported as an improvement over the two baselines above.

## Progress

| Milestone | Content | State |
|---|---|---|
| 1 | Topic, dataset check, metric, repo, data and metrics code | Done |
| 2 | Dev/test split, baselines, experiment log | Done |
| 3 | Pipelines A, B, C, NumPy implementations, ablations | Not started |
| 4 | Test-set evaluation, failure analysis, report, demo | Not started |

Write-ups: [`milestone1.md`](milestones/ahmed_abdelrahman/milestone1.md),
[`milestone2.md`](milestones/ahmed_abdelrahman/milestone2.md).

## Setup and run

Requires Python 3.11.

```
pip install -r requirements.txt
```

Run the metric tests:

```
python -m pytest tests
```

Evaluate both baselines on the development set (appends to `experiments/log.csv`):

```
python -m experiments.run_baselines --config configs/baseline.json
```

Regenerate the example figure and sample images:

```
python -m experiments.make_samples
```

All random seeds are fixed in `configs/baseline.json`.

## Repository layout

```
src/data.py          loading, seeded dev/test split, controlled noise (4 types)
src/metrics.py       MSE, PSNR, IoU, count error (tested by hand in tests/)
src/baselines.py     trivial and simple baselines, Otsu in NumPy
experiments/         run scripts and the experiment log (log.csv)
configs/             one config file per configuration
data/                download instructions and small samples
docs/                figures used in this README
milestones/          milestone write-ups
tests/               unit tests with hand-worked examples
```

## Reference

Özgenel, Ç. F. (2019). *Concrete Crack Segmentation Dataset*. Mendeley Data, V1.
https://doi.org/10.17632/jwsn7tfbrp.1
