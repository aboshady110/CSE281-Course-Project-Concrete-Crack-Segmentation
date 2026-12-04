# CSE281: Concrete Crack Segmentation

Classical image-processing pipelines for detecting cracks in concrete photos and
measuring the cracked-area ratio. The course specification excludes learned models.

Alamein International University, Faculty of Computer Science & Engineering

Course: CSE281 Digital Image Processing

## Team

| Student | Work package |
|---|---|
| Ahmed Abdelrahman | Tech lead, data, baselines and enhancement |
| Mohamed Tamer | Restoration and frequency processing |
| Yousef Walled | Segmentation |
| Omar Ashraf Elsaed | Morphology, measurement and evaluation |
| Mohamed Hosny | Dataset readiness and experiment reporting (assigned for remaining work) |

Mohamed Hosny's work package is assigned prospectively: verify dataset pairs, run the
full development studies, aggregate results and plots, and support the final failure
review. This assignment does not attribute the already implemented Milestone 3 code
to him.

## Problem and data

The user is a structural-inspection engineer. The input is an RGB concrete photo;
the current configuration converts it to 8-bit grayscale and resizes it to 512x512.
The output is a binary mask (1 = crack) and the fraction of pixels labeled as crack.
Missed cracks are more costly than false alarms, so mean IoU against pixel masks is
the primary segmentation metric. The data contains uneven lighting, texture, low
contrast and thin, broken crack traces.

The project uses Özgenel's Concrete Crack Segmentation Dataset: 458 high-resolution
photos with binary alpha maps, published on Mendeley Data under CC BY 4.0. Download
and unpack it following [data/README.md](data/README.md). Raw data is excluded from
Git. The expected layout is `data/raw/images/` and `data/raw/masks/`, with matching
file stems.

The split is fixed and seeded (seed 42): 321 development images and 137 test images
when all 458 pairs are present. Tune parameters on development only. Run the test
evaluation once after freezing the final configuration.

## Current milestones

| Milestone | Deliverable | State |
|---|---|---|
| 1 | Problem, data loading, split, controlled degradation and metrics | Implemented |
| 2 | Fixed threshold and Otsu-plus-opening baselines | Implemented |
| 3 | Enhancement, restoration, frequency, segmentation and morphology tools; Pipelines A/B/C; sweep and ablation runners | Code implemented; dataset studies pending |
| 4 | Frozen test evaluation, failure review, report and demo | Pending |

Milestone 3 report: [Markdown source](report/milestone3_report.md) and
[PDF](output/pdf/CSE281_Milestone_3_Report.pdf). Dataset-based measurements are
clearly marked pending until the dataset is installed.

The two baseline IoU values shown in earlier project notes (0.423 for fixed 127 and
0.056 for Otsu plus opening) have not been recomputed from this checkout because the
dataset is not included. Reproduce them with `experiments.run_baselines` before
comparing Milestone 3 results.

| Baseline | Method | Previously reported development mean IoU |
|---|---|---:|
| Trivial | Fixed threshold at 127 on raw grayscale | 0.423 |
| Simple | Otsu threshold followed by 3x3 opening | 0.056 |

These figures are inherited from the prior README, not results generated in this
checkout. The experiment script writes the reproducible measurements when the dataset
is installed.

## Pipeline stages

All images pass through `src.data.load_image` and masks through `load_mask`. Image
stages use `uint8` values in 0-255. Binary masks use `uint8` values in 0/1.

| Pipeline | Flow | Output between stages |
|---|---|---|
| A | contrast stretch -> gamma -> Otsu threshold | `uint8 0-255` -> `uint8 0-255` -> `uint8 0/1` |
| B | gamma -> Gaussian smoothing -> adaptive threshold | `uint8 0-255` at each image stage -> `uint8 0/1` mask |
| C | B -> closing -> hole fill -> small-object removal | `uint8 0/1` mask at each morphology stage |

`src.enhancement` and `src.segmentation` contain NumPy implementations for point
operations, histogram equalization, convolution, smoothing, gradients, LoG, Otsu,
adaptive thresholding and line/point detection. Existing `src.restoration`,
`src.frequency` and `src.morphology` modules provide the other course operations.
NumPy implementations are checked against OpenCV in `tests/` with hand-worked and
equivalence examples. Neighborhood operations document their border behavior.

Pipeline C's starting parameters are in [configs/pipeline_c.json](configs/pipeline_c.json).
They are a reproducible reference configuration, not a claim that tuning on the
development data has selected the best values.

## Setup

Use Python 3.11 as required by the course. From the repository root:

```text
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest tests
```

On macOS or Linux, activate with `source .venv/bin/activate` instead.

## Run

Run the fixed-threshold and Otsu baselines on the development split:

```text
python -m experiments.run_baselines --config configs/baseline.json
```

Run Pipeline A, B or C on one image (the default is C):

```text
python -m src.run_pipeline path/to/concrete.jpg --config configs/pipeline_c.json --output crack_mask.png --stages-dir stage_images
```

The command writes a binary PNG and prints the cracked-area ratio, total runtime and
per-stage timings. It writes intermediate images when `--stages-dir` is supplied.

Run development-set parameter sweeps, ablations and noise robustness experiments:

```text
python -m experiments.run_sweeps
python -m experiments.run_restoration_study
```

The sweep runner compares both baselines and all three pipelines, then tests smoothing
kernel sizes (3, 5, 7), Butterworth cutoffs (10, 20, 40), threshold methods, and
structuring-element sizes and shapes. It also logs enhancement, morphology, edge
detector and salt-and-pepper restoration ablations. The noise study evaluates the
final pipeline at three levels and three seeds for Gaussian, salt-and-pepper, speckle
and Poisson noise. Use `--max-images N` for a smoke run; omit it for the full
development set. Results are saved as CSV files and comparison plots under
`experiments/`. The baseline, sweep and aggregate restoration runs share
`experiments/log.csv`; per-image restoration measurements go to
`experiments/restoration_study.csv`.

After selecting and freezing the configuration on development data, evaluate once on
the held-out test split:

```text
python -m experiments.evaluate_test --config configs/baseline.json --pipeline-config configs/pipeline_c.json
```

This writes per-image IoU and area ratios, a summary, the 20 worst examples with
intermediate-stage panels, and a `failure_review.csv` template for manual failure
categories and proposed fixes. The test runner does not tune parameters.

## Repository map

```text
configs/                 baseline and final-pipeline JSON
data/README.md           dataset source and expected layout
experiments/             baseline, sweep, restoration and test-set runners
src/data.py              loading, split and seeded noise
src/enhancement.py       point operations, histogram and spatial filters
src/restoration.py       mean-type and order-statistic filters
src/frequency.py         DFT, spectrum and frequency filters
src/segmentation.py      gradients, LoG, thresholding, point/line masks, Hough linking
src/morphology.py        morphology, components, measurement and cleanup
src/pipeline.py          baselines and Pipelines A/B/C
src/evaluate.py          per-image metrics and failure ranking
src/run_pipeline.py      single-image command-line entry point
tests/                   hand-worked and library-equivalence checks
```

Restoration quality uses MSE and PSNR against the clean development image. Segmentation
uses per-image IoU, mean and standard deviation. No training curves are applicable:
the project is classical image processing, so the experiments report parameter curves
and restoration comparisons instead.

## Reference

Özgenel, Ç. F. (2019). *Concrete Crack Segmentation Dataset*. Mendeley Data, V1.
[https://doi.org/10.17632/jwsn7tfbrp.1](https://doi.org/10.17632/jwsn7tfbrp.1).
