# Concrete Crack Segmentation

## CSE281 Digital Image Processing - Milestone 3 Report

Alamein International University, Faculty of Computer Science & Engineering

4 December 2026

GitHub repository: <https://github.com/aboshady110/CSE281-Course-Project-Concrete-Crack-Segmentation>

## 1. Team and work allocation

| Student | GitHub | Work package |
|---|---|---|
| Ahmed Abdelrahman | `aboshady110` | Pipeline integration, enhancement, baselines and experiment runners |
| Mohamed Tamer | `timz-ta1` | Restoration filters and frequency-domain experiments |
| Yousef Walled | `Yousef7` | Thresholding, gradient and edge segmentation methods |
| Omar Ashraf Elsaed | `OmarElMasry003` | Morphology, component measurement and failure evaluation |
| Mohamed Hosny | `mhmedhsny999-blip` | Dataset readiness, reproducible experiment runs and results reporting; assigned from this report onward |

Mohamed Hosny's assignment is prospective. It does not claim authorship of the code
already implemented for Milestone 3.

## 2. Problem and dataset

The project takes a concrete-surface photograph and produces a binary crack mask and
the cracked-area ratio. Images are converted to 8-bit grayscale and resized to
512 x 512 pixels. Masks use 0 for background and 1 for crack. Intersection over Union
(IoU) is the primary segmentation metric because the crack pixels occupy a small part
of each image and missed cracks matter more than overall pixel accuracy suggests.

The project uses Özgenel's Concrete Crack Segmentation Dataset: 458 high-resolution
photographs with corresponding binary masks. The fixed split uses seed 42 and a 70/30
ratio, giving 321 development pairs and 137 held-out test pairs when the full dataset
is present. Parameters are selected on development data; the test split is reserved
for a single final evaluation after the pipeline is frozen. The dataset is not present
in this checkout, so Milestone 3 dataset measurements are pending.

## 3. Milestone 3 implementation

The project remains within the course's classical image-processing scope. It does not
train a neural network or use learned weights.

| Pipeline | Processing flow | Reference parameters |
|---|---|---|
| A | Percentile contrast stretch -> gamma transform -> Otsu threshold | 2nd/98th percentiles; gamma 1.15 |
| B | Gamma transform -> Gaussian smoothing -> adaptive Gaussian threshold | gamma 1.15; 3 x 3, sigma 0.8; block 15, offset 4 |
| C | Pipeline B -> elliptical closing -> hole filling -> small-component removal | 3 x 3 ellipse; fill holes; remove components smaller than 4 pixels |

Pipeline C is the reproducible starting configuration in `configs/pipeline_c.json`.
These values have not been selected by full-dataset tuning and should not be described
as an experimentally optimal configuration.

The NumPy modules add point transforms, histogram equalization, convolution, mean,
Gaussian and median filters, sharpening, Sobel/Prewitt/Roberts gradients, Laplacian
and LoG edges, global/Otsu/adaptive thresholding, and line/point detection. Existing
restoration, frequency and morphology modules provide the remaining course operations.
The command-line runner exports a binary mask, cracked-area ratio, component measures,
and per-stage timings for an individual image.

## 4. Evaluation plan and metrics

The development experiments compare the two Milestone 2 baselines with Pipelines A,
B and C. One-factor sweeps cover Gaussian kernel sizes 3, 5 and 7; Butterworth low-pass
cutoffs 10, 20 and 40 (order 2); global, Otsu and adaptive Gaussian thresholding; and
rectangular/elliptical morphology elements of sizes 3, 5 and 7. Ablations compare gamma
on/off, morphology on/off, morphology operation order, and Sobel versus LoG edges.

Noise studies use Gaussian, salt-and-pepper, speckle and Poisson noise at levels 0.05,
0.10 and 0.15. The final-pipeline robustness sweep uses three seeds per condition.
Restoration filters are compared against clean development images using MSE, PSNR and
processing time. Segmentation runs report mean and standard deviation of per-image IoU,
cracked-area ratios, component counts and runtime. No training curves apply to this
classical pipeline; parameter-sweep and restoration plots are the relevant curves.

| Result | Development mean IoU | Status |
|---|---:|---|
| Fixed threshold at 127 (Milestone 2) | 0.4229 | Reported in the prior Milestone 1/2 report; not recomputed here |
| Otsu + 3 x 3 opening (Milestone 2) | 0.0563 | Reported in the prior Milestone 1/2 report; not recomputed here |
| Pipeline A | Pending | Dataset-based evaluation not run |
| Pipeline B | Pending | Dataset-based evaluation not run |
| Pipeline C | Pending | Dataset-based evaluation not run |

The baseline values are historical reference results, not a direct comparison against
Milestone 3. No Milestone 3 IoU, MSE, PSNR or dataset-level runtime is claimed in this
report because the image/mask dataset is absent from `data/raw/`.

## 5. Verification and limitations

The current implementation passes 34 unit tests. The tests include hand-worked cases,
comparisons with OpenCV for selected operations, binary-output checks and end-to-end
checks for Pipelines A, B and C. This verifies the implemented functions on test inputs;
it does not establish performance on the concrete-crack dataset.

The full development sweeps, noise studies and held-out evaluation still need the
dataset. Once run, the experiment scripts write the aggregate log and restoration
measurements under `experiments/`. The frozen test evaluator writes per-image metrics,
a summary, the worst cases, a manual failure-review sheet and side-by-side failure
panels. It refuses to overwrite an existing final summary to reduce accidental reuse
of the held-out set.

## 6. Work from this point

| Owner | Next deliverable |
|---|---|
| Mohamed Hosny | Verify the 458 image/mask pairs and matching stems; run the full development baselines, sweeps and restoration studies; compile IoU/MSE/PSNR/runtime tables and plots; help classify failure cases |
| Ahmed Abdelrahman | Review the experiment log, select and freeze the final Pipeline C parameters using development data, and integrate the final report |
| Mohamed Tamer | Review restoration and frequency ablations and summarize their effect on image quality and segmentation |
| Yousef Walled | Review threshold and edge-method comparisons and document missed-crack/false-alarm patterns |
| Omar Ashraf Elsaed | Review morphology and component measurements; coordinate the one-time held-out evaluation and failure-review sheet after configuration freeze |

### Generated evaluation artifacts

After the dataset is installed, the expected outputs include `experiments/log.csv`,
`experiments/restoration_study.csv`, `experiments/restoration_psnr.png`,
`experiments/enhancement_histograms.png`, and the frozen evaluation outputs in
`experiments/results/final/` (`summary.json`, `per_image.csv`, `worst_images.csv`,
`failure_review.csv`, `iou_distribution.png` and failure-case panels). These outputs
have not been generated from the missing dataset.

## 7. References

Özgenel, Ç. F. (2019). *Concrete Crack Segmentation Dataset*. Mendeley Data, Version 1.
<https://doi.org/10.17632/jwsn7tfbrp.1>

*CSE281 Course Project Specification*, and *CSE281 Milestone 1 and 2 Report* (27
November 2026), supplied with the project.

