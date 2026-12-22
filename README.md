# CSE281 — Concrete Crack Segmentation

Classical image processing for concrete crack masks and area measurements.
Alamein International University, Faculty of Computer Science & Engineering.

**Final report:** [CSE281 Final Report](report/CSE281_Final_Report.pdf)
 · [Presentation](report/CSE281_Final_Presentation.pptx) · [Demo video](report/CSE281_Demo.mp4)
**Frozen configuration:** [configs/final.json](configs/final.json)
**Evaluation:** [summary](experiments/results/final/summary.json) · [20 failure reviews](experiments/results/final/failure_review.csv)

## Results

The fixed seed (42) splits 458 image–mask pairs into 321 development and 137 test images. Parameters were selected using development data. The frozen configuration was evaluated on the held-out split.

| Method | Test mean IoU | Standard deviation |
|---|---:|---:|
| Fixed threshold | 0.3844 | 0.1635 |
| Otsu + opening | 0.0714 | 0.1346 |
| Final pipeline C | 0.4343 | 0.1204 |

The selected development IoU was 0.4209. Pipeline C combines Butterworth low-pass filtering, gamma correction, Gaussian smoothing, adaptive thresholding, closing, hole filling and small-component removal. Test processing averaged approximately 0.060 seconds per image, excluding loading and plotting. Results depend on the dataset and hardware.

## Setup

Use Python 3.11. From the repository root

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest tests -q
```

For macOS or Linux, activate with `source .venv/bin/activate`.

Download and prepare the dataset following [data/README.md](data/README.md). Raw images are excluded from Git.

## Demo

```powershell
python -m src.run_pipeline path/to/image.jpg --config configs/final.json --output crack_mask.png --stages-dir stage_images
```

The command saves a binary mask and intermediate images and prints area measurements and timings. The exported PNG uses 0 for background and 255 for crack pixels. Internal masks use 0/1.

For the local browser interface run `python -m app.demo` and open
http://127.0.0.1:8000. Choose a photograph to inspect the intermediate stages.
The interface accepts images up to 12 MB and processes them locally.
The captioned video is ready for the Canvas demo upload. During the discussion,
also run the CLI on an image supplied live by the examiner.

## Reproduction

```powershell
python -m experiments.analyze_images
python -m experiments.milestone4_study
python -m experiments.run_restoration_study --max-images 16 --log experiments/restoration_log.csv
python -m experiments.evaluate_test --pipeline-config configs/final.json --output-dir experiments/results/reproduced
```

The development study writes `configs/final.json` and the experiment log. Preserve the committed configuration before rerunning if you need an exact record. The restoration study uses 16 development images; the noise robustness study uses 32. Restoration results contain per-image MSE and PSNR. The recorded log includes both studies. The evaluation command refuses to overwrite an existing summary. Review the 20 lowest-IoU stage panels and complete the failure review when producing a new report.

The post-freeze sensitivity study compares changes on all 321 development
images. Its combined log is `experiments/milestone5_log.csv`. Removing gamma
improved development IoU in this study. The original frozen test results are
retained for traceability. A revised configuration needs fresh independent
validation.

```powershell
python -m experiments.final_ablation
python -m experiments.bonus_evidence
```

## Bonus evidence

GitHub Actions runs the unit tests on pushes and pull requests. The lossless
binary RLE codec is in `src/mask_rle.py`. The measured compression and
hole-filling speed comparison on 32 development masks are in
[bonus_summary.json](experiments/bonus_summary.json) and
[bonus_results.csv](experiments/bonus_results.csv). PNG was smaller than RLE
on this sample. Timings depend on the machine.

To regenerate the captioned demo after preparing the dataset

```powershell
python -m pip install -r app/requirements-video.txt
python -m app.build_demo_video
```

The presentation and discussion guide are in
[report/presentation_guide.md](report/presentation_guide.md).

To rebuild the PDF from the committed results

```powershell
python -m pip install -r report/requirements.txt
python report/build_report.py
```

## Team work packages

| Student | Responsibility |
|---|---|
| Ahmed Abdelrahman | Integration, data, baselines and enhancement |
| Mohamed Tamer | Restoration and frequency processing |
| Yousef Walled | Segmentation |
| Omar Ashraf Elsaed | Morphology, measurement and evaluation |
| Mohamed Hosny | Dataset readiness and experiment reporting |

The work packages follow the Milestone 3 allocation. Individual contributions should be verified against the commit history.

## Files

- `src/` contains image processing, measurement and the CLI.
- `configs/` contains baseline and frozen pipeline settings.
- `experiments/` contains study runners, logs, figures and test results.
- `report/` contains the final PDF, report builder and prior milestone report.
- `tests/` contains unit and backend-equivalence checks.

## Dataset reference

Özgenel, Ç. F. (2019). *Concrete Crack Segmentation Dataset*. Mendeley Data, V1. [DOI 10.17632/jwsn7tfbrp.1](https://doi.org/10.17632/jwsn7tfbrp.1). CC BY 4.0. See the data guide for conversion provenance.

This is an educational prototype. Structural safety decisions require qualified inspection and independent validation.

## Discussion study guide

The Arabic study guide is in [report/CSE281_Discussion_Study_Guide_AR.pdf](report/CSE281_Discussion_Study_Guide_AR.pdf).
It maps each speaker to slides, code, suggested English speech and likely questions.
The slide timing plan reserves 2 minutes 20 seconds for the live run.

To reproduce the development image diagnostics:

    python -m experiments.image_diagnostics

The generated residual and tile-mean ranges are descriptive proxies affected by texture and cracks.

## Interactive GUI and external validation

On Windows, double-click [Start_CSE281_GUI.cmd](Start_CSE281_GUI.cmd).
The local browser app runs all three pipelines and displays their times.
It includes lossless compression, a measured before/after benchmark, and
evaluation of new images with optional reference masks. See the
[demo quickstart](report/GUI_Demo_Quickstart.md) for the live demonstration sequence.

The benchmark compares a NumPy percentile and point-operation reference with
histogram and lookup-table processing in A, and NumPy thresholding and Python
hole filling with the OpenCV and SciPy paths in B and C. It checks exact mask
equality. Timings vary by image and machine. Run a recorded example with
`python -m experiments.benchmark_demo path/to/image.jpg`.

The separate CrackForest dataset contains 118 matched road images. With
the frozen configuration, mean IoU was A 0.0341, B 0.0384 and C 0.1785.
The lower scores indicate limited transfer to this dataset. The source is
[CrackForest](https://github.com/cuilimeng/CrackForest-dataset), available for
non-commercial research. The raw data is excluded from Git. See
[the quickstart](report/GUI_Demo_Quickstart.md) for preparation, citation,
annotation conversion and the earlier boundary-only comparison. Results are
in `experiments/results/external_crackforest/`.
