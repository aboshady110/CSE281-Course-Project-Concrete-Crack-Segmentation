# Final discussion guide

The 16-slide deck contains three slides per assigned work package and a cover.
Speaker notes include prompts and evidence locations. The plan below reserves
two minutes and twenty seconds for a live run within the ten-minute pitch.

| Time | Speaker | Slides |
|---|---|---|
| 0:00-0:20 | Ahmed Abdelrahman | 1: introduce the project |
| 0:20-2:00 | Ahmed Abdelrahman | 2-4: problem, integration, CLI output |
| 2:00-3:25 | Mohamed Tamer | 5-7: restoration, Butterworth filter, spectrum |
| 3:25-4:50 | Yousef Walled | 8-10: thresholds, implementation, edges |
| 4:50-6:15 | Omar Ashraf Elsaed | 11-13: morphology, IoU, failure analysis |
| 6:15-7:40 | Mohamed Hosny | 14-16: split, experiment log, results |
| 7:40-10:00 | Ahmed Abdelrahman | Live run on the examiner's image |

Run from the repository root with the image supplied during the discussion.

    python -m src.run_pipeline image.jpg --config configs/final.json --output mask.png --stages-dir stages

Open the input, threshold mask and final mask. Explain area ratio and component
count, then show the recorded failure case in slide 13 if needed.

## Speaking prompts

- **Ahmed:** Explain the inspection problem, how the stages connect and what
  the CLI measures. Slide 4 shows selected fields from a real development run.
- **Mohamed Tamer:** Explain salt-and-pepper noise, median filtering, the
  Butterworth response and the trade-off between texture and thin cracks.
  The PSNR example uses development image 402 and a fixed noise seed.
- **Yousef:** Explain global, Otsu and adaptive thresholds. Point to the
  local comparison in the code and explain why edges can also detect texture.
- **Omar:** Explain closing, filling and small-object removal. Work through
  the IoU example and use case 297 to discuss a missed crack.
- **Mohamed Hosny:** Explain filename pairing, the seeded split, experiment
  fields and held-out results. The post-freeze gamma sensitivity result needs
  fresh independent validation before changing the frozen pipeline.

Every member should review the code and confirm that their spoken account
reflects their actual contribution. All members should be ready to explain
the full pipeline during individual questions.

## Rebuilding the visuals

The PNGs in `report/presentation_assets/` use source excerpts and outputs from
the frozen pipeline. On Windows, with the dataset and Python dependencies
prepared, run `python report/build_presentation_assets.py` from the project
root. The slide builder is `report/build_slides.mjs` and uses
`@oai/artifact-tool` when available in the Node environment.

## Interactive demo

Open `Start_CSE281_GUI.cmd` from the project root. In the browser, process
the examiner's image, press **Compress losslessly**, then **Run performance
benchmark**. The page reports the reference and optimized times and verifies
mask equality. Press **Evaluate local CrackForest dataset** for the separate
118-image evaluation. The recorded mean IoU for C was 0.1785. Discuss the
domain and annotation differences. Export the CSV if requested.

The full sequence is in [GUI_Demo_Quickstart.md](GUI_Demo_Quickstart.md).
