# Final discussion guide

The presentation is designed for ten minutes. Practice the transitions and
leave time for a live run on an image supplied during the discussion.

| Time | Speaker | Slides and focus |
|---|---|---|
| 0:00–1:20 | Ahmed Abdelrahman | 1–2: problem, outputs, split and error costs |
| 1:20–2:35 | Mohamed Hosny | 3: dataset readiness and image analysis |
| 2:35–3:40 | Mohamed Tamer | 4: frequency filtering, gamma and smoothing |
| 3:40–4:45 | Yousef Walled | 4: local thresholding and segmentation choices |
| 4:45–5:45 | Mohamed Hosny | 5: development comparisons and experiment records |
| 5:45–7:10 | Omar Ashraf Elsaed | 6–7: IoU, morphology, failures and proposed fixes |
| 7:10–8:00 | Ahmed Abdelrahman | 8: compression, speed and CI evidence |
| 8:00–9:40 | Ahmed Abdelrahman | 9: run the examiner's image and inspect stages |
| 9:40–10:00 | Team | 10: work packages and close |

## Live run

From the repository root, use the image path supplied by the examiner.

    python -m src.run_pipeline image.jpg --config configs/final.json --output mask.png --stages-dir stages

Open the input, threshold mask and final mask. Explain the printed area ratio
and component count. If the image is difficult, identify the missed or
spurious regions and explain which stage could cause them. The recorded
failure panel is in `experiments/results/final/failure_cases/297.png`.

The local interface is available with `python -m app.demo`. The captioned
video in `report/CSE281_Demo.mp4` is ready for the Canvas upload.

## Defense preparation

- **Ahmed:** Why use IoU? It penalizes both missing and extra crack pixels.
  For A={1,2,3} and B={2,3,4}, intersection is 2 and union is 4, giving 0.5.
  Explain the seeded split and the two baselines.
- **Mohamed Tamer:** Explain the centered DFT and
  H(u,v)=1/[1+(D/D0)^(2n)]. At D=D0 the response is 0.5.
  Explain the trade-off between suppressing texture and losing thin cracks.
- **Yousef:** Explain why a local threshold can handle uneven illumination.
  Compare global, Otsu, mean and Gaussian thresholds and identify the
  threshold block size and offset in the frozen configuration.
- **Omar:** Explain closing as dilation followed by erosion, four-connected
  hole filling, eight-connected components and small-object removal.
  Show the failure review and explain the difference between area and count.
- **Mohamed Hosny:** Explain how image and mask stems are paired, why masks
  use nearest-neighbor resizing, and how the fixed seed makes the split
  repeatable. Explain the three noise levels and three seeds.

Everyone should be able to describe pipelines A, B and C, the held-out
results, the post-freeze sensitivity finding and the limitations. Review
the actual commits and your work package before the discussion.
