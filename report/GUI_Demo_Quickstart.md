# Interactive discussion demo

On Windows, double-click `Start_CSE281_GUI.cmd` in the project root.
The launcher creates a local environment if needed, installs the pinned
dependencies and opens http://127.0.0.1:8000. Keep the terminal open. Stop the
server with Ctrl+C. You can also use `python -m app.demo --open` in an
activated environment.

## Demonstration sequence

1. Choose an unseen image and press **Process image**. The cards show A, B and C
   processing times and marked-pixel fractions. Inspect the intermediate
   stages and final mask below.
2. Press **Compress losslessly**. Compare original bytes with zlib, original
   decoded pixels with PNG, and the binary mask with RLE. Each result is decoded
   and checked. Download buttons save the encoded files. A compressed image can
   be larger than the original file. PNG preserves decoded pixels, while zlib
   preserves the original file bytes, including metadata. The RLE format is
   specific to the binary mask.
3. Press **Optimize performance**. The workspace switches from the reference implementation to the optimized implementation after verifying identical masks. Use **Reset to reference** to repeat the demonstration. The page shows median times over three
   complete runs per pipeline. A compares NumPy percentiles with a 256-bin
   histogram. B and C compare NumPy neighbourhood sums and Python flood filling
   with OpenCV for large local windows and SciPy for hole filling.
   The comparison checks exact mask equality. Loading and display are excluded.
   Speed depends on the image and machine.
4. Press **Evaluate local CrackForest dataset** for a separate, prepared dataset,
   or select your own images and matching reference masks. Export the per-image
   CSV. Without references, the page reports timings and leaves IoU blank.

## External dataset

The local copy contains 118 matched CrackForest road images and references.
The dataset is available for non-commercial research use from the
[authors' repository](https://github.com/cuilimeng/CrackForest-dataset).
See its README for citation and terms. The raw images are excluded from Git.

Download the repository ZIP, then run from the project root:

```powershell
python -m experiments.prepare_crackforest path/to/CrackForest-source.zip
python -m experiments.evaluate_external
```

The converter uses `groundTruth.Segmentation != 1` for filled crack regions
and writes binary PNG references. The original `Boundaries` field outlines
the regions. To reproduce that alternate boundary-only comparison, use
`--reference boundaries` with both preparation and evaluation commands.
The first exploratory run used outlines, which
were visually checked against the annotations. The main evaluation uses filled
regions to match the project's region-mask task. No pipeline settings were
changed using this dataset.

The recorded region results are in
`experiments/results/external_crackforest/summary.json` and
`per_image.csv`. The boundary-only exploratory results are kept separately in
`external_crackforest_boundaries`. Results across datasets have different
annotation and surface characteristics, so interpret them with care.

Citation: Shi, Y., Cui, L., Qi, Z., Meng, F. and Chen, Z. (2016).
Automatic Road Crack Detection Using Random Structured Forests.
IEEE Transactions on Intelligent Transportation Systems.
