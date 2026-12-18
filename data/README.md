# Dataset setup

Download the **Concrete Crack Segmentation Dataset** from [Mendeley Data, Version
1](https://data.mendeley.com/datasets/jwsn7tfbrp/1). The dataset page lists 458
high-resolution photos and corresponding binary alpha maps under the CC BY 4.0
licence. Verify the file count and licence when downloading, and cite Özgenel (2019)
in the project report.

Unpack the archive so it has this layout (raw data is excluded from Git):

```text
data/raw/images/<image-name>.jpg
data/raw/masks/<image-name>.jpg
```

Each image and mask must share the same filename stem. `src.data.list_pairs` matches
files by stem and supported image extension. Check that every image has exactly one
mask and that masks use white pixels for crack and black pixels for background before
running experiments. The loader thresholds masks at 127 and resizes them with nearest
neighbor interpolation.

The scripts expect image/mask pairs at these paths by default. To use a different
location, edit `images` and `masks` in `configs/baseline.json`; those paths may be
absolute or relative to the repository root.

## Dataset Ninja conversion

An alternative published representation is available from
[Dataset Ninja](https://github.com/dataset-ninja/concrete-crack-segmentation-dataset).
Download the Supervisely tar using the link in its DOWNLOAD.md, then run:

```text
python data/import_supervisely.py path/to/concrete-crack-segmentation-DatasetNinja.tar
```

The converter rasterizes the crack bitmaps at their original coordinates, then
stores grayscale images and binary masks at 512 × 512 in `data/raw`. Image
resizing uses area interpolation and mask resizing uses nearest-neighbour
interpolation. These are the prepared inputs used for the reported experiments.
The archive and prepared data remain outside Git. Credit Özgenel (2019),
DOI 10.17632/jwsn7tfbrp.1, and Dataset Ninja for the converted representation.
