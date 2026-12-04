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
