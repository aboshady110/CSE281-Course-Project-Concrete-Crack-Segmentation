"""Measure lossless RLE and morphology speed on development data only."""
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

from src.data import list_pairs, load_image, split_dev_test
from src.mask_rle import decode, encode
from src.morphology import fill_holes, fill_holes_reference
from src.pipeline import pipeline_c


def main():
    """Write per-image compression and timing evidence for 32 development images."""
    cfg = json.loads(Path('configs/baseline.json').read_text())
    final = json.loads(Path('configs/final.json').read_text())
    pairs = list_pairs(cfg['images'], cfg['masks'])
    dev, _ = split_dev_test(pairs, cfg['test_fraction'], cfg['seed'])
    rows = []
    for image_path, _ in dev[:32]:
        img = load_image(image_path, size=tuple(final['image_size']))
        result = pipeline_c(img, final['parameters'])
        mask = result['mask']
        encoded = encode(mask)
        assert np.array_equal(decode(encoded), mask)
        ok, png = cv2.imencode('.png', mask * 255)
        if not ok:
            raise RuntimeError('PNG encoding failed')
        start = time.perf_counter()
        reference = fill_holes_reference(result['stages']['closed'])
        reference_seconds = time.perf_counter() - start
        start = time.perf_counter()
        fast = fill_holes(result['stages']['closed'])
        fast_seconds = time.perf_counter() - start
        assert np.array_equal(reference, fast)
        rows.append({
            'image': Path(image_path).stem, 'raw_uint8_bytes': mask.nbytes,
            'packed_bits_bytes': np.packbits(mask).nbytes,
            'rle_bytes': len(encoded), 'png_bytes': png.nbytes,
            'reference_fill_seconds': reference_seconds, 'scipy_fill_seconds': fast_seconds
        })
    out = Path('experiments/bonus_results.csv')
    with out.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    totals = {key: sum(row[key] for row in rows) for key in rows[0] if key != 'image'}
    totals['images'] = len(rows)
    totals['raw_to_rle_ratio'] = totals['raw_uint8_bytes'] / totals['rle_bytes']
    totals['packed_to_rle_ratio'] = totals['packed_bits_bytes'] / totals['rle_bytes']
    totals['fill_speedup'] = totals['reference_fill_seconds'] / totals['scipy_fill_seconds']
    Path('experiments/bonus_summary.json').write_text(json.dumps(totals, indent=2) + '\n')
    print(json.dumps(totals, indent=2))


if __name__ == '__main__':
    main()
