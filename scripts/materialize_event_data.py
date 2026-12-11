"""Reconstruct the original GTR directory layout from deduplicated images."""
import argparse
import json
import os
import shutil
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
a = p.parse_args()
root = a.root.resolve()
rows = json.loads((root / 'data/gtr_image_splits.json').read_text())
for row in rows:
    pool = 'test' if row['split'] == 'test' else 'train'
    dst = root / 'event_data' / pool / row['layout_path']
    src = root / row['image_path']
    if not src.is_file():
        raise FileNotFoundError(f'Extract the image archive first: {src}')
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        try:
            os.link(src, dst)
        except OSError:
            shutil.copyfile(src, dst)
    bbox = dst.parent.parent / 'bbox' / (dst.stem + '.txt')
    bbox.parent.mkdir(exist_ok=True)
    shutil.copyfile(root / row['bbox_path'], bbox)
print(f'Reconstructed {len(rows)} annotated image entries in {root / "event_data"}')
print('train/ is the 1,235-image development pool. The trainer splits it into train/validation using seed 42.')
