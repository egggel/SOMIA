"""Suggest spatially distributed center-annotation windows inside tissue."""
import numpy as np

from .annotate_regions import compute_mask
from training.plane20.fit_median import tissue_support


def suggest_center_crops(image, regions, *, count=12, size=64):
    size = min(size, *image.shape)
    exclusion = compute_mask(image.astype(np.float32), regions)
    _, _, _, support = tissue_support(image, exclusion)
    candidates = []
    height, width = image.shape
    for y in np.unique(np.r_[np.arange(0, height-size+1, max(1, size//2)), height-size]):
        for x in np.unique(np.r_[np.arange(0, width-size+1, max(1, size//2)), width-size]):
            if support[y:y+size, x:x+size].mean() >= .65:
                candidates.append((int(x), int(y)))
    # All eligible tissue windows have equal priority, regardless of brightness.
    result = []
    for index in np.random.default_rng(42).permutation(len(candidates)):
        x, y = candidates[index]
        if any(abs(x-crop['x']) < size and abs(y-crop['y']) < size for crop in result):
            continue
        result.append(dict(x=x, y=y, width=size, height=size, points=[], reviewed=False))
        if len(result) == count:
            break
    return sorted(result, key=lambda crop: (crop['x'], crop['y']))
