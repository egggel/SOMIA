"""Close short gaps between saved 3D somas in locally underfilled tissue."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, maximum_filter, minimum_filter

from simcalc_zebrafish_pipeline.generate_zenodo import read_reference


CROPS = ((64,407), (486,553), (200,208), (420,240))


def interpolate(stack, depths, depth):
    lower = int(np.clip(np.searchsorted(depths, depth) - 1, 0, len(depths) - 2))
    t = np.clip((depth-depths[lower])/(depths[lower+1]-depths[lower]), 0., 1.)
    return (1-t)*stack[lower] + t*stack[lower+1]


def pack(labels, allowed, pitch, *, max_reach=.73, between_somas=True):
    result = labels.copy()
    probe = max(1.0, max_reach)
    radius = np.ceil(probe/np.asarray(pitch)).astype(int)
    if between_somas:
        offsets = np.ogrid[tuple(slice(-r, r+1) for r in radius)]
        footprint = sum((offset*spacing)**2 for offset, spacing in zip(offsets, pitch)) <= probe**2
    sentinel = np.iinfo(labels.dtype).max
    side = 96
    margin = max(radius) + 3
    for y in range(0, labels.shape[1], side):
        for x in range(0, labels.shape[2], side):
            y1, x1 = min(y+side, labels.shape[1]), min(x+side, labels.shape[2])
            yp, xp = max(0,y-margin), max(0,x-margin)
            tile = np.s_[:, yp:y1+margin, xp:x1+margin]
            source = labels[tile]
            can_fill = allowed[tile] & (source == 0)
            if not can_fill.any():
                continue
            if between_somas:
                high = maximum_filter(source, footprint=footprint, mode='constant', cval=0)
                low = minimum_filter(np.where(source > 0, source, sentinel), footprint=footprint,
                                     mode='constant', cval=int(sentinel))
                can_fill &= (low < high)
                if not can_fill.any():
                    continue
            distance, indices = distance_transform_edt(source == 0, sampling=pitch, return_indices=True)
            nearest = source[tuple(indices)]
            can_fill &= (distance <= max_reach)
            grown = source.copy()
            for _ in range(int(np.ceil(max_reach / min(pitch)))):
                padded = np.pad(grown, 1)
                touches = (
                    (padded[:-2,1:-1,1:-1] == nearest) | (padded[2:,1:-1,1:-1] == nearest) |
                    (padded[1:-1,:-2,1:-1] == nearest) | (padded[1:-1,2:,1:-1] == nearest) |
                    (padded[1:-1,1:-1,:-2] == nearest) | (padded[1:-1,1:-1,2:] == nearest)
                )
                grown[can_fill & touches] = nearest[can_fill & touches]
            result[:, y:y1, x:x1] = grown[:, y-yp:y1-yp, x-xp:x1-xp]
    np.testing.assert_array_equal(result[labels > 0], labels[labels > 0])
    assert not np.any((result != labels) & ~allowed)
    return result


def run(backup, output):
    meta = json.loads((backup/'source/summary.json').read_text())
    _, reference, pixel, step, _, _ = read_reference(Path(meta['reference']))
    with np.load(backup/'scene/corridor.npz') as data:
        depths = data['native_z_positions_um']
        walls = data['native_signed_distance_px']
    density = np.stack([gaussian_filter((a > 0).astype(np.float32), 24.) for a in reference])
    output.mkdir(parents=True, exist_ok=False)
    report = {}
    for depth, filename in ((15, 'scene/slab.npz'), (25, 'z25/slab.npz')):
        with np.load(backup/filename) as slab:
            labels = slab['labels']
            z = slab['z_positions_um']
        k, = np.flatnonzero(z == depth)
        native = int(round(depth/step-.5))
        current = gaussian_filter((labels[k] > 0).astype(np.float32), 24.)
        # Use the focal-plane deficit throughout the small slab to avoid
        # switching the packing rules abruptly as the surface crosses a plane.
        deficit = density[native] - current
        wall = np.stack([interpolate(walls, depths, value) for value in z])
        allowed = (wall > 1.) & (density[native] > .64) & (deficit > .05)
        result = pack(labels, allowed, (float(z[1]-z[0]), *pixel))
        assert not result[wall <= 0.].any()
        np.savez_compressed(output/f'slab_z{depth}.npz', labels=result, z_positions_um=z,
                            pixel_yx_um=pixel)
        values = []
        for y, x in CROPS:
            crop = np.s_[y:y+128,x:x+128]
            values.append(dict(yx=[y, x], occupied_pct=[
                round(float(100*(a[crop]>0).mean()), 1)
                for a in (reference[native], labels[k], result[k])]))
        report[str(depth)] = dict(crops=values, added_voxels=int(np.count_nonzero(result != labels)),
                                  focal_ids=[int(np.count_nonzero(np.unique(a))) for a in (labels[k], result[k])],
                                  corridor_voxels=int(np.count_nonzero(result[wall <= 0.])))
        print(depth, report[str(depth)], flush=True)
    (output/'packing.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backup', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    run(args.backup, args.output)
