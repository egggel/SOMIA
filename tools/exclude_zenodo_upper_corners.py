"""Restrict a rendered Zenodo slab to the central tissue in the upper field."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, gaussian_filter1d, label
import tifffile

from simcalc_zebrafish_pipeline.generate_volume import write_ome
from simcalc_zebrafish_pipeline.generate_zenodo import read_reference
from simcalc_zebrafish_pipeline.volume import Acquisition
from tools.pack_zenodo_article_masks import interpolate


def upper_tissue_distance(labels):
    # Reject isolated segmented objects in the lateral tissue. Follow the
    # outer left/right limits only, retaining the dark midline corridor.
    density = gaussian_filter((labels > 0).astype(np.float32), 12.)
    groups, _ = label(density > .16)
    counts = np.bincount(groups.ravel())
    counts[0] = 0
    central = groups == counts.argmax()
    height, width = central.shape
    rows = np.arange(height)
    valid = np.flatnonzero(central.any(axis=1))
    left = np.interp(rows, valid, central[valid].argmax(axis=1))
    right = np.interp(rows, valid, width-1-central[valid, ::-1].argmax(axis=1))
    # Below the upper lateral structures the original field is fully retained.
    release = np.clip((rows-310.)/54., 0., 1.)
    release = release**2*(3.-2.*release)
    left = (1.-release)*gaussian_filter1d(left, 5.)-release*40.
    right = (1.-release)*gaussian_filter1d(right, 5.)+release*(width+40.)
    x = np.arange(width)
    inside = (x >= left[:,None]) & (x <= right[:,None])
    return (distance_transform_edt(inside)-distance_transform_edt(~inside)).astype(np.float32)


def run(backup, source, output):
    output.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((backup/'source/summary.json').read_text())
    refs, masks, pixel, step, _, _ = read_reference(Path(metadata['reference']))
    depths = Acquisition(len(refs), step/2, step).depths()
    distances = np.stack([upper_tissue_distance(labels) for labels in masks])
    report = {}
    for idx, depth in ((1,15),(2,25)):
        prior = tifffile.imread(source/f'z{depth}.ome.tif')
        with np.load(source/f'slab_z{depth}.npz') as data:
            slab = data['labels']
            z = data['z_positions_um']
            displacement = data['displacement_yx_px']
        mid = int(np.argmin(abs(z-depth)))
        old_labels = slab[mid].copy()
        valid = np.stack([interpolate(distances, depths, value) >= 16. for value in z])
        # Pixels in the optical transition are excluded from segmentation scoring.
        for section, keep in zip(slab, valid):
            section[~keep] = 0
        alpha = np.clip(distances[idx]/16., 0., 1.)
        alpha = alpha**2*(3.-2.*alpha)
        real = refs[idx]
        result = np.rint(alpha*prior+(1.-alpha)*real).astype(np.uint16)
        np.testing.assert_array_equal(result[alpha==0], real[alpha==0])
        np.testing.assert_array_equal(result[alpha==1], prior[alpha==1])
        assert not np.any(slab[~valid])
        np.savez_compressed(output/f'slab_z{depth}.npz', labels=slab, z_positions_um=z,
                            pixel_yx_um=pixel, displacement_yx_px=displacement,
                            upper_corner_valid=valid)
        write_ome(output/f'z{depth}.ome.tif', result[None], Acquisition(1,depth,step), pixel)
        np.testing.assert_array_equal(tifffile.imread(output/f'z{depth}.ome.tif'), result)
        ids = lambda x: int(np.count_nonzero(np.unique(x)))
        report[depth] = dict(prior_focal_somas=ids(old_labels), focal_somas=ids(slab[mid]),
                            removed_focal_ids=np.setdiff1d(old_labels,slab[mid]).tolist(),
                            synthetic_pixels_in_excluded_area=int(np.count_nonzero(old_labels[alpha==0])))
        fig, axes = plt.subplots(3,3,figsize=(10,8),layout='constrained')
        for col,(frame,title) in enumerate(zip((real,prior,result),('Zenodo','До исправления','После исправления'))):
            axes[0,col].set_title(title)
            for ax,region in zip(axes[:,col], (np.s_[:,:],np.s_[:255,:300],np.s_[:255,-300:])):
                ax.imshow(frame[region],cmap='gray',vmin=9922,vmax=10586,interpolation='nearest')
                ax.axis('off')
        fig.suptitle(f'Верхние углы поля · {depth} мкм')
        fig.savefig(output/f'corners_z{depth}.png',dpi=145)
        plt.close(fig)
    (output/'corner_report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('backup','source','output'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    run(args.backup,args.source,args.output)
