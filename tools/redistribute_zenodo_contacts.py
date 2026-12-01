"""Redistribute synthetic soma sections using local coverage in the reference."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
import tifffile

from simcalc_zebrafish_pipeline.generate_volume import write_ome
from simcalc_zebrafish_pipeline.generate_zenodo import read_reference
from simcalc_zebrafish_pipeline.volume import Acquisition
from tools.refine_zenodo_article_corridor import CROPS
from tools.pack_zenodo_article_masks import interpolate
from tools.render_zenodo_local_photometry import intercellular_light

REGIONS = (*CROPS, np.s_[486:614,553:681])


def sample(field, coords, order=1):
    return map_coordinates(field, coords, order=order, mode='nearest', prefilter=False)


def coordinates(labels, target, clearance):
    grid = np.indices(labels.shape, dtype=np.float32)
    coords = grid.copy()
    # Protect the accepted stem crop and the anatomical corridor on all planes.
    editable = np.ones(labels.shape, dtype=bool)
    editable[CROPS[1]] = False
    gate = np.clip(distance_transform_edt(editable)/12., 0., 1.)
    gate *= np.clip(clearance/9., 0., 1.)
    coverage = gaussian_filter((target > 0).astype(np.float32), 15.)
    gate *= np.clip((coverage-.08)/.20, 0., 1.)
    occupancy = (labels > 0).astype(np.float32)
    for scale, steps in ((9., 18), (5., 16), (3.5, 9)):
        goal = gaussian_filter((target > 0).astype(np.float32), scale)
        for _ in range(steps):
            current = gaussian_filter(sample(occupancy, coords), scale)
            difference = goal-current
            dy, dx = np.gradient(current)
            norm = np.sqrt(dy**2+dx**2+(difference/scale)**2+.00008)
            increment = [gate*gaussian_filter(difference*v/norm**2, 3.) for v in (dy,dx)]
            length = np.maximum(1., np.hypot(*increment)/.72)
            increment = np.array(increment)/length
            for _ in range(10):
                step = grid + increment
                proposed = step + np.stack([sample(c-g, step) for c,g in zip(coords,grid)])
                yy,yx = np.gradient(proposed[0])
                xy,xx = np.gradient(proposed[1])
                bad = yy*xx-yx*xy < .22
                if not np.any(bad):
                    coords = proposed
                    break
                # Attenuate only where cells would be compressed excessively.
                increment *= np.clip(distance_transform_edt(~bad)/6., 0., 1.)
    # Apply only the common displacement of a neighborhood. Microscopic
    # deformations from matching binary occupancy would distort the soma shapes.
    displacement = np.stack([gaussian_filter(c-g, 8.) for c,g in zip(coords,grid)])
    magnitude = np.maximum(np.hypot(*displacement), .001)
    displacement *= 5.*np.tanh(magnitude/5.)/magnitude
    margin = np.minimum.reduce([grid[0],grid[1],labels.shape[0]-1-grid[0],labels.shape[1]-1-grid[1]])
    displacement *= gate*np.clip((margin-15.)/15.,0.,1.)
    coords = grid+displacement
    return grid, coords


def run(args):
    meta = json.loads((args.backup/'source/summary.json').read_text())
    refs, masks, pixel, step, _, _ = read_reference(Path(meta['reference']))
    with np.load(args.backup/'scene/corridor.npz') as data:
        walls = data['native_signed_distance_px']
        depths = data['native_z_positions_um']
    args.output.mkdir(parents=True, exist_ok=True)
    stats = {}
    for idx, depth in ((1,15),(2,25)):
        prior = tifffile.imread(args.previous/f'z{depth}.ome.tif')
        with np.load(args.geometry/f'slab_z{depth}.npz') as data:
            slab, z = data['labels'], data['z_positions_um']
        mid = int(np.argmin(abs(z-depth)))
        clearance = np.minimum.reduce([interpolate(walls, depths, value) for value in (z[0],depth,z[-1])])+5.
        grid, coords = coordinates(slab[mid], masks[idx], clearance)
        # Back off globally if a discrete Jacobian approaches zero.
        for _ in range(10):
            yy,yx = np.gradient(coords[0])
            xy,xx = np.gradient(coords[1])
            determinant = yy*xx-yx*xy
            if determinant.min() > .15:
                break
            coords = grid+.9*(coords-grid)
        assert determinant.min() > .15
        warped = np.stack([sample(section,coords,0) for section in slab])
        # Subpixel sections at the slab ends can disappear under nearest-
        # neighbor sampling. Anchor their original footprints before resampling.
        all_ids = np.unique(slab)
        for _ in range(4):
            missing = np.setdiff1d(all_ids, np.unique(warped))
            if not missing.size:
                break
            anchors = np.isin(slab,missing).any(axis=0)
            taper = np.clip(distance_transform_edt(~anchors)/22., 0., 1.)
            coords = grid+(coords-grid)*taper
            warped = np.stack([sample(section,coords,0) for section in slab])
        np.testing.assert_array_equal(np.unique(warped),all_ids)
        yy,yx = np.gradient(coords[0])
        xy,xx = np.gradient(coords[1])
        determinant = yy*xx-yx*xy
        assert determinant.min() > 0.
        np.testing.assert_array_equal(warped[:,CROPS[1][0],CROPS[1][1]], slab[:,CROPS[1][0],CROPS[1][1]])
        # Native-depth slabs may have different offsets. Store the sampling field
        # along with each slab so the image/label transformation is reproducible.
        np.savez_compressed(args.output/f'slab_z{depth}.npz', labels=warped, z_positions_um=z,
                            pixel_yx_um=pixel, displacement_yx_px=coords-grid)
        moved_light = sample(prior.astype(np.float32),coords)
        corrected = intercellular_light(moved_light, refs[idx], warped[mid], masks[idx], walls[idx])
        frame = np.rint(np.clip(corrected, 0, 65535)).astype(np.uint16)
        np.testing.assert_array_equal(frame[CROPS[1]], prior[CROPS[1]])
        write_ome(args.output/f'z{depth}.ome.tif',frame[None],Acquisition(1,depth,step),pixel)
        goal = gaussian_filter((masks[idx]>0).astype(np.float32),6.)
        errors = [abs(gaussian_filter((a>0).astype(np.float32),6.)-goal) for a in (slab[mid],warped[mid])]
        stats[depth] = dict(min_jacobian=float(determinant.min()), max_shift_px=float(np.hypot(*(coords-grid)).max()),
                            coverage_mae=[[float(e[c].mean()) for e in errors] for c in REGIONS])
        fig, axes = plt.subplots(4,3,figsize=(9.4,12.),layout='constrained')
        for col, image in enumerate((refs[idx],prior,frame)):
            axes[0,col].set_title(('Zenodo','Предыдущая версия','Новая версия')[col])
            for ax, region in zip(axes[:,col], (np.s_[:,:],*REGIONS)):
                ax.imshow(image[region],cmap='gray',vmin=9922,vmax=10586,interpolation='nearest')
                ax.axis('off')
        fig.suptitle(f'Глубина {depth} мкм · общая шкала 9922–10586 ADU')
        fig.savefig(args.output/f'comparison_z{depth}.png',dpi=150)
        plt.close(fig)
    (args.output/'report.json').write_text(json.dumps(stats,indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('backup','geometry','previous','output'):
        parser.add_argument('--'+name, type=Path, required=True)
    run(parser.parse_args())
