"""Grow one volume with reference-conditioned local soma density at four focal planes."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree
import tifffile

from simcalc_zebrafish_pipeline.generate_volume import write_ome
from simcalc_zebrafish_pipeline.generate_zenodo import _calibrate, read_reference
from simcalc_zebrafish_pipeline.growth_photometry import GrowthOptics
from simcalc_zebrafish_pipeline.soma_growth import (
    Somata, fill_shared_boundaries, load_growth, rasterize, save_growth, save_masks,
)
from simcalc_zebrafish_pipeline.volume import Acquisition
from simcalc_zebrafish_pipeline.zenodo_contrast import label_image
from tools.diagnose_zenodo_contact_relaxation import _labels
from tools.render_relaxed_zenodo_plane import _region, _results, _tiles
from tools.render_zenodo_ellipsoidal_glow import _init_state, _optical_ellipsoids, _tile_light


def _reference_measurements(frame):
    y, x = np.nonzero(frame)
    ids = frame[y, x]
    count = np.bincount(ids)
    active = np.flatnonzero(count)
    cy, cx = (np.bincount(ids, weights=v)[active] / count[active] for v in (y, x))
    return np.column_stack((cy, cx)) + .5, count[active]


def _place_centers(reference, depths, pixel, old, rng, *, sampler=None, diameter_cap=6.4):
    points, volumes, aspects, offsets = [], [], [], []
    for frame, depth in zip(reference, depths):
        anchor, area = _reference_measurements(frame)
        if sampler is None:
            candidate = anchor + np.clip(rng.normal(0., 1.7, anchor.shape), -3.5, 3.5)
            # Keep the number of projected seeds in each reference-sized window.
            lower = (anchor // 100) * 100 + .15
            upper = np.minimum(lower + 99.7, np.asarray(frame.shape) - .15)
            candidate = np.clip(candidate, lower, upper)
            # Retain the count even in the densest windows without placing seeds
            # almost on top of one another.
            for i, j in cKDTree(candidate * pixel).query_pairs(1.15, output_type='ndarray'):
                candidate[[i, j]] = anchor[[i, j]]
        else:
            candidate = sampler(frame, depth, _count_grid(anchor, frame.shape).astype(int), pixel, rng)
            if diameter_cap != 6.4:
                windows = (anchor // 100).astype(int)
                order = np.lexsort((windows[:, 1], windows[:, 0]))
                candidate = candidate[np.argsort(order)]
        z = depth + rng.uniform(-.42, .42, len(anchor))
        points.append(np.column_stack((z, candidate * pixel)))
        window = (anchor // 100).astype(int)
        tiles, assignment = np.unique(window, axis=0, return_inverse=True)
        for i in range(len(tiles)):
            take = np.flatnonzero(assignment == i)
            area[take] = rng.permutation(area[take])
        diameter = np.clip(2. * np.sqrt(area * np.prod(pixel) / np.pi), 2.0, diameter_cap)
        volumes.append(4 * np.pi / 3 * .88 * (diameter * .57)**3)
        aspects.append(rng.choice(old.somata.aspect_yx, len(anchor)))
        offsets.append(len(anchor))
    focal = np.concatenate(points)
    previous = old.centers_zyx_um[-1]
    distance_z = np.min(np.abs(previous[:, None, 0] - depths), axis=1)
    near, _ = cKDTree(focal).query(previous)
    keep = (distance_z >= 2.85) & (near >= 2.35)
    between = previous[keep]
    n = len(focal)
    centers = np.concatenate((focal, between))
    variance = np.column_stack((rng.normal(0., .15, (n, 2)), rng.uniform(0., np.pi, n)))
    somata = Somata(centers, np.r_[np.concatenate(volumes), old.somata.target_volume_um3[keep]],
                    np.r_[np.concatenate(aspects), old.somata.aspect_yx[keep]],
                    np.r_[np.full(n, .88), old.somata.axial_ratio[keep]],
                    np.concatenate((variance, old.somata.angles_xyz_rad[keep])),
                    np.r_[np.full(n, .65), old.somata.stiffness[keep]], np.arange(1, len(centers)+1))
    limits = np.ones(len(centers))
    limits[n:] = np.minimum(.9, .94*distance_z[keep] / somata.free_axes_zyx_um()[n:].max(axis=1))
    return somata, limits, np.cumsum([0, *offsets]), keep


def _count_grid(yx, shape):
    return np.histogram2d(*yx.T, bins=[np.r_[np.arange(0, size, 100), size] for size in shape])[0]


def _metrics(ref, before, after, seeds, pixel):
    support = gaussian_filter((ref>0).astype(np.float32), 18.)
    target = _count_grid(_reference_measurements(ref)[0], ref.shape)
    result = {}
    for name, frame in [('before', before), ('after', after)]:
        center, _ = _reference_measurements(frame)
        grid = _count_grid(center, ref.shape)
        density = gaussian_filter((frame>0).astype(np.float32), 18.)
        region = (support > .25) | (density > .25)
        result[name] = dict(visible_ids=len(center), area_fraction=float(np.mean(frame>0)),
                            local_count_mae=float(np.abs(grid-target)[target>10].mean()),
                            coverage_mae=float(np.abs(density-support)[region].mean()),
                            missing_tissue_fraction=float(np.mean(density[support>.35]<.12)))
    result['seed_local_count_mae'] = float(np.abs(_count_grid(seeds/pixel, ref.shape)-target)[target>10].mean())
    return result


def run(base, old_render, output, seed, workers, dense_growth=1.):
    output.mkdir(parents=True, exist_ok=True)
    meta = json.loads((base/'summary.json').read_text())
    raw, ref, pixel, step, _, borders = read_reference(Path(meta['reference']))
    pixel = np.asarray(pixel)
    acq = Acquisition(len(ref), step/2, step)
    depths = acq.depths()
    old = load_growth(Path(meta['scene']))
    rng = np.random.default_rng(seed)
    catalog, limits, offsets, keep = _place_centers(ref, depths, pixel, old, rng)
    if dense_growth < 1. or not np.isfinite(dense_growth):
        raise ValueError('Dense growth factor must be finite and at least one')
    if dense_growth > 1.:
        for frame, lo, hi in zip(ref, offsets[:-1], offsets[1:]):
            density = gaussian_filter((frame > 0).astype(np.float32), 18.)
            yx = catalog.centers_zyx_um[lo:hi, 1:] / pixel - .5
            local = map_coordinates(density, yx.T, order=1, mode='nearest')
            strength = np.clip((local-.42)/.42, 0., 1.)
            limits[lo:hi] *= 1. + (dense_growth-1.) * strength
    print(f'Growing {offsets[-1]} focal and {keep.sum()} interplane somata.', flush=True)
    scene = fill_shared_boundaries(catalog, old.tissue_zyx_um, catalog.centers_zyx_um, limits,
                                   subdivisions=1, smoothing=.12)
    masks = rasterize(scene, depths, pixel)
    assert masks.occupancy().max() == 1
    labels = label_image(masks.shape_zyx, masks.instance_voxel_index, masks.instance_offsets, masks.cell_id)
    old_labels = _labels(base/'instances.npz')
    report = {str(d): _metrics(r,b,a,catalog.centers_zyx_um[lo:hi,1:],pixel)
              for d,r,b,a,lo,hi in zip(depths,ref,old_labels,labels,offsets[:-1],offsets[1:])}
    print(json.dumps(report, indent=2), flush=True)
    save_growth(output/'scene.npz', scene)
    save_masks(output/'instances.npz', masks)
    depth = depths[1]
    z = depth + .25 * np.arange(-20,21)
    slab = rasterize(scene, z, pixel)
    dense = label_image(slab.shape_zyx, slab.instance_voxel_index, slab.instance_offsets, slab.cell_id)
    np.testing.assert_array_equal(dense[20],labels[1])
    optics = GrowthOptics(**meta['optics'])
    previous_gains = np.load(Path(meta['scene']).parent/'emission.npz')
    gain = np.r_[rng.choice(previous_gains['gain'], offsets[-1]), previous_gains['gain'][keep]]
    previous_gains.close()
    state = (dense, z, pixel, optics, depth, dict(zip(catalog.cell_id,gain)),
             {int(id_): i for i, id_ in enumerate(catalog.cell_id)}, _optical_ellipsoids(scene))
    fluorescence = np.zeros(labels.shape[1:], dtype=np.float32)
    jobs = list(_tiles(fluorescence.shape,160,16))
    for i,(lo,hi,tile) in enumerate(_results(_tile_light,state,jobs,workers,initializer=_init_state),1):
        fluorescence[_region(lo,hi)] = tile
        if i % 5 == 0:
            print(f'Rendered {i}/{len(jobs)} tiles.',flush=True)
    image,_ = _calibrate(raw[1:2],ref[1:2],borders[1:2],fluorescence[None],rng)
    write_ome(output/'image.ome.tif',image,Acquisition(1,depth,step),pixel)
    np.testing.assert_array_equal(tifffile.imread(output/'image.ome.tif'),image[0])
    fig, ax = plt.subplots(3,4,figsize=(14., 10.2),layout='constrained')
    lo,hi = np.percentile(raw,[5,99.5])
    for i, (title, image2) in enumerate((('Zenodo',raw[1]),('Раньше',tifffile.imread(old_render)),
                                         ('Новые центры',image[0]))):
        ax[0,i].imshow(image2,cmap='gray',vmin=lo,vmax=hi)
        ax[0,i].set_title(title)
    ax[0,3].axis('off')
    for j, (name, stack) in enumerate((('Cellpose',ref),('Прежняя геометрия',old_labels),('Новые центры',labels))):
        for row,index in enumerate((1,2),1):
            density = gaussian_filter((stack[index]>0).astype(np.float32),18.)
            ax[row,j].imshow(density,cmap='viridis',vmin=0,vmax=1)
            ax[row,j].set_title(f'{name} · Z = {depths[index]:g} мкм')
    for row,index in enumerate((1,2),1):
        gap=gaussian_filter((labels[index]>0).astype(np.float32)-(ref[index]>0),18.)
        ax[row,3].imshow(gap,cmap='RdBu_r',vmin=-.45,vmax=.45)
        ax[row,3].set_title('Новые центры − Cellpose')
    for panel in ax.flat:
        panel.axis('off')
    fig.savefig(output/'comparison.png',dpi=155)
    plt.close(fig)
    plt.imsave(output/'plane.png',image[0],cmap='gray',vmin=lo,vmax=hi)
    summary = dict(seed=seed, dense_growth=dense_growth, interplane=int(keep.sum()), planes=report)
    (output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('base','old-render','output'):
        parser.add_argument(f'--{option}', type=Path, required=True)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--dense-growth', type=float, default=1.)
    args = parser.parse_args()
    run(args.base,args.old_render,args.output,args.seed,args.workers,args.dense_growth)
