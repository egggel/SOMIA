"""Compare smooth optical interiors on a saved Zenodo microgap volume."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation
import tifffile

from simcalc_zebrafish_pipeline.generate_volume import write_ome
from simcalc_zebrafish_pipeline.generate_zenodo import read_reference
from simcalc_zebrafish_pipeline.growth_photometry import (
    GrowthOptics, InteriorEllipsoids, sample_fluorescence,
)
from simcalc_zebrafish_pipeline.soma_contact_relaxation import reslice_labels
from simcalc_zebrafish_pipeline.soma_growth import load_growth
from simcalc_zebrafish_pipeline.volume import Acquisition
from tools.diagnose_zenodo_contact_relaxation import _band, _optical_gains, _volume_masks
from tools.render_relaxed_zenodo_plane import _region, _results, _tiles


def _optical_ellipsoids(scene):
    somata = scene.somata
    axes = somata.free_axes_zyx_um() * np.cbrt(scene.volumes_um3[-1] / somata.target_volume_um3)[:, None]
    rotation = Rotation.from_euler('xyz', somata.angles_xyz_rad).as_matrix()[:, ::-1, ::-1]
    centers = scene.centers_zyx_um[-1]
    local = (scene.vertices_zyx_um[-1] - centers[:, None]) @ rotation
    radii = np.linalg.norm(local / axes[:, None], axis=-1)
    core_fraction = np.clip(radii.min(axis=1) - .12, .42, .73)
    return InteriorEllipsoids(centers, rotation, axes, core_fraction)


def _init_state(state):
    global _STATE
    _STATE = state


def _sample_tile(bounds, *, subtract_baseline=False, return_pair=False, arc_strength=0.):
    labels, z, pixel, optics, depth, id_gain, id_index, shapes = _STATE
    core, end, start, stop = bounds
    local = labels[(slice(None), *_region(start, stop))]
    pitch = optics.internal_pitch_um
    steps = np.arange(int(np.ceil(z[0]/pitch - .5)), int(np.floor(z[-1]/pitch - .5)) + 1)
    native = (steps + .5) * pitch
    origin = steps[0] * pitch
    masks = _volume_masks(reslice_labels(local, z, native), native - origin, pixel)
    ids = masks.cell_id
    ix = np.array([id_index[int(id_)] for id_ in ids], dtype=int)
    offset = np.r_[origin, start * pixel]
    interiors = replace(shapes, centers_zyx_um=shapes.centers_zyx_um[ix] - offset,
                        rotations_zyx=shapes.rotations_zyx[ix], axes_zyx_um=shapes.axes_zyx_um[ix],
                        core_fraction=shapes.core_fraction[ix],
                        arc_profiles=None if shapes.arc_profiles is None else shapes.arc_profiles[ix],
                        inner_widths_um=None if shapes.inner_widths_um is None else shapes.inner_widths_um[ix])
    args = (masks, np.array([depth-origin]), pixel, local.shape[1:], optics,
            np.array([id_gain[int(id_)] for id_ in ids]))
    revised = sample_fluorescence(*args, interiors=interiors)[0]
    region = _region(core-start, end-start)
    if arc_strength:
        arcs = sample_fluorescence(*args, interiors=interiors, arc_strength=arc_strength)[0]
        return core, end, revised[region].copy(), arcs[region].copy()
    if return_pair:
        return core, end, revised[region].copy(), sample_fluorescence(*args)[0][region].copy()
    if subtract_baseline:
        revised -= sample_fluorescence(*args)[0]
    return core, end, revised[region].copy()


def _tile_delta(bounds):
    return _sample_tile(bounds, subtract_baseline=True)


def _tile_light(bounds):
    return _sample_tile(bounds)


def _tile_glow_pair(bounds):
    return _sample_tile(bounds, return_pair=True)


def _tile_arcs(bounds, *, strength):
    return _sample_tile(bounds, arc_strength=strength)


def _comparison(output, views, crops, pixel, limits, depth):
    fig, axes = plt.subplots(3, len(views), figsize=(3.73*len(views), 10.4), layout='constrained')
    for j, (name, frame) in enumerate(views):
        for ax, view in zip(axes[:, j], (frame, *(frame[c] for c in crops))):
            ax.imshow(view, cmap='gray', vmin=limits[0], vmax=limits[1], interpolation='nearest')
            ax.set_axis_off()
        axes[0, j].set_title(name)
        for ax in axes[1:, j]:
            x, y = 120, 119
            ax.plot([x-10/pixel[1], x], [y, y], color='white', lw=2)
            ax.text(x, y-3, '10 мкм', color='white', fontsize=7, ha='right')
    fig.suptitle(f'Z = {depth:g} мкм · общая шкала ADU')
    fig.savefig(output / 'comparison.png', dpi=155)
    plt.close(fig)


def run(base, prior, source, output, workers, previous=None):
    meta = json.loads((base / 'summary.json').read_text())
    prior_meta = json.loads((prior / 'summary.json').read_text())
    gap_meta = json.loads((source / 'summary.json').read_text())
    depth = float(prior_meta['z_um'])
    gain = float(prior_meta['optical_difference_gain_adu'])
    optics = GrowthOptics(**meta['optics'])
    scene = load_growth(Path(meta['scene']))
    groups, gains = _optical_gains(base, scene)
    real, _, pixel, *_ = read_reference(Path(meta['reference']))
    pixel = np.asarray(pixel)
    with np.load(source / 'slab.npz') as data:
        labels, z = data['labels'], data['z_positions_um']
        np.testing.assert_array_equal(data['pixel_yx_um'], pixel)
    with np.load(prior / 'relaxed_slab.npz') as data:
        old_labels = data['labels']
        np.testing.assert_array_equal(data['z_positions_um'], z)
    gaps = (old_labels > 0) & (labels == 0)
    np.testing.assert_array_equal(labels[~gaps], old_labels[~gaps])
    del old_labels
    k, = np.flatnonzero(z == depth)
    glow = gaussian_filter(gaps.astype(np.float32),
                           np.asarray(optics.psf_sigma_zyx_um) / (z[1]-z[0], *pixel),
                           mode='constant')
    baseline = tifffile.imread(source / 'image.ome.tif').astype(np.float32)
    baseline -= gain * gap_meta['gap_strength'] * glow[k]
    del gaps, glow
    delta = np.zeros_like(baseline)
    state = (labels, z, pixel, optics, depth, dict(zip(groups, gains)),
             {int(id_): i for i, id_ in enumerate(scene.somata.cell_id)}, _optical_ellipsoids(scene))
    # Keep the padded optical grid in global register across tile boundaries.
    tasks = list(_tiles(baseline.shape, 160, 16))
    for i, (lo, hi, tile) in enumerate(_results(_tile_delta, state, tasks, workers, initializer=_init_state), 1):
        delta[_region(lo, hi)] = tile
        if i % 5 == 0:
            print(f'Rendered {i}/{len(tasks)} tiles.', flush=True)
    correction = gain * _band(delta[None])[0]
    rendered = np.rint(np.clip(baseline + correction, 0, 65535)).astype(np.uint16)
    limits = np.percentile(real, [5, 99.5])
    y, x, size = meta['crop_yx_size']
    crops = (np.s_[y:y+size, x:x+size], np.s_[486:486+size, 553:553+size])
    output.mkdir(parents=True, exist_ok=True)
    views = [('Zenodo', real[int(depth//10)]), ('Ободок по маске', baseline)]
    if previous is not None:
        with tifffile.TiffFile(previous) as saved:
            previous_frame = saved.asarray()
        if previous_frame.shape != rendered.shape:
            raise ValueError('The previous render must use the same field of view')
        views.append(('Прошлый эллипсоид', previous_frame))
    views.append(('Тонкий ободок', rendered))
    _comparison(output, views, crops, pixel, limits, depth)
    plt.imsave(output / 'plane.png', rendered, cmap='gray', vmin=limits[0], vmax=limits[1])
    write_ome(output / 'image.ome.tif', rendered[None], Acquisition(1, depth, 10.), pixel)
    np.testing.assert_array_equal(tifffile.imread(output / 'image.ome.tif'), rendered)
    report = dict(depth_um=depth, masks=str(source / 'slab.npz'),
                  visible_ids=int(np.unique(labels[k][labels[k] > 0]).size),
                  occupied_fraction=float(np.mean(labels[k] > 0)),
                  crop_change_p05_p50_p95_adu=[np.percentile(correction[c], [5, 50, 95]).tolist() for c in crops])
    (output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'prior', 'source', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--previous', type=Path)
    args = parser.parse_args()
    run(args.base, args.prior, args.source, args.output, args.workers, args.previous)
