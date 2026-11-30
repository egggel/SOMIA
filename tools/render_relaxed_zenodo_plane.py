"""Render a full Zenodo plane after conservative relaxation of 3D contacts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from scipy.ndimage import binary_erosion
import tifffile

from simcalc_zebrafish_pipeline.close_contact_gaps import close_dense_gaps, load_gap_fill
from simcalc_zebrafish_pipeline.generate_growth_field import _tile_scene
from simcalc_zebrafish_pipeline.generate_volume import write_ome
from simcalc_zebrafish_pipeline.generate_zenodo import read_reference
from simcalc_zebrafish_pipeline.growth_photometry import GrowthOptics
from simcalc_zebrafish_pipeline.soma_contact_relaxation import relax_contacts, reslice_labels
from simcalc_zebrafish_pipeline.soma_growth import load_growth, rasterize, save_masks
from simcalc_zebrafish_pipeline.soma_id_matching import remap_ids
from simcalc_zebrafish_pipeline.volume import Acquisition
from simcalc_zebrafish_pipeline.zenodo_contrast import label_image
from tools.diagnose_zenodo_contact_relaxation import (
    DZ_UM, _band, _components, _labels, _light, _optical_gains, _verify_counts, _volume_masks,
    contour_statistics,
)


def _init_workers(state):
    global _STATE
    _STATE = state


def _tiles(shape, width, halo):
    for y in range(0, shape[0], width):
        for x in range(0, shape[1], width):
            core = np.array([y, x])
            end = np.minimum(core + width, shape)
            yield core, end, np.maximum(core - halo, 0), np.minimum(end + halo, shape)


def _region(lo, hi):
    return tuple(slice(a, b) for a, b in zip(lo, hi))


def _relax_tile(bounds):
    scene, pixel, depths, xy_lo, xy_hi, support, ids, owners, relaxation = _STATE
    core, end, start, stop = bounds
    lower, upper = start * pixel, stop * pixel
    selected = np.all((xy_hi >= lower) & (xy_lo <= upper), axis=1)
    crop = (slice(None), *_region(core-start, end-start))
    if not selected.any():
        empty = np.zeros((len(depths), *(end-core)), dtype=np.uint32)
        return core, end, empty, empty, [0] * relaxation['sweeps']
    tile = _tile_scene(scene, lower, upper, selected)
    masks = rasterize(tile, depths, pixel)
    masks = close_dense_gaps(tile, masks, support, yx_origin_um=lower)
    masks = remap_ids(masks, ids, owners)
    before = label_image(masks.shape_zyx, masks.instance_voxel_index, masks.instance_offsets, masks.cell_id)
    # A one-pixel rim per tile keeps each topology check valid after stitching.
    editable = _region(core-start+1, end-start-1)
    after, swaps = relax_contacts(before, (DZ_UM, *pixel), editable_yx=editable, **relaxation)
    return core, end, before[crop].copy(), after[crop].copy(), swaps


def _light_difference(bounds):
    before, after, z, pixel, optics, groups, gains, depth = _STATE
    core, end, start, stop = bounds
    local = (slice(None), *_region(start, stop))
    first, second = before[local], after[local]
    if np.array_equal(first, second):
        return core, end, np.zeros(tuple(end-core), dtype=np.float32)
    first_light = _light(first, z, pixel, optics, groups, gains, (depth,))[0]
    second_light = _light(second, z, pixel, optics, groups, gains, (depth,))[0]
    return core, end, (second_light - first_light)[_region(core-start, end-start)].copy()


def _results(worker, state, jobs, workers, *, initializer=_init_workers):
    if workers == 1:
        initializer(state)
        yield from map(worker, jobs)
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('fork'),
                                 initializer=initializer, initargs=(state,)) as pool:
            yield from pool.map(worker, jobs)


def _images(output, reference, before, after, origin_yx, size, pixel, depth, limits, previous=None):
    lo, hi = limits
    plt.imsave(output / 'plane.png', after, cmap='gray', vmin=lo, vmax=hi)
    frames = [('Zenodo', reference), ('До релаксации', before)]
    if previous is not None:
        frames.append(('Прошлый рендер', previous))
    frames.append(('Новый рендер', after))
    fig, axes = plt.subplots(2, len(frames), figsize=(4.1*len(frames), 8.3),
                             height_ratios=(1.3, 1.), layout='constrained')
    y, x = origin_yx
    crop = np.s_[y:y+size, x:x+size]
    for col, (title, frame) in enumerate(frames):
        ax = axes[0, col]
        im = ax.imshow(frame, cmap='gray', vmin=lo, vmax=hi, interpolation='nearest')
        ax.add_patch(Rectangle((x-.5, y-.5), size, size, ec='#f3a75c', fill=False, lw=.9))
        ax.set_title(title)
        ax.set_axis_off()
        ax = axes[1, col]
        ax.imshow(frame[crop], cmap='gray', vmin=lo, vmax=hi, interpolation='nearest')
        bar = 10. / pixel[1]
        ax.plot([size-bar-9, size-9], [size-9]*2, color='white', lw=2, solid_capstyle='butt')
        ax.text(size-9, size-13, '10 мкм', color='white', fontsize=7, ha='right', va='bottom')
        ax.set_axis_off()
    fig.suptitle(f'Zenodo Figure 5l,m · Z = {depth:g} мкм')
    fig.colorbar(im, ax=axes, shrink=.68, label='ADU')
    fig.savefig(output / 'comparison_full.png', dpi=165)
    plt.close(fig)


def run(base, experiment, output, depth, workers, previous=None):
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')
    if workers < 1:
        raise ValueError('Expected at least one worker')
    meta = json.loads((base / 'summary.json').read_text())
    calibration = json.loads((experiment / 'relaxation_metrics.json').read_text())
    if Path(calibration['base']).resolve() != base.resolve():
        raise ValueError('The relaxation experiment must come from the requested baseline')
    calibrated_depths = (15., 25.)
    if depth not in calibrated_depths:
        raise ValueError('This experiment provides a frozen optical gain only at Z = 15 or 25 µm')
    gain = calibration['frozen_optical_gain_adu'][calibrated_depths.index(depth)]
    sigma = calibration['sigma_um']
    relaxation = dict(sigma_um=sigma, band_um=calibration['band_um'], sweeps=calibration['sweeps'],
                      balance_slices=calibration.get('balance_slices', 1))
    all_depths = Acquisition(**meta['acquisition']).depths()
    section, = np.flatnonzero(all_depths == depth)
    scene = load_growth(Path(meta['scene']))
    real, reference_masks, raw_pixel, _, _, _ = read_reference(Path(meta['reference']))
    pixel = np.asarray(raw_pixel)
    baseline = tifffile.imread(base / 'image.ome.tif')[section]
    expected = _labels(base / 'instances.npz')[section]
    previous_image = previous_plane = None
    if previous is not None:
        prior = json.loads((previous / 'summary.json').read_text())
        if Path(prior['base']).resolve() != base.resolve() or prior['z_um'] != depth:
            raise ValueError('The previous render must match the baseline and depth')
        previous_image = tifffile.imread(previous / 'image.ome.tif')
        previous_plane = _labels(previous / 'instances.npz')[0]
    support = load_gap_fill(base / 'dense_gap_fill.npz')
    with np.load(base / 'soma_id_map.npz', allow_pickle=False) as saved:
        ids, owners = saved['source_cell_id'], saved['owner_cell_id']
    optics = GrowthOptics(**meta['optics'])
    depths = depth + np.arange(-20, 21) * DZ_UM
    shape = baseline.shape
    verts = scene.vertices_zyx_um[-1, :, :, 1:]
    halo = int(np.ceil((support.max_distance_um + 3*sigma + relaxation['band_um']) / pixel.min())) + 2
    tasks = list(_tiles(shape, 160, halo))
    state = (scene, pixel, depths, verts.min(axis=1), verts.max(axis=1), support, ids, owners, relaxation)
    initial = np.zeros((len(depths), *shape), dtype=np.uint32)
    revised = np.zeros_like(initial)
    swaps = np.zeros(relaxation['sweeps'], dtype=int)
    for i, (lo, hi, before, after, n) in enumerate(_results(_relax_tile, state, tasks, workers), 1):
        region = (slice(None), *_region(lo, hi))
        initial[region], revised[region] = before, after
        swaps += n
        if i % 5 == 0:
            print(f'Relaxed {i}/{len(tasks)} tiles.', flush=True)
    old_plane = reslice_labels(initial, depths, [depth])[0]
    new_plane = reslice_labels(revised, depths, [depth])[0]
    np.testing.assert_array_equal(old_plane, expected)
    occupied = initial > 0
    np.testing.assert_array_equal(revised > 0, occupied)
    rim = occupied & ~binary_erosion(occupied)
    np.testing.assert_array_equal(initial[rim], revised[rim])
    max_area_delta = _verify_counts(initial, revised, exact_slices=relaxation['balance_slices'] == 1)
    assert _components(initial) == _components(revised)
    del occupied, rim
    print('Full 3D occupancy, outside boundary, ID sizes and topology verified.', flush=True)
    groups, brightness = _optical_gains(base, scene)
    state = (initial, revised, depths, pixel, optics, groups, brightness, depth)
    difference = np.zeros(shape, dtype=np.float32)
    tasks = list(_tiles(shape, 160, 12))
    for i, (lo, hi, tile) in enumerate(_results(_light_difference, state, tasks, workers), 1):
        difference[_region(lo, hi)] = tile
        if i % 5 == 0:
            print(f'Rendered {i}/{len(tasks)} optical tiles.', flush=True)
    image = np.rint(np.clip(baseline + gain * _band(difference[None])[0], 0, 65535)).astype(np.uint16)
    y, x, size = meta['crop_yx_size']
    crop = np.s_[y:y+size, x:x+size]
    comparison_labels = [('reference', reference_masks[section]), ('before', old_plane)]
    if previous_plane is not None:
        comparison_labels.append(('previous', previous_plane))
    comparison_labels.append(('after', new_plane))
    comparison = {name: contour_statistics(lab[crop], pixel) for name, lab in comparison_labels}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        pending = Path(tmp) / 'render'
        pending.mkdir()
        write_ome(pending / 'image.ome.tif', image[None], Acquisition(1, depth, 10.), pixel)
        save_masks(pending / 'instances.npz', _volume_masks(new_plane[None], np.array([depth]), pixel))
        np.savez_compressed(pending / 'relaxed_slab.npz', labels=revised, z_positions_um=depths, pixel_yx_um=pixel)
        _images(pending, real[section], baseline, image, (y, x), size, pixel, depth,
                np.percentile(real, [5, 99.5]), previous_image)
        np.testing.assert_array_equal(tifffile.imread(pending / 'image.ome.tif'), image)
        np.testing.assert_array_equal(_labels(pending / 'instances.npz')[0], new_plane)
        report = dict(base=str(base), z_um=depth, pixel_yx_um=pixel.tolist(), shape_yx=list(shape),
                      id_count=int(np.count_nonzero(np.unique(new_plane))), paired_exchanges=swaps.tolist(),
                      altered_pixels=int(np.count_nonzero(old_plane != new_plane)),
                      occupied_area_identical=True, external_boundary_identical=True,
                      per_id_volume_identical=True, components_identical=True,
                      visible_ids_identical=True, max_slice_area_delta_px=max_area_delta,
                      crop_contour_statistics=comparison, optical_difference_gain_adu=gain,
                      relaxation=relaxation,
                      previous_render=str(previous) if previous is not None else None,
                      altered_pixels_from_previous=int(np.count_nonzero(previous_plane != new_plane))
                      if previous_plane is not None else None)
        (pending / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
        pending.rename(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--previous', type=Path, help='Compare with an existing full-field relaxation')
    parser.add_argument('--z-um', type=float, default=15.)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    run(args.base, args.experiment, args.output, args.z_um, args.workers, args.previous)
