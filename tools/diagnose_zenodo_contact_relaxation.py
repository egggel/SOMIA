"""Compare Zenodo contact shapes before and after a controlled 3D relaxation."""
import argparse
from collections import Counter
from pathlib import Path
import json

import contourpy
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import binary_erosion, find_objects, gaussian_filter, gaussian_filter1d, label
from scipy.spatial import cKDTree
import tifffile

from simcalc_zebrafish_pipeline.close_contact_gaps import close_dense_gaps, load_gap_fill
from simcalc_zebrafish_pipeline.generate_growth_field import _tile_scene
from simcalc_zebrafish_pipeline.generate_volume import write_ome
from simcalc_zebrafish_pipeline.generate_zenodo import read_reference
from simcalc_zebrafish_pipeline.growth_photometry import GrowthOptics, sample_fluorescence
from simcalc_zebrafish_pipeline.soma_contact_relaxation import relax_contacts, reslice_labels
from simcalc_zebrafish_pipeline.soma_growth import Masks, load_growth, rasterize
from simcalc_zebrafish_pipeline.soma_id_matching import remap_ids
from simcalc_zebrafish_pipeline.volume import Acquisition
from simcalc_zebrafish_pipeline.zenodo_contrast import label_image


FOCAL_DEPTHS = (15., 25.)
DZ_UM = .25
PAD = 18


def _labels(path):
    with np.load(path, allow_pickle=False) as m:
        return label_image(m['shape_zyx'], m['instance_voxel_index'], m['instance_offsets'], m['cell_id'])


def _contours(labels, pixel):
    ids, inverse = np.unique(labels, return_inverse=True)
    if ids[0] != 0:
        ids, inverse = np.r_[0, ids], inverse + 1
    compact = inverse.reshape(labels.shape)
    for index, box in enumerate(find_objects(compact), 1):
        if box is None or any(s.start == 0 or s.stop == n for s, n in zip(box, labels.shape)):
            continue
        mask = compact[box] == index
        if mask.sum() * np.prod(pixel) < np.pi * 1.25**2:
            continue
        grid = np.pad(mask, 1).astype(float)
        lines = contourpy.contour_generator(z=grid).lines(.5)
        if lines:
            line = max(lines, key=len)
            origin = np.array([box[1].start - 1, box[0].start - 1])
            yield int(ids[index]), (line + origin + .5) * np.asarray(pixel)[::-1]


def _runs(flags):
    if not flags.any():
        return np.array([], dtype=int)
    if flags.all():
        return np.array([len(flags)])
    start = np.flatnonzero(~flags)[0]
    values = np.roll(flags, -start)
    edges = np.diff(np.r_[False, values, False].astype(int))
    return np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)


def contour_statistics(labels, pixel):
    """Measure contour bends after removing the pixel-scale staircase."""
    turns, straights = [], []
    samples = 0
    perimeter = straight_total = 0.
    for _, loop in _contours(labels, pixel):
        distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(loop, axis=0), axis=1))]
        size = int(np.ceil(distance[-1] / .15))
        if size < 12:
            continue
        step = distance[-1] / size
        position = np.arange(size) * step
        curve = np.column_stack([np.interp(position, distance, axis) for axis in loop.T])
        curve = gaussian_filter1d(curve, .30 / step, axis=0, mode='wrap')
        offset = max(1, round(.63 / step))
        forward = np.roll(curve, -offset, axis=0) - curve
        back = curve - np.roll(curve, offset, axis=0)
        angle = np.degrees(np.abs(np.arctan2(back[:, 0] * forward[:, 1] - back[:, 1] * forward[:, 0],
                                             np.sum(back * forward, axis=1))))
        runs = _runs(angle <= 12.) * step
        long_runs = runs[runs >= .63]
        straights.extend(long_runs)
        straight_total += long_runs.sum()
        perimeter += distance[-1]
        turns.extend(angle)
        samples += 1
    return dict(contours=samples, turn_p90_deg=float(np.percentile(turns, 90)),
                turn_p95_deg=float(np.percentile(turns, 95)),
                strong_turn_fraction=float(np.mean(np.asarray(turns) >= 65.)),
                straight_run_p90_um=float(np.percentile(straights, 90)) if straights else 0.,
                straight_fraction=float(straight_total / perimeter))


def _plot_stage(ax, labels, pixel, title, palette, outline_ids=()):
    h, w = labels.shape
    extent = (0., w * pixel[1], h * pixel[0], 0.)
    ax.imshow(palette[labels], extent=extent, interpolation='nearest')
    for id_, line in _contours(labels, pixel):
        if id_ in outline_ids:
            ax.plot(*line.T, color='white', lw=.95)
    ax.set_title(title, fontsize=9)
    ax.set_axis_off()


def prepare(base, output, *, samples=True):
    meta = json.loads((base / 'summary.json').read_text())
    real, reference, pixel, _, _, _ = read_reference(Path(meta['reference']))
    scene_path = Path(meta['scene'])
    grown = _labels(scene_path.parent / 'instances.npz')
    closed = _labels(Path(meta['source']) / 'instances.npz')
    matched = _labels(base / 'instances.npz')
    illumination = tifffile.imread(base / 'image.ome.tif')
    with np.load(base / 'soma_id_map.npz') as m:
        source_ids, owner_ids = m['source_cell_id'], m['owner_cell_id']
    origins = [tuple(meta['crop_yx_size'][:2]), (486, 553)]
    size = int(meta['crop_yx_size'][2])
    palette = np.vstack(([.03, .03, .035, 1.],
                         plt.cm.turbo(np.random.default_rng(71).uniform(.05, .95, size=65535))))
    scale = np.percentile(real, [5, 99.5])
    output.mkdir(parents=True, exist_ok=True)
    records = []
    sections = [1, 2]
    for name, (y, x) in zip(('fit', 'holdout'), origins):
        if name == 'holdout':
            continue
        crop = np.s_[y:y+size, x:x+size]
        fig, axes = plt.subplots(2, 5, figsize=(14.5, 6.2), layout='constrained')
        for row, section, depth in zip(axes, sections, FOCAL_DEPTHS):
            row[0].imshow(real[section][crop], cmap='gray', vmin=scale[0], vmax=scale[1],
                          interpolation='nearest')
            row[0].set_title(f'Zenodo · Z = {depth:g} мкм', fontsize=9)
            row[0].axis('off')
            source_crop, final_crop = closed[section][crop], matched[section][crop]
            candidates = np.unique(final_crop[32:96, 32:96])
            candidates = candidates[candidates > 0]
            examples = sorted(candidates, key=lambda i: np.unique(source_crop[final_crop == i]).size,
                              reverse=True)[:3]
            source_examples = source_ids[np.isin(owner_ids, examples)]
            stages = [('Cellpose', reference[section][crop], ()),
                      ('После роста', grown[section][crop], source_examples),
                      ('После закрытия щелей', source_crop, source_examples),
                      ('После объединения ID', final_crop, examples)]
            records.append({'z_um': depth, 'same_cells': list(map(int, examples)),
                            'stages': {name: contour_statistics(lab, pixel) for name, lab, _ in stages}})
            for ax, (title, labels, ids) in zip(row[1:], stages):
                _plot_stage(ax, labels, pixel, title, palette, ids)
        fig.savefig(output / 'stage_diagnosis.png', dpi=145)
        plt.close(fig)
    (output / 'stage_metrics.json').write_text(json.dumps(records, indent=2, ensure_ascii=False) + '\n')
    print('Saved the stage comparison and contour measurements.', flush=True)
    if not samples:
        return
    scene = load_growth(scene_path)
    support = load_gap_fill(base / 'dense_gap_fill.npz')
    z = np.arange(9., 31.01, DZ_UM)
    for name, (y, x) in zip(('fit', 'holdout'), origins):
        lo = (np.array([y, x]) - PAD) * pixel
        hi = (np.array([y, x]) + size + PAD) * pixel
        verts = scene.vertices_zyx_um[-1]
        xy = verts[:, :, 1:]
        selected = np.all((xy.min(axis=1) <= hi) & (xy.max(axis=1) >= lo), axis=1)
        selected &= (verts[:, :, 0].min(axis=1) <= z[-1]) & (verts[:, :, 0].max(axis=1) >= z[0])
        tile = _tile_scene(scene, lo, hi, selected)
        masks = rasterize(tile, z, pixel)
        masks = close_dense_gaps(tile, masks, support, yx_origin_um=lo)
        masks = remap_ids(masks, source_ids, owner_ids)
        labels = label_image(masks.shape_zyx, masks.instance_voxel_index, masks.instance_offsets, masks.cell_id)
        inside = np.s_[PAD:PAD+size, PAD:PAD+size]
        reference_section = matched[sections, y:y+size, x:x+size]
        focal = np.rint((np.asarray(FOCAL_DEPTHS) - z[0]) / DZ_UM).astype(int)
        np.testing.assert_array_equal(labels[focal][:, inside[0], inside[1]], reference_section)
        np.savez_compressed(output / f'{name}_input.npz', labels=labels, z_positions_um=z,
                            yx_origin_px=[y, x], pixel_yx_um=pixel, pad=PAD,
                            reference_masks=reference[sections, y-PAD:y+size+PAD, x-PAD:x+size+PAD],
                            real=real[sections, y-PAD:y+size+PAD, x-PAD:x+size+PAD],
                            baseline=illumination[sections, y-PAD:y+size+PAD, x-PAD:x+size+PAD])
        print(f'{name}: sampled {labels.shape} at fixed physical coordinates', flush=True)


def _components(labels):
    ids, indices = np.unique(labels, return_inverse=True)
    if ids[0] != 0:
        ids, indices = np.r_[0, ids], indices + 1
    compact = indices.reshape(labels.shape)
    return {int(id_): label(compact[box] == index)[1]
            for index, (id_, box) in enumerate(zip(ids[1:], find_objects(compact)), 1)}


def _slice_counts(labels):
    active = labels > 0
    counts = []
    for frame, occupied in zip(labels, active):
        ids, volume = np.unique(frame[occupied], return_counts=True)
        counts.append(dict(zip(map(int, ids), map(int, volume))))
    return counts


def _verify_counts(before, after, *, exact_slices):
    first, second = _slice_counts(before), _slice_counts(after)
    assert all(a.keys() == b.keys() for a, b in zip(first, second))
    if exact_slices:
        assert first == second
    volumes_before, volumes_after = Counter(), Counter()
    for a, b in zip(first, second):
        volumes_before.update(a)
        volumes_after.update(b)
    assert volumes_before == volumes_after
    return max((abs(a[id_] - b[id_]) for a, b in zip(first, second) for id_ in a), default=0)


def _z_changes(labels):
    common = (labels[:-1] > 0) & (labels[1:] > 0)
    return ((labels[:-1] != labels[1:]) & common).sum(axis=(1, 2)) / np.maximum(1, common.sum(axis=(1, 2)))


def _volume_masks(labels, z, pixel):
    voxels = np.flatnonzero(labels)
    ids, inverse, counts = np.unique(labels.ravel()[voxels], return_inverse=True, return_counts=True)
    return Masks(ids, labels.shape, z, tuple(pixel), np.r_[0, counts.cumsum()], voxels[np.argsort(inverse, kind='stable')])


def _optical_gains(base, scene):
    scene_path = Path(json.loads((base / 'summary.json').read_text())['scene'])
    with np.load(scene_path.parent / 'emission.npz') as m:
        np.testing.assert_array_equal(m['cell_id'], scene.somata.cell_id)
        gain = m['gain']
    with np.load(base / 'soma_id_map.npz') as m:
        np.testing.assert_array_equal(m['source_cell_id'], scene.somata.cell_id)
        owners = m['owner_cell_id']
    _, near = cKDTree(scene.centers_zyx_um[-1]).query(scene.centers_zyx_um[-1], k=11)
    logs = np.log(gain)
    local = logs[near].mean(axis=1)
    smoothed = np.exp(local + .55 * (logs - local)).astype(np.float32)
    groups, inverse = np.unique(owners, return_inverse=True)
    volumes = scene.volumes_um3[-1]
    grouped = np.bincount(inverse, weights=smoothed * volumes) / np.bincount(inverse, weights=volumes)
    return groups, grouped


def _light(labels, z, pixel, optics, groups, gains, depths=FOCAL_DEPTHS):
    pitch = optics.internal_pitch_um
    steps = np.arange(int(np.ceil(z[0] / pitch - .5)), int(np.floor(z[-1] / pitch - .5)) + 1)
    native = (steps + .5) * pitch
    origin = steps[0] * pitch
    masks = _volume_masks(reslice_labels(labels, z, native), native - origin, pixel)
    local = gains[np.searchsorted(groups, masks.cell_id)]
    return sample_fluorescence(masks, np.asarray(depths) - origin, pixel, labels.shape[1:], optics, local)


def _band(stack):
    stack = stack.astype(np.float32, copy=False)
    return stack - gaussian_filter(stack, (0., 24., 24.))


def _edge_segments(labels, a, b, pixel):
    result = []
    for axis in (0, 1):
        left, right = ((labels[:-1], labels[1:]) if axis == 0 else (labels[:, :-1], labels[:, 1:]))
        y, x = np.nonzero(((left == a) & (right == b)) | ((left == b) & (right == a)))
        for yy, xx in zip(y, x):
            segment = ([(xx, yy+1), (xx+1, yy+1)] if axis == 0 else [(xx+1, yy), (xx+1, yy+1)])
            result.append(np.asarray(segment) * np.asarray(pixel)[::-1])
    return result


def _overlay_contacts(output, before, after, pixel, image):
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(2, 2, figsize=(8.4, 8.2), layout='constrained')
    for i, (row, initial, final) in enumerate(zip(axes, before, after)):
        changed = initial != final
        margin_y, margin_x = np.ceil(3. / np.asarray(pixel)).astype(int)
        interior = np.zeros(initial.shape, dtype=bool)
        interior[margin_y:-margin_y, margin_x:-margin_x] = True
        changed &= interior
        pairs, counts = np.unique(np.sort(np.c_[initial[changed], final[changed]], axis=1),
                                  axis=0, return_counts=True)
        for ax in row:
            ax.set_axis_off()
        for ax, found in zip(row, np.argsort(counts)[-2:][::-1]):
            ax.set_axis_on()
            a, b = pairs[found]
            edit = changed & np.isin(initial, [a, b]) & np.isin(final, [a, b])
            y, x = (np.median(v) for v in np.nonzero(edit))
            dy, dx = pixel
            ax.imshow(image[i], cmap='gray', extent=(0., initial.shape[1]*dx, initial.shape[0]*dy, 0.),
                      interpolation='nearest', alpha=.5)
            ax.add_collection(LineCollection(_edge_segments(initial, a, b, pixel), colors='#2865c2',
                                             linestyles='--', linewidths=1.6))
            ax.add_collection(LineCollection(_edge_segments(final, a, b, pixel), colors='#ef7626', linewidths=1.2))
            ax.set(xlim=(x*dx-2.9, x*dx+2.9), ylim=(y*dy+2.9, y*dy-2.9),
                   xlabel='X, мкм', ylabel='Y, мкм',
                   title=f'Z = {FOCAL_DEPTHS[i]:g} мкм · ID {a} и {b}')
    axes[0, 0].legend(handles=[Line2D([], [], color='#2865c2', linestyle='--', label='Было'),
                              Line2D([], [], color='#ef7626', label='Стало')], loc='upper right')
    fig.savefig(output / 'contact_overlays.png', dpi=155)
    plt.close(fig)


def experiment(base, output, sigma_um, band_um=.63, sweeps=3, balance_slices=1):
    meta = json.loads((base / 'summary.json').read_text())
    optics = GrowthOptics(**meta['optics'])
    scene = load_growth(Path(meta['scene']))
    groups, gains = _optical_gains(base, scene)
    palette = np.vstack(([.03, .03, .035, 1.],
                         plt.cm.turbo(np.random.default_rng(71).uniform(.05, .95, size=65535))))
    whole_reference, *_ = read_reference(Path(meta['reference']))
    display = np.percentile(whole_reference, [5, 99.5])
    report = {'base': str(base), 'sigma_um': sigma_um, 'band_um': band_um, 'sweeps': sweeps,
              'balance_slices': balance_slices,
              'spacing_z_um': DZ_UM, 'measurement_arc_um': .63, 'measurement_smoothing_um': .30,
              'fragments': {}}
    gain = None
    for name in ('fit', 'holdout'):
        with np.load(output / f'{name}_input.npz') as saved:
            initial, z, pixel = saved['labels'], saved['z_positions_um'], tuple(saved['pixel_yx_um'])
            pad, reference, real, baseline = int(saved['pad']), saved['reference_masks'], saved['real'], saved['baseline']
            origin = saved['yx_origin_px']
        crop = np.s_[pad:-pad, pad:-pad] if pad else np.s_[:, :]
        revised, swaps = relax_contacts(initial, (DZ_UM, *pixel), sigma_um=sigma_um, band_um=band_um,
                                        sweeps=sweeps, observation_yx=crop, balance_slices=balance_slices)
        print(f'{name}: {swaps} paired exchanges', flush=True)
        occupancy = initial > 0
        exterior = occupancy & ~binary_erosion(occupancy)
        np.testing.assert_array_equal(revised > 0, occupancy)
        np.testing.assert_array_equal(revised[exterior], initial[exterior])
        _verify_counts(initial, revised, exact_slices=balance_slices == 1)
        max_area_delta = _verify_counts(initial[:, crop[0], crop[1]], revised[:, crop[0], crop[1]],
                                        exact_slices=balance_slices == 1)
        assert _components(initial) == _components(revised)
        mid_depths = np.arange(15., 25.1, 2.5)
        before_mid = reslice_labels(initial, z, mid_depths)
        after_mid = reslice_labels(revised, z, mid_depths)
        before_focal = reslice_labels(initial, z, FOCAL_DEPTHS)
        after_focal = reslice_labels(revised, z, FOCAL_DEPTHS)
        np.testing.assert_array_equal(after_focal, after_mid[::len(mid_depths)-1])
        before_l = before_focal[:, crop[0], crop[1]]
        after_l = after_focal[:, crop[0], crop[1]]
        old_light = _light(initial, z, pixel, optics, groups, gains)
        new_light = _light(revised, z, pixel, optics, groups, gains)
        if gain is None:
            # Preserve the recorded calibrated render; estimate only the scalar
            # converting the optical difference to the baseline's ADU scale.
            simulated = _band(old_light)[:, crop[0], crop[1]]
            observed = _band(baseline)[:, crop[0], crop[1]]
            gain = np.sum(simulated * observed, axis=(1, 2)) / np.sum(simulated**2, axis=(1, 2))
        difference = gain[:, None, None] * _band(new_light - old_light)
        frame = np.rint(np.clip(baseline + difference, 0, 65535)).astype(np.uint16)
        write_ome(output / f'{name}_after.ome.tif', frame[:, crop[0], crop[1]], Acquisition(2,15.,10.), pixel)
        np.testing.assert_array_equal(tifffile.imread(output / f'{name}_after.ome.tif'), frame[:, crop[0], crop[1]])
        np.savez_compressed(output / f'{name}_relaxed.npz', labels=revised[:, crop[0], crop[1]],
                            z_positions_um=z, yx_origin_px=origin, pixel_yx_um=pixel)
        fig, axes = plt.subplots(4, 3, figsize=(10.5, 13.), layout='constrained')
        measured = []
        for i, depth in enumerate(FOCAL_DEPTHS):
            items = [('Zenodo / Cellpose', real[i][crop], reference[i][crop]),
                     ('Было', baseline[i][crop], before_l[i]), ('Стало', frame[i][crop], after_l[i])]
            measured.append({title: contour_statistics(labels, pixel) for title, _, labels in items})
            for j, (title, image, labels) in enumerate(items):
                axes[i*2, j].imshow(image, cmap='gray', vmin=display[0], vmax=display[1], interpolation='nearest')
                axes[i*2, j].set_title(f'{title} · Z = {depth:g} мкм', fontsize=10)
                axes[i*2, j].axis('off')
                _plot_stage(axes[i*2+1, j], labels, pixel, '', palette)
        fig.savefig(output / f'{name}_comparison.png', dpi=144)
        plt.close(fig)
        if name == 'fit':
            _overlay_contacts(output, before_l, after_l, pixel, baseline[:, crop[0], crop[1]])
            fig, axes = plt.subplots(2, len(mid_depths), figsize=(13.5, 5.5), layout='constrained')
            for row, labels, title in zip(axes, (before_mid, after_mid), ('Было', 'Стало')):
                for ax, frame, depth in zip(row, labels, mid_depths):
                    _plot_stage(ax, frame[crop], pixel, f'{title} · Z = {depth:g}', palette)
            fig.savefig(output / 'intermediate_z.png', dpi=145)
            plt.close(fig)
        report['fragments'][name] = {
            'yx_origin_px': origin.tolist(), 'paired_exchanges': swaps, 'changed_voxels': int(np.count_nonzero(initial!=revised)),
            'occupied_footprint_identical': True, 'free_boundary_identical': True,
            'volume_change_voxels_per_id_max': 0, 'components_identical': True,
            'slice_area_change_pixels_per_id_max': max_area_delta,
            'visible_id_counts': [int(np.unique(p[p>0]).size) for p in after_l],
            'intermediate_visible_counts': {str(d): int(np.unique(p[p>0]).size)
                                            for d, p in zip(mid_depths, after_mid[:, crop[0], crop[1]])},
            'contour_metrics_at_15_and_25_um': measured,
            'z_neighbor_change_p90_before_after': [float(np.percentile(_z_changes(a[:, crop[0], crop[1]]),90))
                                                  for a in (initial, revised)],
            'shared_depth_masks_equal': True,
        }
    report['frozen_optical_gain_adu'] = gain.tolist()
    (output / 'relaxation_metrics.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--relax', action='store_true', help='Relax previously prepared fragments')
    parser.add_argument('--sigma-um', type=float, default=.65)
    parser.add_argument('--band-um', type=float, default=.63)
    parser.add_argument('--sweeps', type=int, default=3)
    parser.add_argument('--balance-slices', type=int, default=1)
    options = parser.parse_args()
    if options.relax:
        experiment(options.base, options.output, options.sigma_um, options.band_um, options.sweeps,
                   options.balance_slices)
    else:
        prepare(options.base, options.output)
