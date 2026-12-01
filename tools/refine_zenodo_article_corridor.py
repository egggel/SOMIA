"""Refine the outline and background of the saved synthetic corridor."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter
import tifffile

from simcalc_zebrafish_pipeline.generate_volume import write_ome
from simcalc_zebrafish_pipeline.generate_zenodo import read_reference
from simcalc_zebrafish_pipeline.volume import Acquisition
from tools.pack_zenodo_article_masks import interpolate, pack


SHOULDER_WIDTH_PX = 5.
CROPS = (np.s_[262:446,325:509], np.s_[458:642,341:525])


def geometry(source, output, walls, depths, reference, pixel, step):
    output.mkdir(parents=True, exist_ok=False)
    for depth in (15, 25):
        with np.load(source / f'slab_z{depth}.npz') as slab:
            labels = slab['labels']
            z = slab['z_positions_um']
        wall = np.stack([interpolate(walls, depths, value) for value in z])
        narrowed = wall + SHOULDER_WIDTH_PX
        index = round(depth / step - .5)
        shoulder_tissue = gaussian_filter((reference[index] > 0).astype(np.float32), 5.) > .18
        allowed = (wall <= 0.) & (narrowed > 0.) & shoulder_tissue
        labels = pack(labels, allowed, (float(z[1]-z[0]), *pixel), max_reach=1.65,
                      between_somas=False)
        assert not labels[narrowed <= 0.].any()
        np.savez_compressed(output / f'slab_z{depth}.npz', labels=labels, z_positions_um=z,
                            pixel_yx_um=pixel)


def corridor_correction(reference, cellpose, wall, rendered, baseline, cellular_light):
    narrowed = wall + SHOULDER_WIDTH_PX
    samples = (narrowed < 0.) & (cellpose == 0)
    weights = gaussian_filter(samples.astype(np.float32), 3.2)
    filtered = gaussian_filter(np.where(samples, reference, 0.).astype(np.float32), 3.2)
    local_background = np.full(reference.shape, np.median(reference[samples]), dtype=np.float32)
    np.divide(filtered, weights, out=local_background, where=weights > .025)
    phase = np.clip((3. - narrowed) / 5., 0., 1.)
    taper = phase**2 * (3.-2.*phase)
    shoulder = gaussian_filter(reference.astype(np.float32) - rendered, 11.)
    local_light = gaussian_filter(cellular_light, 5.)
    emission_weight = np.clip(cellular_light / np.maximum(local_light, 18.), 0., 2.25)
    shoulder = np.minimum(shoulder, 0.) + np.maximum(shoulder, 0.) * emission_weight
    phase = np.clip((22. - wall) / 19., 0., 1.)
    collar = phase**2 * (3.-2.*phase)
    return taper * (local_background - baseline) + (1. - taper) * collar * shoulder


def finish(backup, source, output, walls, depths, reference, annotations, pixel, step):
    limits = np.percentile(reference[[1,2]], (5.,99.5))
    report = {}
    for depth in (15,25):
        index = round(depth / step - .5)
        wall = interpolate(walls, depths, depth)
        real = reference[index]
        initial = tifffile.imread(backup / f'z{depth}/full_3d.ome.tif')
        packed = tifffile.imread(source / f'z{depth}/full_3d.ome.tif')
        result_folder = output / f'z{depth}'
        narrower = tifffile.imread(result_folder / 'full_3d.ome.tif')
        baseline = json.loads((result_folder / 'summary.json').read_text())['background_offset_adu']
        with np.load(result_folder / 'clean_signal.npz') as data:
            labels = data['focal_labels']
            cellular_light = data['full_3d']
        delta = corridor_correction(real, annotations[index], wall, narrower, baseline, cellular_light)
        corrected = np.rint(np.clip(narrower.astype(np.float32) + delta, 0, 65535)).astype(np.uint16)
        np.testing.assert_array_equal(corrected[wall >= 22.], narrower[wall >= 22.])
        path = output / f'z{depth}_corridor.ome.tif'
        write_ome(path, corrected[None], Acquisition(1, depth, step), pixel)
        np.testing.assert_array_equal(tifffile.imread(path), corrected)

        frames = (real, initial, packed, corrected)
        fig, axes = plt.subplots(3,4,figsize=(13.2, 9.0),layout='constrained')
        titles = ('Zenodo', 'Версия статьи', 'Предыдущее уплотнение', 'Уже коридор и темнее фон')
        for col, (title, frame) in enumerate(zip(titles, frames)):
            axes[0,col].set_title(title)
            for ax, image in zip(axes[:,col], (frame, *(frame[crop] for crop in CROPS))):
                ax.imshow(image, cmap='gray', vmin=limits[0], vmax=limits[1], interpolation='nearest')
                ax.axis('off')
        fig.suptitle(f'Z = {depth} мкм')
        fig.savefig(output / f'comparison_z{depth}.png', dpi=145)
        plt.close(fig)
        deep = wall < -8.
        released = (wall <= 0.) & (wall > -SHOULDER_WIDTH_PX)
        assert not labels[wall <= -SHOULDER_WIDTH_PX].any()
        report[depth] = dict(center_median_adu=[float(np.median(frame[deep])) for frame in frames],
                             participants=['Zenodo', 'article', 'packed', 'refined'],
                             shoulder_median_adu=[float(np.median(frame[released])) for frame in frames],
                             labels_in_released_area=int(np.count_nonzero(labels[released])),
                             visible_ids=int(np.count_nonzero(np.unique(labels))),
                             released_area_um2=float(released.sum()*np.prod(pixel)))
    (output / 'corridor_report.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('geometry', 'finish'))
    for name in ('backup', 'source', 'output'):
        parser.add_argument(f'--{name}', required=True, type=Path)
    args = parser.parse_args()
    meta = json.loads((args.backup / 'source/summary.json').read_text())
    reference, annotations, pixel, step, _, _ = read_reference(Path(meta['reference']))
    with np.load(args.backup / 'scene/corridor.npz') as data:
        depths = data['native_z_positions_um']
        walls = data['native_signed_distance_px']
    if args.stage == 'geometry':
        geometry(args.source, args.output, walls, depths, annotations, pixel, step)
    else:
        finish(args.backup, args.source, args.output, walls, depths, reference, annotations, pixel, step)
