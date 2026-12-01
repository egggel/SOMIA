"""Match broad illumination and spatial contrast on a synthetic optical slice."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter as smooth, distance_transform_edt
from scipy.ndimage import maximum_filter, minimum_filter, grey_closing
import tifffile

from simcalc_zebrafish_pipeline.generate_volume import write_ome
from simcalc_zebrafish_pipeline.generate_zenodo import read_reference
from simcalc_zebrafish_pipeline.volume import Acquisition
from tools.refine_zenodo_article_corridor import CROPS


def match_light(raw, reference):
    # Both frames share anatomy. Use only coarse fields from the reference.
    scales = (.9, 2.4, 5., 12.)
    result = smooth(reference, scales[-1])
    real_high, synth_high = reference, raw
    for scale in scales:
        real_low, synth_low = smooth(reference, scale), smooth(raw, scale)
        band = synth_high - synth_low
        real_power = smooth((real_high - real_low)**2, 14.)
        synth_power = smooth(band**2, 14.)
        gain = np.clip(np.sqrt((real_power + 1.) / (synth_power + 1.)), .15, 5.)
        result += gain * band
        real_high, synth_high = real_low, synth_low
    return result


def instance_edge(labels):
    inside = labels > 0
    # Compute distances to each instance boundary, including contacts.
    edge = np.zeros_like(inside)
    for axis in (0, 1):
        for offset in (-1, 1):
            edge |= labels != np.roll(labels, offset, axis=axis)
    return edge


def profile(frame, labels):
    inside = labels > 0
    radius = distance_transform_edt(~instance_edge(labels) & inside)
    return [round(float(np.median(frame[m])), 1) for m in
            (inside & (radius >= 4), inside & (radius <= 1), ~inside)]


def adjust_tissue(frame, ref, labels, ref_labels, wall, rng):
    # Estimate the local background at the same distance from an outline.
    gaps = distance_transform_edt(labels == 0)
    ref_gaps = distance_transform_edt(ref_labels == 0)
    correction = np.zeros_like(frame)
    total = np.zeros_like(frame)
    for radius, spread in ((1., 1.), (3.5, 1.5), (7., 2.5), (12., 3.5)):
        averages = []
        for image, distances in ((ref, ref_gaps), (frame, gaps)):
            weights = ((wall > 0) * (distances > 0)
                       * np.exp(-.5*((distances-radius)/spread)**2)).astype(np.float32)
            mass = smooth(weights, 18.)
            mean = smooth(weights*image, 18.)/np.maximum(mass, 1.e-6)
            averages.append((mean, mass))
        (target, observed), (current, simulated) = averages
        confidence = np.clip(np.minimum(observed, simulated)/.04, 0., 1.)
        w = np.exp(-.5*((gaps-radius)/spread)**2).astype(np.float32)
        correction += w*confidence*np.clip(target-current, -30., 85.)
        total += w
    fade = np.clip((wall+3.)/5., 0., 1.) * np.clip((18.-gaps)/6., 0., 1.)
    gap_weight = smooth(np.clip(gaps/2., 0., 1.), .9)
    adjusted = frame + fade*gap_weight*correction/np.maximum(total, .01)

    # Break up overly even arcs with band-limited variation at cellular scales.
    field = rng.standard_normal(frame.shape).astype(np.float32)
    detail = smooth(field, 1.1) - smooth(field, 3.8)
    detail /= detail.std()
    measured = ref - smooth(ref, 3.)
    amplitude = np.sqrt(smooth(measured**2, 13.))
    rim = smooth(instance_edge(labels).astype(np.float32), 1.6)
    return adjusted + .32*amplitude*detail*fade*np.clip(2.5*rim, .22, 1.)*np.exp(-.5*(gaps/4.)**2)


def corridor_texture(frame, reference, labels, ref_labels, wall, rng):
    # Fit the low-frequency background only on pixels outside annotated somas.
    # Pool over several cells so that contours from the reference cannot enter.
    gap = distance_transform_edt(labels == 0)
    ref_gap = distance_transform_edt(ref_labels == 0)
    target_bg = np.clip(ref_gap / 3., 0., 1.).astype(np.float32)
    model_bg = np.clip(gap / 3., 0., 1.).astype(np.float32)

    def average(values, weights, scale):
        mass = smooth(weights, scale)
        return smooth(values*weights, scale) / np.maximum(mass, .002)

    border = np.clip((36.-wall)/14., 0., 1.)
    border *= border*(3.-2.*border)
    sigma = 10.
    reliability = np.clip(np.minimum(smooth(target_bg, sigma), smooth(model_bg, sigma))/.12, 0., 1.)
    # Around the wall the mean changes sharply across its normal. Estimate
    # a separate offset for each distance band to avoid mixing dark lumen
    # and bright shoulders within the same spatial window.
    shifts = np.zeros_like(frame)
    weights = np.zeros_like(frame)
    for position in range(-24, 43, 6):
        group = np.exp(-.5*((wall-position)/4.)**2)
        original = target_bg*group
        synthetic = model_bg*group
        confidence = np.clip(np.minimum(smooth(original, sigma), smooth(synthetic, sigma))/.035, 0., 1.)
        offset = average(reference, original, sigma)-average(frame, synthetic, sigma)
        shifts += group*confidence*np.clip(offset, -85., 110.)
        weights += group
    frame = frame + border*smooth(model_bg, .9)*shifts/np.maximum(weights, .01)
    # Smooth the sharp synthetic outlines near the wall. Replace the missing
    # background variation with independent bands at the observed amplitudes.
    frame = frame + border*.68*(smooth(frame, 1.55)-frame)
    field = rng.standard_normal(frame.shape).astype(np.float32)
    for fine, coarse in ((.55, 1.5), (1.5, 3.5), (3.5, 7.5)):
        real_band = smooth(reference, fine)-smooth(reference, coarse)
        model_band = smooth(frame, fine)-smooth(frame, coarse)
        target_power = average(real_band**2, target_bg, 13.)
        model_power = average(model_band**2, model_bg, 13.)
        texture = smooth(field, fine)-smooth(field, coarse)
        texture /= texture.std()
        amplitude = np.sqrt(np.maximum(1.35*target_power-.85*model_power, 0.))
        wall_fade = .3 + .7*np.clip((wall+6.)/9., 0., 1.)
        frame += border*wall_fade*reliability*(.45+.95*smooth(model_bg, 1.))*texture*amplitude
        field = rng.standard_normal(frame.shape).astype(np.float32)
    return frame


def intercellular_light(frame, reference, labels, ref_labels, wall):
    # At contacts, spread the surrounding light into narrow intercellular
    # shadows. Exclude soma interiors and the lumen of the dark corridor.
    yy, xx = np.ogrid[-14:15, -14:15]
    nearby = xx**2 + yy**2 <= 14**2
    highest = maximum_filter(labels, footprint=nearby)
    lowest = minimum_filter(np.where(labels > 0, labels, labels.max()+1), footprint=nearby)
    between = smooth((lowest < highest).astype(np.float32), 1.8)
    gap = distance_transform_edt(labels == 0)
    interior = distance_transform_edt(~instance_edge(labels) & (labels > 0))
    near_gap = smooth(np.clip(gap / 2., 0., 1.), 1.5)
    gate = between * near_gap * np.exp(-.5*(interior/1.8)**2)
    gate *= np.clip((wall+3.)/5., 0., 1.)
    # Coarse illumination from Zenodo, fine structure from the synthetic frame.
    base = smooth(frame, 1.1)
    shoulder = grey_closing(base, footprint=(xx**2 + yy**2 <= 8**2))
    diffuse = .65*shoulder + .35*smooth(reference, 9.)
    samples = (np.clip(distance_transform_edt(ref_labels == 0)-1., 0., 1.)
               * np.clip((wall+2.)/4., 0., 1.)).astype(np.float32)
    mass = smooth(samples, 15.)
    observed = smooth(reference*samples, 15.) / np.maximum(mass, .002)
    added = np.clip(np.minimum(diffuse, observed)-base, 0., 95.)
    # Limit the adjustment where existing gaps already match reference brightness.
    from scipy.interpolate import RegularGridInterpolator
    grid = [np.unique(np.r_[np.arange(0, n, 40), n-1]) for n in frame.shape]
    budget = np.zeros(tuple(map(len, grid)), dtype=np.float32)
    tissue = wall > -2.
    observed_gap = (samples > .9) & tissue & (smooth((ref_labels>0).astype(np.float32),12.)>.28)
    synthetic_gap = (gap > 2.) & tissue & (smooth((labels>0).astype(np.float32),12.)>.28)
    for iy, y in enumerate(grid[0]):
        for ix, x in enumerate(grid[1]):
            roi = np.s_[max(0,y-54):y+55, max(0,x-54):x+55]
            orig = reference[roi][observed_gap[roi]]
            synth = frame[roi][synthetic_gap[roi]]
            if min(orig.size, synth.size) >= 20:
                budget[iy,ix] = max(0., np.median(orig)-np.median(synth))
    cap = RegularGridInterpolator(tuple(grid),budget)(tuple(np.indices(frame.shape)))
    added = np.minimum(added, 1.4*cap)
    # Keep the accepted stem crop as a fixed control, tapering outside its edges.
    editable = np.ones(labels.shape, dtype=bool)
    editable[CROPS[1]] = False
    taper = np.clip(distance_transform_edt(editable)/14., 0., 1.)
    return frame + gate*taper*added


def run(backup, source, output, previous=None, refine_tissue=False, refine_background=False, fill_gaps=False):
    output.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((backup/'source/summary.json').read_text())
    refs, masks, pixel, step, _, _ = read_reference(Path(metadata['reference']))
    with np.load(backup/'scene/corridor.npz') as data:
        walls = data['native_signed_distance_px']
    report = {}
    for idx, depth in ((1, 15), (2, 25)):
        ref = refs[idx].astype(np.float32)
        raw = tifffile.imread(source/f'z{depth}_corridor.ome.tif').astype(np.float32)
        with np.load(source/f'z{depth}/clean_signal.npz') as data:
            labels = data['focal_labels']
        # Emission close to cell contacts is shared optically by both sides.
        # Integrate the boundary signal through depth using the article PSF.
        with np.load(source/f'slab_z{depth}.npz') as slab:
            axial = np.exp(-.5*((slab['z_positions_um']-depth)/.70)**2)
            ridge = np.zeros_like(raw)
            for section, w in zip(slab['labels'], axial/axial.sum()):
                if w > 1e-5:
                    distance = distance_transform_edt(~instance_edge(section))
                    ridge += w * np.exp(-.5*(distance/1.35)**2)
        rng = np.random.default_rng(44+depth)
        texture = smooth(rng.standard_normal(raw.shape).astype(np.float32), 3.2)
        texture /= texture.std()
        envelope = smooth(raw, 6.)
        emission = raw - envelope
        raw_detail = (envelope + .65*emission
                      + 14.*smooth(ridge*(1.+.38*np.tanh(texture)), .85))
        candidate = match_light(raw_detail, ref)
        # Preserve the original background at the outer edge of the modeled tissue.
        support = smooth((labels > 0).astype(np.float32), 10.)
        weight = np.clip(support/.08, 0., 1.)
        wall = walls[idx]
        # Include the dark corridor even at its widest point.
        weight = np.maximum(weight, (wall < 0.).astype(np.float32))
        blended = raw + weight*(candidate-raw)
        # Match the transverse brightness profile along the anatomical corridor.
        anchors = np.arange(-20., 16., 2.)
        offsets = []
        for center in anchors:
            band = np.abs(wall-center) < 1.
            offsets.append(np.median(ref[band])-np.median(blended[band]) if band.any() else 0.)
        blended += np.interp(wall, [*anchors, 24.], [*offsets, 0.])
        if refine_tissue:
            blended = adjust_tissue(blended, ref, labels, masks[idx], wall, rng)
        if refine_background:
            blended = corridor_texture(blended, ref, labels, masks[idx], wall, rng)
        if fill_gaps:
            blended = intercellular_light(blended, ref, labels, masks[idx], wall)
        result = np.rint(np.clip(blended, 0, 65535)).astype(np.uint16)
        target = output/f'z{depth}.ome.tif'
        write_ome(target, result[None], Acquisition(1, depth, step), pixel)
        np.testing.assert_array_equal(tifffile.imread(target), result)
        prior = tifffile.imread(previous/f'z{depth}.ome.tif') if previous else raw
        frames = (ref, prior, result)
        fig, axes = plt.subplots(4, 3, figsize=(9.4, 12.), layout='constrained')
        for col, frame in enumerate(frames):
            axes[0,col].set_title(('Zenodo','Предыдущая версия','Новая версия')[col])
            for ax, region in zip(axes[:,col], (np.s_[:,:], *CROPS, np.s_[486:614,553:681])):
                ax.imshow(frame[region], cmap='gray', vmin=9922, vmax=10586, interpolation='nearest')
                ax.axis('off')
        fig.suptitle(f'Глубина {depth} мкм · общая шкала 9922–10586 ADU')
        fig.savefig(output/f'comparison_z{depth}.png', dpi=150)
        plt.close(fig)
        bands = [wall < -8, (wall >= -8) & (wall < -4), (wall >= -4) & (wall < 0),
                 (wall >= 0) & (wall < 4), (wall >= 4) & (wall < 8)]
        report[depth] = dict(wall_medians=[[float(np.median(f[b])) for b in bands] for f in frames],
                             soma_profile=[profile(f, m) for f,m in zip(frames,(masks[idx],labels,labels))])
    (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('backup', 'source', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--refine-tissue', action='store_true')
    parser.add_argument('--refine-background', action='store_true')
    parser.add_argument('--fill-gaps', action='store_true')
    parser.add_argument('--previous', type=Path, help='Compare the tissue refinement with a prior run')
    args = parser.parse_args()
    run(args.backup,args.source,args.output,args.previous,args.refine_tissue,args.refine_background,args.fill_gaps)
