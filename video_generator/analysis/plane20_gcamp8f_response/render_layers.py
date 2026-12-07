"""Reconstruct the static and time-varying layers of a video render."""
from functools import partial
import json

import matplotlib
matplotlib.use('Agg')
import numpy as np
import tifffile

from glare import redistribute_glare
from paths import PROFILE
from render_recorded_bank import REFERENCE_MEDIAN
from soma_maps import soma_maps
from optical_layers import HALO_FRACTION, HALO_SIGMA, add_optical_noise, halo_light, optical_layers
from soma_background import spread_background
from spatial_amplitude import plane20_reference
from spatial_baseline import calibrate_baseline
from training.plane20.photometry import correlated_noise


def prepare_render(directory):
    meta = json.loads((directory / 'generation.json').read_text())
    with np.load(directory / meta['scene'], allow_pickle=False) as arrays:
        scene = dict(arrays)
    with np.load(directory / meta.get('profile', PROFILE), allow_pickle=False) as arrays:
        profile = dict(arrays)
    maps = soma_maps(scene, profile)
    original = scene['image'].astype(np.float32)
    reference_path = directory / meta.get('reference_median', REFERENCE_MEDIAN)
    reference_median = tifffile.imread(reference_path)
    optics = meta.get('optical_layers')
    spread_light = halo_light

    base = original.copy()
    if meta['spatial_baseline'] is not None:
        with np.load(directory / meta['bank']) as bank:
            reference_centers = bank['centers_yx'][plane20_reference(bank, meta.get('reference_plane', 20))]
        base, _, _ = calibrate_baseline(base, reference_median, scene['centers'], reference_centers, maps)
    light = np.asarray(maps.sum(axis=0)).reshape(base.shape)
    static_soma = np.clip(light, 0, original)
    diffuse = original - static_soma
    glare = np.zeros_like(base)
    halo_static = None
    if optics is not None:
        sigma = optics.get('halo_sigma_px', HALO_SIGMA)
        fraction = optics.get('halo_integrated_fraction', HALO_FRACTION)
        maps, parts, _ = optical_layers(scene, profile, reference_median, maps,
                                        optics['background_glow_strength'],
                                        halo_sigma_px=sigma, halo_fraction=fraction,
                                        soma_background=optics.get('soma_background'))
        spread_light = partial(halo_light, sigma_px=sigma, fraction=fraction)
        diffuse, glare, static_soma, halo_static = parts
        base = sum(parts)
    elif meta['glare'] is not None:
        with np.load(reference_path.parent / 'masks/instances.npz') as masks:
            base, config, removed, added = redistribute_glare(
                base, reference_median, masks['instance_pixel_index'], profile['tissue'].astype(bool),
                maps, meta['glare']['reduction_fraction'], meta['display_white_adu'], return_layers=True)
        original_glare = np.maximum(diffuse - config['diffuse_threshold_adu'], 0)
        diffuse -= original_glare
        glare = np.maximum(original_glare - removed, 0)
        static_soma = static_soma + added

    tone = meta['photometry']
    x, y = np.array(tone['mapping_input_adu']), np.array(tone['mapping_output_adu'])
    pivot = tone.get('moment_pivot_adu', 150.)
    def calibrated(values):
        mapped = values + np.interp(values, x, y - x)
        return (pivot + (mapped - pivot) * tone['fitted_moment_gain'] + tone['fitted_moment_offset_adu']).astype(np.float32)

    background_alone = calibrated(diffuse + glare)
    base = calibrated(base)
    corrections = base.astype(np.float64) - diffuse - glare - static_soma
    if halo_static is not None:
        corrections -= halo_static
    with np.load(directory / 'activity.npz') as arrays:
        light_traces = np.maximum(1 + arrays['dff'], 0)
    modulation = (light_traces / np.median(light_traces, axis=0) - 1).astype(np.float32)
    rng = np.random.default_rng(meta['detector_noise']['seed'])
    seeds = rng.integers(2**32, size=len(light_traces))
    halo_seeds = rng.integers(2**32, size=len(light_traces))
    mask = np.bincount(scene['instance_pixel_index'], minlength=base.size).reshape(base.shape) > 0
    return dict(meta=meta, base=base, maps=maps, diffuse=diffuse, glare=glare, soma=static_soma,
                corrections=corrections, halo_static=halo_static, modulation=modulation,
                seeds=seeds, halo_seeds=halo_seeds, mask=mask, background_alone=background_alone,
                spread_light=spread_light)


def render_layers(state, source_index):
    base = state['base']
    activity = (state['modulation'][source_index] @ state['maps']).reshape(base.shape)
    clean = activity + base
    model = (state['meta'].get('optical_layers') or {}).get('soma_background')
    broad = spread_background(activity, model['sigma_yx_px']) if model else 0.
    clean += broad
    config = state['meta']['detector_noise']
    seed = state['seeds'][source_index]
    halo, halo_noise = None, None
    if state['halo_static'] is not None:
        halo_delta = state['spread_light'](activity)
        halo = state['halo_static'] + halo_delta
        clean += halo_delta
        halo_seed = state['halo_seeds'][source_index]
        noise, halo_noise = add_optical_noise(clean, halo, config['intensity_adu'],
                                             config['sigma_adu'], seed, halo_seed)
    else:
        unit, _ = correlated_noise(base.shape, seed)
        noise = unit * np.interp(clean, config['intensity_adu'], config['sigma_adu'])
    synthetic = clean + noise
    total = (state['diffuse'].astype(np.float64) + state['glare'] + state['soma'] +
             activity + broad + noise + state['corrections'])
    if halo is not None:
        total += halo + halo_noise
        synthetic += halo_noise
    np.testing.assert_allclose(synthetic, total, atol=.01, rtol=1e-6)
    return synthetic, activity, noise, halo, halo_noise


def display_values(frame, black, white, transpose=True):
    oriented = frame.T if transpose else frame
    scaled = np.round((oriented.astype(np.float32) - black) * 255 / (white - black))
    return np.clip(scaled, 0, 255).astype(np.uint8)
