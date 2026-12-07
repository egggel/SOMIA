"""Separate soma-local fluorescence from diffuse illumination and detector grain."""
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, grey_opening

from training.plane20.photometry import correlated_noise
from soma_background import static_background

HALO_SIGMA = 5.
HALO_FRACTION = .45
GLOW_CLEARANCE = 8.
GLOW_FADE = 10.


def halo_light(signal, *, spatial_scale=1., sigma_px=HALO_SIGMA, fraction=HALO_FRACTION):
    if fraction == 0:
        return np.zeros_like(signal)
    width = tuple(np.broadcast_to(np.asarray(sigma_px, dtype=float) * spatial_scale, (2,)))
    sigma = (0., *width) if signal.ndim == 3 else width
    return fraction * gaussian_filter(signal, sigma)


def optical_layers(scene, profile, reference, maps, glow_strength, *, spatial_scale=1.,
                   halo_sigma_px=HALO_SIGMA, halo_fraction=HALO_FRACTION, soma_background=None):
    shape = scene['image'].shape
    static = np.asarray(maps.sum(axis=0)).reshape(shape)
    ceiling = max(1., float(np.quantile(reference, .999) - np.median(reference)))
    scale = np.minimum(1, ceiling / np.maximum(static, 1))
    maps = maps.multiply(scale.ravel()).tocsr()
    soma = np.asarray(maps.sum(axis=0)).reshape(shape)
    halo = halo_light(soma, spatial_scale=spatial_scale, sigma_px=halo_sigma_px, fraction=halo_fraction)
    options = dict(halo_sigma_px=(np.asarray(halo_sigma_px)*spatial_scale).tolist(),
                   halo_integrated_fraction=halo_fraction,
                   background_glow_strength=glow_strength, soma_pixel_cap_adu=ceiling,
                   static_halo_p95_adu=float(np.quantile(halo, .95)))
    if soma_background is not None:
        tissue, glow = static_background(soma, profile['tissue'], soma_background)
        options.update(soma_background=soma_background, scattered_baseline_mean_adu=float(glow.mean()))
    else:
        soma_mask = np.bincount(scene['instance_pixel_index'], minlength=np.prod(shape)).reshape(shape) > 0
        distance = distance_transform_edt(~soma_mask)
        envelope = profile['median_envelope'].astype(np.float32)
        opening = 2 * round(20 * spatial_scale) + 1
        tissue = gaussian_filter(grey_opening(envelope, size=(opening, opening)), 6 * spatial_scale)
        clearance = GLOW_CLEARANCE * spatial_scale
        fade = GLOW_FADE * spatial_scale
        glow_weight = np.clip((distance - clearance) / fade, 0, 1)
        glow = glow_strength * np.maximum(envelope - tissue, 0) * glow_weight
        assert not np.any(glow[distance <= clearance])
        options.update(background_glow_clearance_px=clearance, background_glow_fade_px=fade,
                       background_glow_max_near_soma_adu=float(glow[distance <= clearance].max()),
                       background_glow_mean_outside_adu=float(glow[distance > clearance].mean())
                       if np.any(distance > clearance) else 0.)
    return maps, (tissue, glow, soma, halo), options


def add_optical_noise(frame, halo, levels, estimates, base_seed, halo_seed):
    # The recorded intensity-to-noise curve gives the total variance. The
    # incremental variance from soma-scattered light forms the local grain.
    total = np.interp(frame, levels, estimates)
    background = np.interp(frame - np.maximum(halo, 0), levels, estimates)
    extra = np.sqrt(np.maximum(total**2 - background**2, 0))
    base_unit, _ = correlated_noise(frame.shape, base_seed)
    halo_unit, _ = correlated_noise(frame.shape, halo_seed)
    return base_unit * background, halo_unit * extra
