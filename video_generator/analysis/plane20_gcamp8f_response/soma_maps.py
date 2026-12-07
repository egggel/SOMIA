"""Reconstruct per-soma optical contributions from a saved synthetic scene."""

import json

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import csr_matrix

from simcalc_zebrafish_pipeline.soma_shell_model import shell_patch
from training.plane20.generate_median import light_fields
from training.plane20.photometry import cell_amplitudes, effective_blur
from training.plane20.soma_growth import light_reaches


def soma_maps(scene, profile):
    config = json.loads(str(profile['median_config']))
    shape = scene['image'].shape
    centers = scene['centers']
    field, brightness, angular, mixture = light_fields(shape, len(centers), config, int(scene['seed']))
    amplitudes = cell_amplitudes(field, centers, config.get('gain_field_sd', .55),
                                 config.get('gain_jitter_sd', .35), brightness)
    angular *= config.get('angular_sd', .5)
    # Use the saved growth boundary; never grow or replace the scene's masks here.
    radial_scale = light_reaches(scene['growth_reach']) if 'growth_reach' in scene else None
    distance = distance_transform_edt(profile['neuron_support'])
    gain = profile['normalizer']*np.clip(distance/2,0,1)
    gain *= config['amplitude']*config.get('shell_flux', .36)/(config['width']*config['peak'])
    values, columns, offsets = [], [], [0]
    for cell, center in enumerate(centers):
        origin, kernel, _ = shell_patch(
            center,scene['major_axis_px'][cell],scene['minor_axis_px'][cell],
            scene['orientation_deg'][cell],True,config.get('core_fill', 0.),config.get('blur_px', .6),
            peak_radius=config['peak'],width=config['width'],angular_coefficients=angular[cell],
            core_power=config.get('core_power', 8),
            radial_scale=None if radial_scale is None else radial_scale[cell],
        )
        end = origin+kernel.shape
        low, high = np.maximum(0,origin-8), np.minimum(shape,end+8)
        first, last = np.maximum(0,origin), np.minimum(shape,end)
        roi = tuple(slice(a,b) for a,b in zip(low,high))
        patch = tuple(slice(a,b) for a,b in zip(first-origin,last-origin))
        local = tuple(slice(a,b) for a,b in zip(first-low,last-low))
        padded = np.zeros(tuple(high-low),np.float32)
        padded[local] = kernel[patch]*amplitudes[cell]
        light = (padded if mixture is None else effective_blur(padded,.2,.8,mixture[roi]))*gain[roi]
        y,x = np.nonzero(light)
        values.append(light[y,x].astype(np.float32))
        columns.append((y+low[0])*shape[1]+x+low[1])
        offsets.append(offsets[-1]+len(y))
    return csr_matrix((np.concatenate(values),np.concatenate(columns),offsets),
                      shape=(len(centers),int(np.prod(shape))))
