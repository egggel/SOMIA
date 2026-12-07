"""Compatibility with scenes and light profiles produced by SOMIA's static stage."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.ndimage import distance_transform_edt

from training.plane20.generate_median import light_fields, light_strength, render_somas
from training.plane20.photometry import effective_blur
from video_generator.analysis.plane20_gcamp8f_response.soma_maps import soma_maps


class SomaMapsTests(unittest.TestCase):
    def fixture(self, *, grow, spatial_blur):
        shape = (80, 96)
        allowed = np.ones(shape, bool)
        allowed[:4] = allowed[-4:] = False
        allowed[:, :4] = allowed[:, -4:] = False
        centers = np.array([[40., 40.], [40., 50.]])
        geometry = dict(major_axis_px=np.array([16., 16.]), minor_axis_px=np.array([12., 12.]),
                        orientation_deg=np.array([0., 15.]))
        config = dict(width=.17, peak=.82, amplitude=.65, shell_flux=.29,
                      core_fill=.35, core_power=4, blur_px=1.1,
                      angular_modes=1, angular_sd=.23, gain_length=11.,
                      gain_field_sd=.31, gain_jitter_sd=.14,
                      grow_somas=grow, spatial_blur=spatial_blur)
        seed = 37
        settings = dict(amplitude_cv=.2)
        field, brightness, coefficients, mixture = light_fields(shape, len(centers), config, seed)
        amplitudes = light_strength(field, centers, config, brightness)
        rendered = render_somas(allowed, centers, geometry, config, settings, seed,
                               amplitudes, coefficients)
        normalizer = np.full(shape, 130., np.float32)
        edge = np.clip(distance_transform_edt(allowed)/2, 0, 1)
        signal = rendered['signal']
        if mixture is not None:
            signal = effective_blur(signal, .2, .8, mixture)
        expected = signal*normalizer*edge*config['amplitude']
        scene = dict(image=np.rint(expected).astype(np.uint16), centers=centers, seed=np.uint64(seed),
                     **geometry, **{key: rendered[key] for key in
                                    ('instance_offsets', 'instance_pixel_index')})
        if grow:
            scene['growth_reach'] = rendered['growth_reach']
        profile = dict(median_config=np.array(json.dumps(config)), neuron_support=allowed,
                       normalizer=normalizer)
        return scene, profile, expected, (config, settings, amplitudes, coefficients, mixture, edge)

    def test_saved_grown_scene_matches_static_soma_light(self):
        scene, profile, expected, _ = self.fixture(grow=True, spatial_blur=False)
        self.assertLess(float(scene['growth_reach'].min()), .9)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'scene.npz'
            np.savez_compressed(path, **scene)
            with np.load(path, allow_pickle=False) as saved:
                maps = soma_maps(saved, profile)
        np.testing.assert_allclose(np.asarray(maps.sum(axis=0)).reshape(expected.shape), expected,
                                   rtol=3e-6, atol=1e-4)
        ellipse = {key: value for key, value in scene.items() if key != 'growth_reach'}
        self.assertGreater(float(abs(maps-soma_maps(ellipse, profile)).sum()), float(maps.sum())*.05)

    def test_saved_ellipses_honor_profile_and_spatial_blur(self):
        scene, profile, expected, _ = self.fixture(grow=False, spatial_blur=True)
        maps = soma_maps(scene, profile)
        np.testing.assert_allclose(np.asarray(maps.sum(axis=0)).reshape(expected.shape), expected,
                                   rtol=3e-6, atol=1e-4)

    def test_activity_rows_follow_the_saved_grown_somas(self):
        scene, profile, _, recipe = self.fixture(grow=True, spatial_blur=True)
        config, settings, amplitudes, coefficients, mixture, edge = recipe
        masks_before = scene['instance_pixel_index'].copy()
        maps = soma_maps(scene, profile)
        shape = scene['image'].shape
        for cell in range(len(scene['centers'])):
            pixels = scene['instance_pixel_index'][scene['instance_offsets'][cell]:
                                                    scene['instance_offsets'][cell+1]]
            owners = np.full(shape, -1, np.int32)
            owners.ravel()[pixels] = 0
            geometry = {key: scene[key][cell:cell+1] for key in
                        ('major_axis_px', 'minor_axis_px', 'orientation_deg')}
            rendered = render_somas(profile['neuron_support'], scene['centers'][cell:cell+1],
                                    geometry, config, settings, int(scene['seed']),
                                    amplitudes[cell:cell+1], coefficients[cell:cell+1],
                                    growth=(owners, scene['growth_reach'][cell:cell+1]))
            expected = effective_blur(rendered['signal'], .2, .8, mixture)
            expected *= profile['normalizer']*edge*config['amplitude']
            np.testing.assert_allclose(maps[cell].toarray().reshape(shape), expected,
                                       rtol=3e-6, atol=1e-4)
        np.testing.assert_array_equal(scene['instance_pixel_index'], masks_before)


if __name__ == '__main__':
    unittest.main()
