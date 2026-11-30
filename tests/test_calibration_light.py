"""Checks for relighting a crop of an already grown scene."""

import json
import unittest

import numpy as np

from calibration_lab.light import LightPreview
from training.plane20.generate_median import extend_mask_light, render_somas


class LightPreviewTests(unittest.TestCase):
    def test_edge_tail_uses_nearest_inside_light_and_keeps_mask_interior(self):
        kernel = np.full((8, 8), 200., dtype=np.float32)
        mask = np.zeros_like(kernel, dtype=bool)
        mask[3:5, 3:5] = True
        kernel[mask] = [10., 20., -1., 40.]
        image = extend_mask_light(kernel, mask, [0., 1.], [.5, .5])
        np.testing.assert_array_equal(image[mask], kernel[mask])
        self.assertEqual(image[2, 3], 5.)
        self.assertEqual(image[4, 2], 0.)
        self.assertEqual(image[1, 3], 0.)

    def test_radial_templates_can_be_clipped_to_exact_grown_mask(self):
        allowed = np.ones((32, 32), dtype=bool)
        owners = np.full(allowed.shape, -1, dtype=int)
        owners[12:21, 13:20] = 0
        centers = np.array([[16., 16.]])
        geometry = dict(major_axis_px=np.array([12.]), minor_axis_px=np.array([10.]),
                        orientation_deg=np.array([0.]))
        radii = np.linspace(0, 1.3, 53)
        templates = radii, np.array([1.3-radii])
        config = dict(peak=.865, width=.29, blur_px=.6)
        extras = dict(growth=(owners, np.ones((1, 64))), radial_templates=templates)
        args = dict(settings={'amplitude_cv': 0.}, seed=1, amplitudes=np.ones(1), coefficients=np.zeros((1, 1, 2)))
        original = render_somas(allowed, centers, geometry, config, **args, **extras)
        clipped = render_somas(allowed, centers, geometry, dict(config, mask_radial_light=True),
                               **args, **extras)
        inside = owners == 0
        self.assertTrue(np.any(original['signal'][~inside] > 0))
        self.assertTrue(np.all(clipped['signal'][~inside] == 0))
        np.testing.assert_array_equal(original['signal'][inside], clipped['signal'][inside])
        np.testing.assert_array_equal(original['instance_pixel_index'], clipped['instance_pixel_index'])

    def test_saved_growth_can_relight_crops_that_exclude_neighboring_centers(self):
        shape = (48, 48)
        reference = np.full(shape, 120, dtype=np.uint16)
        allowed = np.ones(shape, dtype=bool)
        centers = np.array([[24.2, 13.3], [23.7, 20.2], [23.2, 27.1]])
        geometry = dict(major_axis_px=np.full(3, 10.), minor_axis_px=np.full(3, 8.),
                        orientation_deg=np.zeros(3))
        config = dict(grow_somas=True, peak=.8, width=.22, amplitude=1.)
        settings = dict(amplitude_cv=0.)
        seed = 12
        grown = render_somas(allowed, centers, geometry, config, settings, seed,
                             np.ones(3), np.zeros((3, 1, 2)))
        profile = dict(normalizer=1., neuron_support=allowed, median_config=json.dumps(config),
                       settings_json=json.dumps(dict(selected=settings)))
        scene = dict(image=reference, centers=centers, seed=seed, **geometry,
                     **{key: grown[key] for key in ('growth_reach', 'instance_offsets', 'instance_pixel_index')})
        preview = LightPreview(reference, profile, scene, (centers, *geometry.values()), [], 'fixed')
        changed = config | {'width': .5}
        # The center at x=13 lies outside the padded crop starting at x=14,
        # but its broad light still contributes inside the crop.
        crop = (20, 22, 8, 6)
        full = preview.light((0, 0, *shape), changed)
        actual = preview.light(crop, changed)
        np.testing.assert_allclose(actual, full[20:28, 22:28], rtol=1e-6, atol=1e-6)
        result = preview.render(dict(crop=list(crop), settings={'width': .5}))
        self.assertNotEqual(result['images'][1], result['images'][2])

        softened = changed | {'emission_blur_px': .8}
        blurred = preview.light((0, 0, *shape), softened)
        np.testing.assert_allclose(preview.light(crop, softened), blurred[20:28, 22:28], rtol=1e-6, atol=1e-6)
        self.assertLess(float(np.abs(np.diff(blurred, axis=1)).max()),
                        float(np.abs(np.diff(full, axis=1)).max()))
