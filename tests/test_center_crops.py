"""Center windows should sample tissue across the image, including dim tissue."""
import unittest

import numpy as np

from calibration_lab.center_crops import suggest_center_crops


class CenterCropTests(unittest.TestCase):
    def regions(self, shape):
        return dict(format='region-flood-v3', connectivity=4,
                    points=[dict(x=0, y=0, threshold=105., enabled=True)])

    def test_wide_recording_samples_both_dim_and_bright_tissue(self):
        image = np.full((256, 1024), 100., np.float32)
        image[32:224, 160:864] = 140.
        image[32:224, 512:864] = 260.
        crops = suggest_center_crops(image, self.regions(image.shape))
        self.assertGreaterEqual(len(crops), 8)
        self.assertTrue(any(c['x'] < 448 for c in crops))
        self.assertTrue(any(c['x'] > 576 for c in crops))
        self.assertEqual(crops, suggest_center_crops(image, self.regions(image.shape)))
        for i, crop in enumerate(crops):
            x, y = crop['x'], crop['y']
            self.assertGreaterEqual((image[y:y+64, x:x+64] > 105).mean(), .65)
            self.assertEqual(crop['points'], [])
            self.assertFalse(crop['reviewed'])
            for other in crops[:i]:
                self.assertTrue(abs(x-other['x']) >= 64 or abs(y-other['y']) >= 64)

    def test_marked_exclusions_are_not_suggested(self):
        image = np.full((256, 512), 100., np.float32)
        image[32:224, 64:448] = 180.
        regions = self.regions(image.shape)
        regions['points'].append(dict(x=300, y=100, threshold=200., enabled=True,
                                     polygon=[[256, 0], [511, 0], [511, 255], [256, 255]]))
        crops = suggest_center_crops(image, regions)
        self.assertTrue(crops)
        self.assertTrue(all(crop['x']+crop['width'] <= 256 for crop in crops))

    def test_empty_frame_does_not_fall_back_to_background_corners(self):
        image = np.full((128, 512), 100., np.float32)
        self.assertEqual(suggest_center_crops(image, self.regions(image.shape)), [])
