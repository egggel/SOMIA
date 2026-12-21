"""Browser orientation must not alter saved images or native coordinates."""
from base64 import b64decode
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from calibration_lab.light import png
from calibration_lab.preview import comparison_previews, display


class HorizontalPreviewsTests(unittest.TestCase):
    def test_full_previews_use_long_side_horizontally_without_changing_data(self):
        for shape in ((32, 96), (96, 32)):
            with self.subTest(shape=shape), TemporaryDirectory() as directory:
                reference = np.arange(np.prod(shape), dtype=np.uint16).reshape(shape)
                original = reference.copy()
                comparison_previews(Path(directory), reference, reference, np.ones(shape, bool), [])
                with Image.open(Path(directory)/'scene.png') as image:
                    self.assertEqual(image.size, (200, 32))
                    expected = display(reference.T if shape[0] > shape[1] else reference,
                                       np.percentile(reference, [1, 99.5]))
                    np.testing.assert_array_equal(np.array(image)[:, :96], np.array(expected))
                np.testing.assert_array_equal(reference, original)

    def test_light_crop_orientation_is_set_by_full_frame_not_crop_shape(self):
        patch = np.arange(24, dtype=np.float32).reshape(4, 6)
        for transpose in (False, True):
            encoded = png(patch, [0, 255], transpose=transpose).split(',', 1)[1]
            with Image.open(BytesIO(b64decode(encoded))) as image:
                np.testing.assert_array_equal(np.array(image), patch.T if transpose else patch)
