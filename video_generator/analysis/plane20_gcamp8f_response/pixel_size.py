"""Read the native Y/X sampling of optical TIFF data when available."""
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import tifffile

PLANE20_PIXEL_SIZE_UM = .516
ORIGINAL_DIRECTORY = (Path(__file__).resolve().parents[2] /
                      '20259815_Soma_GCaMP8f_Convert_Crop' / 'original')
UNIT_TO_UM = {'µm': 1., 'μm': 1., 'um': 1., 'nm': .001, 'mm': 1000., 'cm': 10000., 'm': 1e6}


def validate_pixel_size(values):
    values = tuple(map(float, values))
    if len(values) not in (1, 2) or not np.isfinite(values).all() or min(values) <= 0:
        raise ValueError('Pixel size requires one or two positive values in micrometres (Y X).')
    return values*2 if len(values) == 1 else values


def pixel_size_yx_um(source):
    source = source.resolve()
    if source.parent == ORIGINAL_DIRECTORY and source.name.startswith('Plane_Aligned_'):
        return (PLANE20_PIXEL_SIZE_UM, PLANE20_PIXEL_SIZE_UM)
    with tifffile.TiffFile(source) as file:
        metadata = file.ome_metadata
    if metadata:
        try:
            root = ElementTree.fromstring(metadata)
            pixels = root.find('.//{*}Pixels')
            if pixels is not None:
                return validate_pixel_size(
                    float(pixels.attrib[f'PhysicalSize{axis}']) *
                    UNIT_TO_UM[pixels.get(f'PhysicalSize{axis}Unit', 'µm')]
                    for axis in 'YX'
                )
        except (ElementTree.ParseError, KeyError, ValueError):
            pass
    return None
