"""Construct diffuse illumination from synthetic soma emission and ambient controls."""
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.sparse import csr_matrix
import tifffile


def background_width(scene, pitch=None):
    """Use a broad spatial scale relative to the median equivalent soma radius."""
    pitch = np.asarray(pitch if pitch is not None else (1., 1.), dtype=float)
    area = np.median(np.diff(scene['instance_offsets']))
    radius = np.sqrt(area*np.prod(pitch)/np.pi)
    return (4*radius/pitch).tolist()


def ambient_from_controls(source, real_masks, tissue, seed):
    """Measure two ambient levels using only pixels outside real soma masks."""
    with np.load(real_masks, allow_pickle=False) as data:
        pixels = data['instance_pixel_index']
        offsets = data['instance_offsets']
    occupied = np.zeros(tissue.size, dtype=bool)
    occupied[pixels] = True
    occupied = occupied.reshape(tissue.shape)
    distance = distance_transform_edt(~occupied)
    clearance = 2*np.sqrt(np.median(np.diff(offsets))/np.pi)
    controls = (~occupied) & (distance >= clearance)
    if not controls.any() and (~occupied).any():
        # Use the most separated unmasked pixels when the field is crowded.
        clearance = np.quantile(distance[~occupied], .9)
        controls = (~occupied) & (distance >= clearance)
    rng = np.random.default_rng(seed)
    groups = {'all': controls, 'inside': controls & tissue, 'outside': controls & ~tissue}
    indices = {}
    for name, mask in groups.items():
        available = np.flatnonzero(mask)
        indices[name] = rng.choice(available, min(len(available), 4096), replace=False)
    with tifffile.TiffFile(source) as video:
        time = np.arange(len(video.pages))
        fitting = time[(time//50) % 2 == 0]
        frames = fitting[np.linspace(0, len(fitting)-1, min(30, len(fitting)), dtype=int)]
        measurements = {name: [] for name in indices}
        for i in frames:
            image = video.pages[int(i)].asarray().ravel()
            for name, sample in indices.items():
                if len(sample):
                    measurements[name].append(image[sample])
    measured = {name: (float(np.median(values)) if values else 0.) for name, values in measurements.items()}
    for name in ('inside', 'outside'):
        if len(indices[name]) < 64:
            measured[name] = measured['all']
    return dict(inside_adu=measured['inside'], outside_adu=measured['outside'],
                clearance_px=float(clearance), measured_frames=frames.tolist(),
                control_counts={name: int(mask.sum()) for name, mask in groups.items()},
                sampled_pixels={name: len(sample) for name, sample in indices.items()})


def static_background(soma, tissue, model):
    ambient = model['ambient']
    if model.get('ambient_edge') == 'outward-gaussian' and tissue.any():
        distance = distance_transform_edt(~tissue, sampling=1/np.asarray(model['sigma_yx_px']))
        coverage = np.exp(-.5*distance**2).astype(np.float32)
    else:
        coverage = gaussian_filter(tissue.astype(np.float32), 2)
    bare = ambient['outside_adu'] + (ambient['inside_adu']-ambient['outside_adu'])*coverage
    scattered = spread_background(soma, model['sigma_yx_px'])
    return bare, scattered


def spread_background(signal, sigma_yx):
    sigma = (0., *sigma_yx) if signal.ndim == 3 else sigma_yx
    return gaussian_filter(signal, sigma, mode='constant')


def soma_tile_maps(maps, shape, tile):
    """Aggregate each calibrated soma map into a grid of mean tile intensities."""
    height, width = shape
    grid = (height//tile, width//tile)
    pixels = np.arange(height*width)
    y, x = pixels//width//tile, pixels%width//tile
    valid = (y < grid[0]) & (x < grid[1])
    aggregation = csr_matrix((np.full(int(valid.sum()), 1/tile**2, dtype=np.float32),
                              (pixels[valid], y[valid]*grid[1]+x[valid])),
                             shape=(maps.shape[1], grid[0]*grid[1]))
    return (maps @ aggregation).toarray(), grid


def diffuse_tiles(activity, tile_model, sigma_yx, tile):
    maps, shape = tile_model
    values = (activity @ maps).reshape(-1, *shape)
    return gaussian_filter(values, (0., *(np.asarray(sigma_yx)/tile)), mode='constant')
