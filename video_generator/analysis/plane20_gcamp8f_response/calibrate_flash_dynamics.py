"""Replay saved Plane20 frames and compute shared video measurements."""

import argparse
import json
from pathlib import Path
import subprocess

import imageio_ffmpeg
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.sparse import csr_matrix
import tifffile

from render_layers import prepare_render
from optical_layers import add_optical_noise
from paths import EXAMPLE, PROFILE

BLOCK = 50
TILE = 32


def raw_signal(root, plane, ids, full):
    with np.load(root / f'plane_{plane}/traces.npz') as traces:
        fluorescence = np.where(full, traces['full_mask_F_adu'][:, ids], traces['F_adu'][:, ids])
    return fluorescence


def median_center(values):
    return values - np.median(values, axis=0)


def stabilize_background(raw, corrected, train):
    baseline = np.median(raw[train], axis=0)
    relative = raw / baseline
    # The bank stores (raw - background - median) / the full-series raw baseline.
    corrected = corrected * (np.median(raw, axis=0) / baseline)
    inferred = median_center(relative - corrected)
    adjacent = train[1:] == train[:-1] + 1
    delta_raw = np.diff(relative[train], axis=0)[adjacent]
    delta_background = np.diff(inferred[train], axis=0)[adjacent]
    limit = np.maximum(np.quantile(np.abs(delta_background), .85, axis=0), .001)
    delta_background = np.clip(delta_background, -limit, limit)
    target_limit = np.maximum(np.quantile(np.abs(delta_raw), .85, axis=0), .001)
    delta_raw = np.clip(delta_raw, -target_limit, target_limit)
    variance = np.sum(delta_background**2, axis=0)
    slope = np.divide(np.sum(delta_background * delta_raw, axis=0), variance,
                      out=np.zeros_like(variance), where=variance > 0)
    slope = np.clip(slope, 0., 1.)
    relative = relative - np.median(relative[train], axis=0)
    values = relative - slope * (inferred - np.median(inferred[train], axis=0))
    values -= np.median(values[train], axis=0)
    # Preserve observed darkening in the raw signal and limit extrapolation
    # from subtracting an unusually bright annulus.
    raw_tail = np.quantile(relative[train], .005, axis=0)
    return np.maximum(values, np.minimum(relative, 1.25 * raw_tail)), slope


def read_reference(meta, source_dir, bank, reference, train, shape):
    ids = bank['mask_id'][reference]
    reference_plane = int(meta.get('reference_plane', 20))
    with np.load(source_dir / f'plane_{reference_plane}/traces.npz') as traces:
        annuli = traces['background_adu'][:, ids]
    usable = np.isfinite(annuli).all(axis=0)
    centers = bank['centers_yx'][reference][usable]
    annuli = annuli[:, usable] - np.median(annuli[train][:, usable], axis=0)
    radius = 1.1
    grid_shape = tuple(v // TILE for v in shape)
    grid_yx = np.minimum((centers / TILE).astype(int), np.array(grid_shape) - 1)
    flat = np.ravel_multi_index(grid_yx.T, grid_shape)
    count = np.bincount(flat, minlength=np.prod(grid_shape)).reshape(grid_shape)
    pooled = np.array([np.bincount(flat, weights=frame, minlength=count.size) for frame in annuli])
    pooled = pooled.reshape(-1, *grid_shape).astype(np.float32)
    count = gaussian_filter(count.astype('float32'), radius)
    pooled = gaussian_filter(pooled, (0, radius, radius))
    common = np.median(annuli, axis=1)
    # Shrink poorly sampled tiles towards the common background change.
    field = (pooled + 2 * common[:, None, None]) / (count + 2)
    return field


def tile_mean(values):
    height, width = (v // TILE for v in values.shape)
    return values[:height * TILE, :width * TILE].reshape(height, TILE, width, TILE).mean(axis=(1, 3))


def mask_matrix(scene):
    pixels = scene['instance_pixel_index']
    offsets = scene['instance_offsets'].astype(int)
    weights = np.repeat(1 / np.diff(offsets), np.diff(offsets)).astype(np.float32)
    return csr_matrix((weights, pixels, offsets), shape=(len(offsets) - 1, scene['image'].size))


def temporal_amplitude(values):
    return float(np.median(np.quantile(values, .95, axis=0) - np.median(values, axis=0)))


def dark_weights(state):
    low, high = (state['meta'][key] for key in ('display_black_adu', 'display_white_adu'))
    return np.clip(1 - (state['base']-low)/max(1., .18*(high-low)), 0, 1)


def calibrated_baselines(state, tone, offset, dark_offset=0.):
    base = state['base']
    background = state['background_alone']
    calibrated = 150 + tone*(base-150) + offset
    # The diffuse baseline is the calibrated image with somata switched off.
    somas = tone*(base-background)
    diffuse = 150 + tone*(background-150) + offset
    if dark_offset:
        adjustment = dark_offset*dark_weights(state)
        calibrated += adjustment
        diffuse += adjustment
    return calibrated, somas, diffuse


def render_flash_frame(state, index, signal, dynamic_halo, broad_change, baselines,
                       grain_correction=None):
    base, soma_base, background_base = baselines
    clean = base + signal + broad_change
    halo = state['halo_static'] + dynamic_halo
    config = state['meta']['detector_noise']
    noise, halo_noise = add_optical_noise(clean, halo, config['intensity_adu'],
                                         config['sigma_adu'], state['seeds'][index], state['halo_seeds'][index])
    if grain_correction is not None:
        correction = np.interp(clean, grain_correction['intensity_adu'], grain_correction['scale'])
        noise *= correction
        halo_noise *= correction
    synthetic = clean + noise + halo_noise
    return synthetic, soma_base + signal, background_base + broad_change + noise + halo_noise


def prepare_flash_replay(source, activity_dir):
    state = prepare_render(source)
    metadata = state['meta']
    config = json.loads((activity_dir / 'validation.json').read_text())
    with np.load(activity_dir / 'activity.npz', allow_pickle=False) as arrays:
        modulation = arrays['render_modulation']
        diffuse_tiles = arrays['diffuse_tile_changes']
    with np.load(source / metadata.get('profile', PROFILE), allow_pickle=False) as profile:
        tissue = profile['tissue'].astype(np.float32)
    y, x = np.indices(tissue.shape, dtype=np.float32)
    coordinates = ((y + .5)/TILE-.5, (x + .5)/TILE-.5)
    support = gaussian_filter(tissue, 12)
    baselines = calibrated_baselines(state, config['static_gain'], config['static_offset_adu'],
                                    config.get('dark_offset_adu', 0.))

    def render(index):
        if not 0 <= index < len(modulation):
            raise ValueError(f'Frame {index} is outside the saved activity.')
        diffuse = map_coordinates(diffuse_tiles[index], coordinates, order=1, mode='nearest')
        diffuse *= support
        diffuse *= config['diffuse_gain']
        activity = (modulation[index] @ state['maps']).reshape(tissue.shape)
        halo = state['spread_light'](activity)
        return render_flash_frame(state, index, activity+halo, halo, diffuse, baselines,
                                  config.get('grain_correction'))

    return config, metadata, render


def replay_frame(source, activity_dir, index):
    _, _, render = prepare_flash_replay(source, activity_dir)
    return render(index)


def flash_metrics(tiles, rois, pixels, low, high):
    delta = median_center(tiles)
    relative = median_center(rois) / np.median(rois, axis=0)
    fraction = np.mean(relative > .2, axis=1)
    shown = np.clip(pixels, low, high)
    return dict(roi_median_p95_minus_p50_adu=temporal_amplitude(rois),
                roi_simultaneous_up_20pct_p95=float(100 * np.quantile(fraction, .95)),
                roi_simultaneous_up_20pct_max=float(100 * fraction.max()),
                tile_delta_p99_adu=float(np.quantile(delta, .99)),
                pct_frames_with_wide_flash=float(100 * np.mean(np.mean(delta >= 10, axis=1) >= .1)),
                displayed_mean_adu=float(shown.mean()), displayed_std_adu=float(shown.std()),
                displayed_quantiles_adu=np.quantile(shown, [.02, .05, .1, .25, .5, .75, .9, .95, .98, .995]).tolist(),
                pct_clipped_black=float(100 * np.mean(pixels <= low)),
                pct_clipped_white=float(100 * np.mean(pixels >= high)))


def grain_metrics(left, right, low, high, edges=None):
    left = left.astype(np.float32, copy=False)
    right = right.astype(np.float32, copy=False)
    median_left = np.median(left, axis=0)
    median_right = np.median(right, axis=0)
    level = (median_left+median_right)/2
    difference = left-right
    deviation = 1.4826*np.median(np.abs(difference-np.median(difference,axis=0)),axis=0)
    valid = np.abs(median_left-median_right)<12
    if edges is None:
        edges = [max(115,low),150,185,220,260,min(310,high)]
    return [dict(range_adu=[a,b],pairs=int(pairs.sum()),
                 robust_sd_adu=float(np.median(deviation[pairs])) if pairs.any() else None)
            for a,b in zip(edges,edges[1:]) if b > a
            for pairs in [valid & (level>=a) & (level<b)]]


def make_gif(path, dimensions):
    width, height = dimensions
    return subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-loglevel', 'error',
                             '-f', 'rawvideo', '-pixel_format', 'gray', '-video_size', f'{width}x{height}',
                             '-framerate', '3', '-i', 'pipe:0', '-filter_complex_threads', '1',
                             '-filter_complex',
                             'split[a][b];[a]palettegen=max_colors=256[p];[b][p]paletteuse=dither=none',
                             '-loop', '0', str(path)], stdin=subprocess.PIPE)


def finish_gif(writer, path, frames):
    writer.stdin.close()
    if writer.wait():
        raise RuntimeError(f'GIF encoding failed: {path}')
    with Image.open(path) as gif:
        assert gif.n_frames == frames
        duration = 0
        for i in range(gif.n_frames):
            gif.seek(i)
            gif.load()
            duration += gif.info['duration']
        assert abs(duration - frames / 3 * 1000) <= 10 and duration <= 60000


def save_temporal_median(path):
    with Image.open(path) as gif:
        frames = np.empty((gif.n_frames, gif.height, gif.width), dtype=np.uint8)
        for index in range(gif.n_frames):
            gif.seek(index)
            frames[index] = np.asarray(gif.convert('L'))
    median = np.rint(np.median(frames, axis=0, overwrite_input=True)).astype(np.uint8)
    Image.fromarray(median).save(path.with_name(path.stem + '_median.png'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=EXAMPLE)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--replay-frame', type=int, required=True, help='Zero-based frame to render.')
    parser.add_argument('--activity-dir', type=Path, help='Directory containing saved flash activity and validation.')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output path.')
    image, _, _ = replay_frame(args.source, args.activity_dir or args.source, args.replay_frame)
    tifffile.imwrite(args.output, image.astype(np.float32))


if __name__ == '__main__':
    main()
