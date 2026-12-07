"""Estimate an extra Gaussian halo at the spatial scale of the recorded somata."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy.ndimage import gaussian_filter
import tifffile

from fit_halo import (BEFORE, PEAK, SEED, candidate_events,
                      cross_validate, fit, holdout_rmse, predict, sample_masks, sample_profile,
                      shell_template)
from calibrate_flash_dynamics import BLOCK
from optical_layers import HALO_FRACTION, HALO_SIGMA
from pixel_size import ORIGINAL_DIRECTORY, PLANE20_PIXEL_SIZE_UM, pixel_size_yx_um, validate_pixel_size


def event_images(tiff, masks, candidates, pitch, radius, edges, bins):
    """Read each needed TIFF page once and accumulate only the small event crops."""
    jobs = defaultdict(list)
    windows = {}
    groups = sample_masks(masks, candidates, pitch=pitch, edges=edges, fit_bins=bins,
                          far_range=(3.5*radius, 4.6*radius))
    for soma, times, region, points, sampling in groups:
        shape = tuple(r.stop-r.start for r in region)
        windows[soma] = points, sampling, np.zeros((min(3,len(times)), *shape), np.float32)
        for event, t in zip(windows[soma][2], times):
            for offset in PEAK:
                jobs[t+offset].append((event, region, 1./len(PEAK)))
            for offset in BEFORE:
                jobs[t+offset].append((event, region, -1./len(BEFORE)))
    for frame, instructions in sorted(jobs.items()):
        image = tiff.pages[frame].asarray()
        for event, region, weight in instructions:
            event += image[region].astype(np.float32)*weight
    return windows


def learned_profiles(windows, profile, pitch, sigmas, bins_count):
    ids, measurements, direct, halo, events = [], [], [], [], 0
    for soma, (points, sampling, differences) in windows.items():
        inside, far, *_ = sampling
        ratios = []
        for image in differences:
            intensity, radial = sample_profile(image, sampling, bins_count)
            # A small displacement often gives paired bright and dark edges within the mask.
            # Require most of the exclusive soma pixels to show a positive change.
            positive_share = np.mean(image[inside] > image[far].mean())
            if intensity > 0 and positive_share >= .65:
                ratios.append(radial/intensity)
        if not ratios:
            continue
        core = shell_template(points, differences.shape[1:], profile)
        mean, outer = sample_profile(core, sampling, bins_count)
        direct.append(np.r_[mean, outer])
        basis = []
        for width in sigmas:
            halo_image = gaussian_filter(core, width/pitch, mode='constant')
            mean, outer = sample_profile(halo_image, sampling, bins_count)
            basis.append(np.r_[mean, outer])
        halo.append(basis)
        measurements.append(np.median(ratios, axis=0))
        ids.append(soma)
        events += len(ratios)
    return np.array(ids), np.array(measurements), np.array(direct), np.array(halo), events


def choose_halo(source, masks, traces, dff, ids, config, measured_pitch):
    pitch = np.asarray(measured_pitch or (1., 1.))
    if not len(ids) or not np.all(traces['mask_area_px'][ids] > 0):
        raise ValueError('Halo calibration requires masks with a positive area on the reference plane.')
    median_area = float(np.median(traces['mask_area_px'][ids]))
    radius = float(np.sqrt(median_area*np.prod(pitch)/np.pi))
    # Distances and search widths are relative to the equivalent radius of a median mask.
    edges = np.linspace(0., 3.2, 11)*radius
    bins = (edges[:-1] >= .6*radius)
    sigmas = np.linspace(.25, 2.5, 37)*radius
    original = source.resolve().parent == ORIGINAL_DIRECTORY
    sigma_plane20 = HALO_SIGMA*PLANE20_PIXEL_SIZE_UM
    if original:
        sigmas = np.unique(np.r_[sigmas, sigma_plane20])
    frame_selection = (np.arange(len(dff))//BLOCK) % 2 == 0
    candidates, screening = candidate_events(traces, dff, ids, frame_selection=frame_selection,
                                              pixel_pitch=pitch, neighbor_radius=3.7*radius, min_response=0.)
    with tifffile.TiffFile(source) as tiff:
        windows = event_images(tiff, masks, candidates, pitch, radius, edges, bins)
    selected, observed, direct, halo, events = learned_profiles(windows, config, pitch, sigmas, len(bins))
    report = dict(sigma_px=(radius/pitch).tolist(), fraction=0., status='no_supported_extra_halo',
                  sigma_um=None, pixel_size_yx_um=measured_pitch, spatial_scale='median equivalent mask radius',
                  median_mask_area_px=median_area, median_mask_radius_um=radius if measured_pitch else None,
                  fitted_somas=len(selected), fitted_events=events, screening=screening,
                  calibration_time_blocks='even blocks of 50 frames')
    # Preserve the established optical model if the original has too little evidence for a replacement.
    if original:
        report.update(sigma_px=(sigma_plane20/pitch).tolist(), fraction=HALO_FRACTION,
                      sigma_um=sigma_plane20, status='saved_plane20_settings')
    if len(selected) < 16:
        report['evidence'] = 'Too few isolated rises passed the local signal checks.'
        return report

    centers = traces['centers_yx'][selected]*pitch
    tiles = (centers/(10*radius)).astype(int)
    blocks, membership = np.unique(tiles, axis=0, return_inverse=True)
    order = np.random.default_rng(SEED).permutation(len(blocks))
    fitting = np.isin(membership, order[:int(.7*len(order))])
    heldout = ~fitting
    if fitting.sum() < 10 or heldout.sum() < 6 or len(blocks) < 3:
        report['evidence'] = 'Too few spatially separate somas for a validation split.'
        return report
    halo = halo.transpose(1, 0, 2)
    _, sigma, fraction, index = fit(observed, direct, halo, fitting, sigmas, bins)
    proposed = predict(direct, halo[index], fraction)
    no_halo = predict(direct, halo[0], 0.)
    baseline = no_halo
    if report['fraction'] > 0:
        previous = np.flatnonzero(sigmas == sigma_plane20)[0]
        baseline = predict(direct, halo[previous], report['fraction'])
    previous_errors = holdout_rmse(observed[heldout], baseline[heldout], bins)
    proposed_errors = holdout_rmse(observed[heldout], proposed[heldout], bins)
    validation = cross_validate(observed, direct, halo, membership, order, baseline, no_halo, sigmas, bins)
    improved = sum(all(row['fitted'][key] < row['current'][key] for key in row['current'])
                   for row in validation['folds'])
    total = len(validation['folds'])
    report.update(train_somas=int(fitting.sum()), heldout_somas=int(heldout.sum()),
                  proposed=dict(sigma_px=(sigma/pitch).tolist(), fraction=float(fraction),
                                sigma_um=float(sigma) if measured_pitch else None),
                  validation={'baseline': previous_errors, 'proposal': proposed_errors},
                  spatial_validation=dict(improved_folds=improved, folds=total,
                                          metrics=validation['validation']))
    if index in (0, len(sigmas)-1) and fraction > 0:
        report['evidence'] = 'The proposal touches the width search bounds.'
    elif (fraction > 0 and improved > total/2 and
          all(proposed_errors[k] < previous_errors[k] for k in previous_errors)):
        report.update(report['proposed'], status='estimated')
    else:
        report['evidence'] = 'The proposed halo did not consistently improve spatially held-out profiles.'
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bank', type=Path, required=True)
    parser.add_argument('--reference-dir', type=Path, required=True)
    parser.add_argument('--reference-tiff', type=Path, required=True)
    parser.add_argument('--reference-plane', type=int, required=True)
    parser.add_argument('--profile', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pixel-size-um', type=float, nargs='+')
    args = parser.parse_args()
    pitch = (validate_pixel_size(args.pixel_size_um) if args.pixel_size_um is not None else
             pixel_size_yx_um(args.reference_tiff))
    with (np.load(args.bank, allow_pickle=False) as bank,
          np.load(args.reference_dir/'traces.npz', allow_pickle=False) as traces,
          np.load(args.reference_dir/'masks/instances.npz', allow_pickle=False) as masks,
          np.load(args.profile, allow_pickle=False) as profile):
        reference = bank['plane'] == args.reference_plane
        result = choose_halo(args.reference_tiff, masks, traces, bank['dff'][:, reference],
                             bank['mask_id'][reference], json.loads(str(profile['median_config'])), pitch)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        output = Path(tmp)/args.output.name
        output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
        output.replace(args.output)
    print(f'Extra soma halo: {result["status"]}, width Y/X {result["sigma_px"]}, '
          f'fraction {result["fraction"]:.3f}', flush=True)


if __name__ == '__main__':
    main()
