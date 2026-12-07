"""Fit the Plane20 halo from event-triggered brightness profiles on recorded frames."""
import argparse
import json
from pathlib import Path
import sys
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import distance_transform_edt, gaussian_filter, uniform_filter1d
from scipy.optimize import minimize_scalar
from scipy.signal import find_peaks
from scipy.spatial import cKDTree
import tifffile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from paths import REPO_ROOT
from optical_layers import HALO_FRACTION, HALO_SIGMA
from simcalc_zebrafish_pipeline.soma_shell_model import shell_patch
from training.plane20.photometry import effective_blur

BEFORE = np.arange(-9, -4)
PEAK = np.arange(-1, 2)
EDGES = np.arange(.5, 22, 2.)
DISTANCES = (EDGES[:-1] + EDGES[1:])/2
FIT_BINS = (DISTANCES >= 3) & (DISTANCES <= 19.)
SIGMAS = np.arange(1., 19.01, .5)
MIN_PIXELS = 12
MIN_NORMALIZATION_ADU = 8.
MAX_MASK_OVERLAP = .45
MIN_MASK_SCORE = .38
NEIGHBOR_RADIUS_PX = 24.
NEIGHBOR_FRACTION = .40
MAX_LOCAL_SHIFT_PX = .60
MAX_POPULATION_SHARE = .12
SEED = 2811


def mad(values, axis=0):
    center = np.median(values, axis=axis, keepdims=True)
    return 1.4826*np.median(np.abs(values-center), axis=axis)


def time_contrast(traces):
    peak = uniform_filter1d(traces, len(PEAK), axis=0)
    prior = uniform_filter1d(traces, len(BEFORE), axis=0)
    return peak - np.roll(prior, -int(BEFORE.mean()), axis=0)


def candidate_events(traces, bank_dff, ids, motion=None, *, frame_selection=None,
                     pixel_pitch=(1., 1.), neighbor_radius=NEIGHBOR_RADIUS_PX,
                     min_response=MIN_NORMALIZATION_ADU):
    centers = traces['centers_yx']
    raw = np.where(np.isfinite(traces['F_adu']), traces['F_adu'], traces['full_mask_F_adu'])
    raw_delta = time_contrast(raw)
    relative_delta = time_contrast(bank_dff)
    differences = np.diff(raw, axis=0)
    if frame_selection is not None:
        differences = differences[frame_selection[1:] & frame_selection[:-1]]
        transitions = np.flatnonzero(np.diff(np.r_[False, frame_selection, False]))
        blocks = list(zip(transitions[::2], transitions[1::2]))
    else:
        blocks = [(0, len(raw))]
    noise = mad(differences) / np.sqrt(2.)
    pop_share = np.mean(relative_delta > .07, axis=1)
    scaled_centers = centers*np.asarray(pixel_pitch)
    tree = cKDTree(scaled_centers)
    mesh = None
    if motion is not None:
        mesh = RegularGridInterpolator((motion['grid_y'], motion['grid_x']),
                                       motion['selected_forward_yx'].transpose(1, 2, 0, 3),
                                       bounds_error=False, fill_value=None)
    eligible = ((traces['mask_overlap_fraction'][ids] <= MAX_MASK_OVERLAP) &
                (traces['model_score'][ids] >= MIN_MASK_SCORE))
    counts = dict(eligible_masks=int(eligible.sum()), strong_peaks=0, quiet_neighborhoods=0,
                  quiet_population=0)
    if mesh is not None:
        counts['small_motion'] = 0
    candidates = {}
    for col in np.flatnonzero(eligible):
        soma = ids[col]
        smooth = uniform_filter1d(bank_dff[:, col], len(PEAK))
        peaks = []
        for start, stop in blocks:
            found, _ = find_peaks(smooth[start:stop], prominence=.045, distance=10)
            valid = (found >= -BEFORE[0]) & (found + PEAK[-1] < stop-start)
            peaks.extend(start+found[valid])
        peaks = np.asarray(peaks, dtype=int)
        peaks = peaks[(relative_delta[peaks, col] >= .06) &
                      (raw_delta[peaks, soma] >= max(min_response, 3*noise[soma]))]
        counts['strong_peaks'] += len(peaks)
        if not len(peaks):
            continue
        neighbors = np.array(tree.query_ball_point(scaled_centers[soma], neighbor_radius))
        neighbors = neighbors[neighbors != soma]
        nearby_rises = raw_delta[np.ix_(peaks, neighbors)]
        neighbor_limit = np.maximum(NEIGHBOR_FRACTION*raw_delta[peaks, soma, None], 3*noise[neighbors])
        peaks = peaks[np.all(np.abs(nearby_rises) <= neighbor_limit, axis=1)]
        counts['quiet_neighborhoods'] += len(peaks)
        if mesh is not None:
            local = mesh(centers[soma:soma+1])[0]
            before, after = peaks[:, None]+BEFORE, peaks[:, None]+PEAK
            prior = local[before].mean(axis=1)
            shift = np.max(np.linalg.norm(local[after] - prior[:, None, :], axis=2), axis=1)
            reliable = motion['reliable'][before].all(axis=1) & motion['reliable'][after].all(axis=1)
            peaks = peaks[reliable & (shift <= MAX_LOCAL_SHIFT_PX)]
            counts['small_motion'] += len(peaks)
        peaks = peaks[pop_share[peaks] <= MAX_POPULATION_SHARE]
        counts['quiet_population'] += len(peaks)
        if len(peaks):
            order = np.argsort(-raw_delta[peaks, soma], kind='stable')
            candidates[int(soma)] = peaks[order].tolist()
    return candidates, counts


def sample_masks(masks, candidates, *, pitch=(1., 1.), edges=EDGES, fit_bins=FIT_BINS, far_range=(23., 30.)):
    shape = tuple(masks['shape_yx'])
    flat = masks['instance_pixel_index'].astype(int)
    covered = np.bincount(flat, minlength=np.prod(shape)).reshape(shape)
    margin = np.ceil(far_range[1]/np.asarray(pitch)).astype(int)+4
    for soma, peaks in candidates.items():
        start, stop = masks['instance_offsets'][soma:soma+2]
        points = np.column_stack(np.unravel_index(flat[start:stop], shape))
        low = np.maximum(points.min(axis=0)-margin, 0)
        high = np.minimum(points.max(axis=0)+margin+1, shape)
        region = tuple(slice(a, b) for a, b in zip(low, high))
        own = np.zeros(tuple(high-low), bool)
        own[tuple((points-low).T)] = True
        others = covered[region] > own
        radius = distance_transform_edt(~own, sampling=pitch)
        inside = own & ~others
        far = (~others) & (radius > far_range[0]) & (radius <= far_range[1])
        bins = np.digitize(radius, edges)-1
        available = (~own) & (~others) & (bins >= 0) & (bins < len(edges)-1)
        if inside.sum() < 30 or far.sum() < 60:
            continue
        sampling = inside, far, available, bins[available]
        counts = np.bincount(sampling[-1], minlength=len(edges)-1)
        if np.count_nonzero(counts[fit_bins] >= MIN_PIXELS) < 6:
            continue
        yield soma, peaks, region, points-low, sampling


def sample_profile(image, sampling, bins_count=len(DISTANCES)):
    inside, far, valid, bins = sampling
    background = np.mean(image[far], dtype=float)
    intensity = np.mean(image[inside], dtype=float)-background
    count = np.bincount(bins, minlength=bins_count)
    value = np.bincount(bins, image[valid]-background, minlength=bins_count)
    means = np.divide(value, count, out=np.full(len(count), np.nan), where=count >= MIN_PIXELS)
    return intensity, means


def shell_template(points, shape, config):
    center = points.mean(axis=0)
    values, axes = np.linalg.eigh(np.cov(points.T, bias=True))
    major, minor = 4*np.sqrt(values[::-1])
    angle = np.rad2deg(np.arctan2(*axes[:, 1]))
    origin, patch, _ = shell_patch(center, major, minor, angle, True, 0, .6,
                                   peak_radius=config['peak'], width=config['width'])
    low = np.maximum(origin, 0)
    high = np.minimum(origin+patch.shape, shape)
    result = np.zeros(shape, np.float32)
    result[tuple(slice(a, b) for a, b in zip(low, high))] = patch[
        tuple(slice(a, b) for a, b in zip(low-origin, high-origin))]
    return effective_blur(result, .2, .8, .5)


def measure(video, masks, candidates, config):
    ids, events, profiles, direct, halos = [], [], [], [], []
    for soma, peaks, region, points, sampling in sample_masks(masks, candidates):
        ratios, kept = [], []
        crop = video[(slice(None), *region)]
        for t in peaks:
            delta = crop[t+PEAK].mean(axis=0, dtype=np.float32)
            delta -= crop[t+BEFORE].mean(axis=0, dtype=np.float32)
            intensity, radial = sample_profile(delta, sampling)
            if intensity >= MIN_NORMALIZATION_ADU:
                ratios.append(radial/intensity)
                kept.append(t)
            if len(kept) == 3:
                break
        if not kept:
            continue
        core = shell_template(points, crop.shape[1:], config)
        inside, outside = sample_profile(core, sampling)
        direct.append(np.r_[inside, outside])
        H = [sample_profile(gaussian_filter(core, sigma, mode='constant'), sampling) for sigma in SIGMAS]
        halos.append(np.array([np.r_[center, radial] for center, radial in H]))
        ids.append(soma)
        events.append(kept)
        # Missing bins depend on the fixed geometry and are missing for every event of this soma.
        profiles.append(np.median(ratios, axis=0))
    if len(ids) < 20:
        raise ValueError(f'Only {len(ids)} somas have enough isolated signal for a held-out comparison.')
    return np.array(ids), events, np.array(profiles), np.array(direct), np.stack(halos, axis=1)


def median_profile(profiles):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmedian(profiles, axis=0)


def predict(direct, halo, strength):
    value = direct + strength*halo
    return value[:, 1:] / value[:, 0, None]


def fit(profiles, direct, halos, sample, sigmas=SIGMAS, fit_bins=FIT_BINS):
    target = median_profile(profiles[sample])
    bins = fit_bins & np.isfinite(target)
    candidates = []
    for i, sigma in enumerate(sigmas):
        def objective(strength):
            model = median_profile(predict(direct[sample], halos[i, sample], strength))
            return np.mean((model[bins]-target[bins])**2)

        result = minimize_scalar(objective, bounds=(0, 2.), method='bounded',
                                 options={'xatol': .001})
        candidates.append(min((objective(0.), sigma, 0., i), (result.fun, sigma, result.x, i)))
    return min(candidates)


def holdout_rmse(real, prediction, fit_bins=FIT_BINS):
    errors = (real[:, fit_bins] - prediction[:, fit_bins])**2
    median = median_profile(real)[fit_bins] - median_profile(prediction)[fit_bins]
    return dict(profile_rmse=float(np.sqrt(np.nanmean(median**2))),
                median_soma_rmse=float(np.median(np.sqrt(np.nanmean(errors, axis=1)))))


def cross_validate(profiles, direct, halos, membership, groups, old, no_halo,
                   sigmas=SIGMAS, fit_bins=FIT_BINS):
    fitted = np.empty_like(profiles)
    results = []
    for blocks in np.array_split(groups, min(5, len(groups))):
        hold = np.isin(membership, blocks)
        _, sigma, strength, index = fit(profiles, direct, halos, ~hold, sigmas, fit_bins)
        fitted[hold] = predict(direct[hold], halos[index, hold], strength)
        results.append(dict(sigma_px=float(sigma), factor=float(strength),
                            heldout_somas=int(hold.sum()),
                            current=holdout_rmse(profiles[hold], old[hold], fit_bins),
                            fitted=holdout_rmse(profiles[hold], fitted[hold], fit_bins)))
    return dict(folds=results,
                validation={name: holdout_rmse(profiles, prediction, fit_bins) for name, prediction in
                            [('current', old), ('fitted', fitted), ('no_halo', no_halo)]})


def bootstrap_holdout(profiles, old, fitted, test, membership, rng):
    tiles = [np.flatnonzero(test & (membership == group)) for group in np.unique(membership[test])]
    intervals, changes = [], []
    for _ in range(250):
        sample = np.concatenate([tiles[i] for i in rng.integers(len(tiles), size=len(tiles))])
        y = profiles[sample]
        intervals.append(median_profile(y))
        before = holdout_rmse(y, old[sample])
        after = holdout_rmse(y, fitted[sample])
        changes.append([after[key] - before[key] for key in before])
    confidence = np.nanquantile(intervals, [.025, .975], axis=0)
    difference = np.quantile(changes, [.025, .975], axis=0)
    return confidence, dict(profile_rmse=difference[:, 0].tolist(),
                            median_soma_rmse=difference[:, 1].tolist())


def plot(output, profiles, old, fitted, test, bootstrap, sigma, strength):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'font.size': 9})
    fig, ax = plt.subplots(figsize=(5.2, 3.1), layout='constrained')
    lower, upper = bootstrap
    ax.fill_between(DISTANCES, 100*lower, 100*upper, color='#333333', alpha=.16, linewidth=0)
    ax.axhline(0, color='#c7c7c7', linewidth=.65)
    ax.plot(DISTANCES, 100*median_profile(profiles[test]), marker='o', ms=3., color='#252525',
            label='Исходная запись')
    ax.plot(DISTANCES, 100*median_profile(old[test]), linestyle='--', color='#a25231',
            label=f'Текущий ореол ({HALO_SIGMA:g} пикс., {HALO_FRACTION:g})')
    ax.plot(DISTANCES, 100*median_profile(fitted[test]), color='#00788c',
            label=f'Подобранный ореол ({sigma:g} пикс., {strength:.2f})')
    ax.set(xlabel='Расстояние за краем маски, пикс.',
           ylabel='Прирост к сигналу внутри маски, %')
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(output/'halo_profile.pdf')
    fig.savefig(output/'halo_profile.png', dpi=210)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=HERE.parent/'one_pass_plane20_original_masks')
    parser.add_argument('--motion', type=Path,
                        default=HERE.parents[1]/'plane20_motion_2026-11-26/plane20/motion.npz')
    parser.add_argument('--output', type=Path, default=HERE)
    args = parser.parse_args()
    meta = json.loads((args.run/'optical_model/generation.json').read_text())
    ref = args.run/'per_plane'/f"plane_{meta['reference_plane']}"
    with (np.load(Path(meta['bank']), allow_pickle=False) as bank,
          np.load(ref/'traces.npz', allow_pickle=False) as traces,
          np.load(args.motion, allow_pickle=False) as motion):
        ref_rows = bank['plane'] == meta['reference_plane']
        ids = bank['mask_id'][ref_rows]
        candidates, counts = candidate_events(traces, bank['dff'][:, ref_rows], ids, motion)
        centers = traces['centers_yx']
    print(counts, flush=True)
    with np.load(meta['profile'], allow_pickle=False) as p:
        config = json.loads(str(p['median_config']))
    video = tifffile.imread(meta['real_source'], key=slice(None), maxworkers=2)
    with np.load(ref/'masks/instances.npz', allow_pickle=False) as masks:
        ids, events, profiles, direct, halos = measure(video, masks, candidates, config)
    del video
    # Keep patches belonging to the same spatial block in the same split.
    tiles, membership = np.unique((centers[ids]//64).astype(int), axis=0, return_inverse=True)
    rng = np.random.default_rng(SEED)
    groups = rng.permutation(len(tiles))
    train = np.isin(membership, groups[:int(.72*len(groups))])
    test = ~train
    if test.sum() < 6 or train.sum() < 12:
        raise ValueError(f'Insufficient somas after spatial split ({train.sum()} fitting and {test.sum()} held out).')
    _, sigma, strength, index = fit(profiles, direct, halos, train)
    old = predict(direct, halos[np.flatnonzero(SIGMAS == HALO_SIGMA)[0]], HALO_FRACTION)
    fitted = predict(direct, halos[index], strength)
    no_halo = predict(direct, halos[0], 0)
    band, differences = bootstrap_holdout(profiles, old, fitted, test, membership, rng)
    heldout = {name: holdout_rmse(profiles[test], p[test]) for name, p in
               [('current', old), ('fitted', fitted), ('no_halo', no_halo)]}
    grouped_cv = cross_validate(profiles, direct, halos, membership, groups, old, no_halo)
    args.output.mkdir(parents=True, exist_ok=True)
    plot(args.output, profiles, old, fitted, test, band, sigma, strength)
    counts.update(somas=len(ids), events=sum(map(len, events)), train_somas=int(train.sum()),
                  heldout_somas=int(test.sum()),
                  spatial_blocks=len(tiles),
                  train_events=sum(len(e) for e, use in zip(events, train) if use),
                  heldout_events=sum(len(e) for e, use in zip(events, test) if use))
    report = dict(source=meta['real_source'], masks=str(ref/'masks/instances.npz'),
                  split_seed=SEED, counts=counts,
                  current=dict(sigma_px=HALO_SIGMA, factor=HALO_FRACTION),
                  fitted=dict(sigma_px=float(sigma), factor=float(strength)),
                  heldout=heldout, heldout_rmse_change_bootstrap_95=differences,
                  cross_validation=grouped_cv, fit_distance_px=DISTANCES[FIT_BINS].tolist(),
                  fit_model='Fixed elliptical fluorescent rim with the generator optical blur, plus a Gaussian halo.',
                  normalization='Difference of peak and preceding mean frames, with far-field offset subtracted and divided by in-mask response.',
                  selection=dict(before_frames=BEFORE.tolist(), peak_frames=PEAK.tolist(),
                                 overlap_max=MAX_MASK_OVERLAP, score_min=MIN_MASK_SCORE,
                                 neighbor_radius_px=NEIGHBOR_RADIUS_PX, neighbor_fraction=NEIGHBOR_FRACTION,
                                 max_local_shift_px=MAX_LOCAL_SHIFT_PX, max_population_share=MAX_POPULATION_SHARE))
    (args.output/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    np.savez_compressed(args.output/'profiles.npz', soma_id=ids, heldout=test, distance_px=DISTANCES,
                        measured=profiles, current=old, fitted=fitted, no_halo=no_halo,
                        spatial_block=membership, radius_band=band,
                        core_profile=direct, halo_profile_basis=halos, sigma_grid_px=SIGMAS,
                        peaks=np.array([e+[-1]*(3-len(e)) for e in events]))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
