"""Calibrate the eight-ray Light Lab emitter using independent spatial masks."""

import argparse
from io import BytesIO
import json
import os
from zipfile import ZipFile

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter
from scipy.optimize import minimize_scalar

from build_figure5lm_light import ABLATION, DEXTER, OUT as CORE, SOURCE, display, metrics, quantize, within, write_json
from calibration_lab.light import LightPreview, annotation_geometry, arrays, open_manifest
from compare_angular_rays import OUT as RAYS
from compare_radial_edges import panel
from soma_shell_model import normalize_profiles, radial_profiles
from training.plane20.generate_median import AXES
from training.plane20.photometry import blend_reference_background

OUT = RAYS.with_name('figure5lm_angular_calibrated')
LABELS = {'reference': 'Референс', 'core-4': 'Текущий core-4', 'initial': 'Исходные 8 лучей',
          'intensity': 'После калибровки яркости', 'calibrated': 'Яркость и резкость',
          'refined': 'Светлее центры и ярче дуги', 'stable': 'Калибровка ярких зон',
          'visibility': 'Общий контраст',
          'spatial': 'Локальная калибровка', 'conditioned': 'По огибающей яркости', 'soft': 'Ослабленные ободки'}
RADII = np.arange(55)*.025


def calibration_domain(reference, points, evaluation, support, fine):
    anchors = np.zeros(reference.shape, dtype=bool)
    anchors[tuple(np.rint(points).astype(int).T)] = True
    heldout = np.zeros_like(anchors)
    for y, x in evaluation:
        heldout[y:y+64, x:x+64] = True
    protected = binary_dilation(heldout, iterations=32)
    return (distance_transform_edt(~anchors) <= 26) & ~protected & support & (fine == 0)


def select(geometry, domain):
    points = tuple(np.rint(geometry[0]).astype(int).T)
    selected = np.flatnonzero(domain[points])
    if len(selected) > 560:
        selected = np.random.default_rng(3821).choice(selected, 560, replace=False)
    return tuple(values[selected] for values in geometry)


def sample(image, geometry):
    return radial_profiles(image, *geometry, RADII, n_angles=32, return_samples=True)[1].astype(np.float32)


def image_features(image, region):
    high = image-gaussian_filter(image, 3.)
    differences = []
    for axis in (0, 1):
        left, right = (slice(None, -1), slice(1, None))
        a, b = (left, slice(None)), (right, slice(None))
        if axis == 1:
            a, b = a[::-1], b[::-1]
        differences.append((high[a]-high[b])[region[a]&region[b]])
    residual = high[region]
    return residual-residual.mean(), differences


def summaries(samples, residual, differences):
    _, core, shell = normalize_profiles(RADII, np.median(samples, axis=2))
    sd = np.sqrt(np.mean(residual**2))
    # A dimensionless first-difference scale isolates sharpness from contrast.
    sharpness = np.sqrt(np.mean([np.mean(delta**2) for delta in differences]))/sd
    arc = samples[:, (RADII >= .7) & (RADII <= 1.05), :].mean(axis=1)
    return np.array([*np.percentile(shell, [25, 50, 75]), sd, sharpness, np.median(arc.std(axis=1)),
                     np.percentile(shell, 90)]), float(np.median(core))


def fit(target, target_center, runs, domain, widths, *, fit_arcs=False, stabilize=False):
    best = None
    noise_basis = [(sample(noise, geometry), *image_features(noise, domain)) for _, _, noise, geometry, _ in runs]
    for sigma in widths:
        smooth = [(gaussian_filter(signal, sigma, mode='constant')*p.allowed if sigma else signal)
                  for p, signal, _, _, _ in runs]
        light_basis = [(sample(light, run[3]), *image_features(light, domain)) for light, run in zip(smooth, runs)]
        gains = np.linspace(.55, .95, 9) if fit_arcs else np.linspace(.5, 1., 11)
        for gain in gains:
            values = [summaries(gain*s+n, gain*h+j, [gain*a+b for a,b in zip(d,k)])
                      for (s,h,d), (n,j,k) in zip(light_basis, noise_basis)]
            features = np.mean([v[0] for v in values], axis=0)
            loss = np.mean(np.log(features[:3]/target[:3])**2) + np.mean(np.log(features[3:5]/target[3:5])**2)
            if fit_arcs:
                loss += np.log(features[5]/target[5])**2
            if stabilize:
                # Discourage parameter sets that work only on the brightest packing.
                loss += 2*np.var(np.log([v[0][3] for v in values]))
            if best is None or loss < best['loss']:
                center = np.mean([v[1] for v in values])
                best = dict(sigma=float(sigma), gain=float(gain), offset=target_center-float(center),
                            loss=float(loss), calibration_features=features.tolist())
    return best


def reshape_templates(scene, profile, angle_power, center_fill):
    curves = scene['soma_radial_profiles']
    mean = curves.mean(axis=2, keepdims=True)
    relative = np.divide(curves, mean, out=np.zeros_like(curves), where=mean>0)**angle_power
    # Keep the angle-averaged profile when accentuating the observed arcs.
    mean_relative = relative.mean(axis=2, keepdims=True)
    adjusted = np.divide(relative*mean, mean_relative, out=np.zeros_like(curves), where=mean_relative>0)
    radii = profile['soma_radial_radii']
    core = np.exp(-.5*(radii/.36)**2)
    pedestal = center_fill*mean.max(axis=1, keepdims=True)*core[None, :, None]
    return scene | dict(soma_radial_profiles=(adjusted+pedestal).astype(np.float32))


def fit_refinement(target, center, runs, domain):
    best = None
    trials = []
    for angle_power, center_fill in ((1.6, 0.), (2.2, 0.), (1.6, .24), (2.2, .24), (2.8, .24)):
        changed = []
        for preview, _, noise, geometry, branch in runs:
            profile = arrays(branch/'profile.npz')
            layout = reshape_templates(arrays(branch/'scene.npz'), profile, angle_power, center_fill)
            emitter = LightPreview(preview.reference, profile, layout, preview.real_geometry, [], 'packed')
            light = emitter.light((0, 0, *preview.reference.shape), emitter.config)
            changed.append((emitter, light, noise, geometry, branch))
        candidate = fit(target, center, changed, domain, [.55, .7, .85], fit_arcs=True)
        candidate.update(angle_power=angle_power, center_fill=center_fill)
        trials.append(candidate)
        print('Trial', candidate, flush=True)
        if best is None or candidate['loss'] < best['loss']:
            best = candidate
    return best, trials


def fit_spatial_gain(target, center, runs, domain, base):
    trials = []
    for multiplier in (1., .75, .5):
        changed = []
        for preview, _, noise, geometry, branch in runs:
            profile = arrays(branch/'profile.npz')
            config = dict(preview.config, gain_field_sd=preview.config['gain_field_sd']*multiplier)
            tuned = profile | dict(median_config=np.array(json.dumps(config)))
            layout = reshape_templates(arrays(branch/'scene.npz'), profile, base['angle_power'], base['center_fill'])
            emitter = LightPreview(preview.reference, tuned, layout, preview.real_geometry, [], 'packed')
            light = emitter.light((0, 0, *preview.reference.shape), config)
            changed.append((emitter, light, noise, geometry, branch))
        candidate = fit(target, center, changed, domain, [.65, .8, .95], fit_arcs=True, stabilize=True)
        candidate.update(angle_power=base['angle_power'], center_fill=base['center_fill'], field_scale=multiplier)
        trials.append(candidate)
        print('Spatial gain trial', candidate, flush=True)
    return min(trials, key=lambda row: row['loss']), trials


def fit_visibility(target, center, runs, domain, base):
    bases = []
    for preview, _, noise, geometry, branch in runs:
        profile = arrays(branch/'profile.npz')
        config = dict(preview.config, gain_field_sd=preview.config['gain_field_sd']*base['field_scale'],
                      emission_blur_px=base['sigma'])
        tuned = profile | dict(median_config=np.array(json.dumps(config)))
        layout = reshape_templates(arrays(branch/'scene.npz'), profile, base['angle_power'], base['center_fill'])
        emitter = LightPreview(preview.reference, tuned, layout, preview.real_geometry, [], 'packed')
        light = emitter.light((0, 0, *preview.reference.shape), config)
        bases.append(((sample(light, geometry), *image_features(light, domain)),
                      (sample(noise, geometry), *image_features(noise, domain))))

    def evaluate(gain):
        values = [summaries(gain*s+n, gain*h+j, [gain*a+b for a,b in zip(d,k)])
                  for (s,h,d), (n,j,k) in bases]
        features = np.mean([v[0] for v in values], axis=0)
        errors = np.log(features/target)**2
        loss = errors[:3].mean()+errors[3]+.5*errors[4]+.5*errors[5]+2*errors[6]
        offset = center-float(np.mean([v[1] for v in values]))
        return float(loss), offset, features

    result = minimize_scalar(lambda g: evaluate(g)[0], bounds=(.55, 1.), method='bounded', options={'xatol': .003})
    if not result.success:
        raise RuntimeError(result.message)
    loss, offset, features = evaluate(result.x)
    return base | dict(gain=float(result.x), offset=offset, loss=loss, calibration_features=features.tolist())


def audit_windows(shape, domain, evaluation, crop, support):
    blocked = binary_dilation(domain, iterations=24)
    for y, x, h, w in [crop, *((y,x,64,64) for y,x in evaluation)]:
        blocked[max(0,y-12):y+h+12, max(0,x-12):x+w+12] = True
    candidates = [(y,x) for y in range(16, shape[0]-64, 64) for x in range(16, shape[1]-64, 64)
                  if not blocked[y:y+64,x:x+64].any() and support[y:y+64,x:x+64].mean() >= .85]
    rng = np.random.default_rng(5151)
    return sorted(candidates[i] for i in rng.permutation(len(candidates))[:8])


def broad_domain(support, fine, evaluation, audit, crop):
    excluded = np.zeros_like(support)
    for y, x, h, w in [crop, *((y,x,64,64) for y,x in [*evaluation, *audit])]:
        excluded[y:y+h,x:x+w] = True
    return support & (fine == 0) & ~binary_dilation(excluded, iterations=32)


def contrast_distribution(frame, points, axes, windows, support):
    selected = np.logical_or.reduce([within(points, y, x, 64, 12) for y, x in windows
                                    if support[y:y+64, x:x+64].mean() >= .75])
    radii, curves = radial_profiles(frame, points[selected], *(axis[selected] for axis in axes))
    _, center, shell = normalize_profiles(radii, curves)
    return dict(count=len(shell), contrast_over_100_adu=int((shell > 100).sum()),
                contrast_quartiles=np.percentile(shell, [25,50,75]).tolist(),
                center_quartiles=np.percentile(center, [25,50,75]).tolist())


def smooth_calibration(shape, points, values, sigma=60.):
    raster = tuple(np.rint(points).astype(int).T)
    counts = np.zeros(shape, dtype=np.float32)
    total = np.zeros(shape, dtype=np.float32)
    np.add.at(counts, raster, 1.)
    np.add.at(total, raster, values)
    # Pseudocounts make the fit revert to its median far from training somas.
    prior = 12/(2*np.pi*sigma**2)
    return (gaussian_filter(total, sigma, mode='constant')+prior*np.median(values))/(gaussian_filter(counts, sigma, mode='constant')+prior)


def fit_spatial_photometry(reference, reference_geometry, runs, domain, base, *, envelope=None):
    def readouts(image, geometry):
        return normalize_profiles(RADII, np.median(sample(image, geometry), axis=2))[1:]

    shape = reference.shape
    observed_center, observed_rim = readouts(reference, reference_geometry)
    points = reference_geometry[0]
    pixels = tuple(np.rint(points).astype(int).T)

    def target_field(values, upper_slope):
        if envelope is None:
            return smooth_calibration(shape, points, values)
        centered = envelope-float(np.mean(envelope[pixels]))
        predictor = centered[pixels]
        clip = np.percentile(values, [5, 95])
        robust = np.clip(values, *clip)
        slope = np.clip(np.dot(predictor, robust-robust.mean())/max(np.dot(predictor, predictor), 1.),
                        0., upper_slope)
        trend = slope*centered
        return trend+smooth_calibration(shape, points, values-trend[pixels])

    target_rim = target_field(np.log(np.maximum(observed_rim, 10)), .02)
    target_center = target_field(observed_center, 1.5)
    layouts, summaries_by_seed = {}, []
    for preview, _, noise, geometry, branch in runs:
        profile = arrays(branch/'profile.npz')
        config = dict(preview.config, gain_field_sd=preview.config['gain_field_sd']*base['field_scale'],
                      amplitude=preview.config['amplitude']*base['gain'], emission_blur_px=base['sigma'])
        tuned = profile | dict(median_config=np.array(json.dumps(config)))
        layout = reshape_templates(arrays(branch/'scene.npz'), profile, base['angle_power'], base['center_fill'])

        def render(scene):
            emitter = LightPreview(reference, tuned, scene, preview.real_geometry, [], 'packed')
            return emitter.light((0, 0, *shape), config)+noise

        _, simulated_rim = readouts(render(layout), geometry)
        source_rim = smooth_calibration(shape, geometry[0], np.log(np.maximum(simulated_rim, 10)))
        gain = np.clip(np.exp(.8*(target_rim-source_rim)), .55, 1.35)
        scales = gain[tuple(np.rint(preview.centers).astype(int).T)]
        corrected = layout | dict(soma_radial_profiles=layout['soma_radial_profiles']*scales[:, None, None])
        raw = render(corrected)
        simulated_center, _ = readouts(raw, geometry)
        # Fit the offset to synthetic centre measurements in the same spatial neighbourhood.
        source_center = smooth_calibration(shape, geometry[0], simulated_center)
        background = target_center-source_center
        layouts[str(preview.seed)] = corrected | dict(background_adu=background, spatial_emission_scale=scales)
        features, center = summaries(sample(raw+background, geometry), *image_features(raw+background, domain))
        summaries_by_seed.append(dict(seed=str(preview.seed), center=center, features=features.tolist(),
            background_p10_p90=np.percentile(background[domain], [10,90]).tolist(),
            gain_p10_p90=np.percentile(scales, [10,90]).tolist()))
    return layouts, summaries_by_seed


def lower_emission(runs, root, scale):
    original, adjusted = {}, {}
    for baseline, _, _, geometry, _ in runs:
        seed = str(baseline.seed)
        branch = root/seed/'conditioned'
        scene = arrays(branch/'scene.npz')
        preview = open_manifest(branch/'manifest.json')
        shape = preview.reference.shape
        light = preview.light((0, 0, *shape), preview.config)
        _, center, _ = normalize_profiles(RADII, np.median(sample(light, geometry), axis=2))
        correction = smooth_calibration(shape, geometry[0], center)*(1-scale)
        original[seed] = scene
        adjusted[seed] = scene | dict(background_adu=scene['background_adu']+correction)
    return original, adjusted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--refine', action='store_true', help='Fit donor arcs and central pedestal')
    mode.add_argument('--stabilize', action='store_true', help='Fit the spatial gain of the refined scene')
    mode.add_argument('--visibility', action='store_true', help='Reduce the high-contrast tail using calibration regions')
    mode.add_argument('--broad', action='store_true', help='Fit visibility across the plane outside both test sets')
    mode.add_argument('--spatial', action='store_true', help='Fit smooth spatial background and rim strength')
    mode.add_argument('--conditioned', action='store_true', help='Condition spatial photometry on the archived coarse envelope')
    mode.add_argument('--soft', action='store_true', help='Compare a low-contrast variant of the conditioned scenes')
    args = parser.parse_args()
    refined_out = OUT.with_name(OUT.name+'_refined')
    stable_out = OUT.with_name(OUT.name+'_stable')
    conditioned_out = OUT.with_name(OUT.name+'_conditioned')
    visibility = args.visibility or args.broad or args.spatial or args.conditioned or args.soft
    out = (OUT.with_name(OUT.name+'_soft') if args.soft else conditioned_out if args.conditioned else OUT.with_name(OUT.name+'_spatial')
           if args.spatial else OUT.with_name(OUT.name+'_broad')
           if args.broad else OUT.with_name(OUT.name+'_visibility')
           if args.visibility else stable_out if args.stabilize else refined_out if args.refine else OUT)
    study = json.loads((ABLATION/'report.json').read_text())
    windows, limits, crop = study['evaluation_windows_yx'], study['display_adu'], study['preset']['crop']
    source = json.loads((SOURCE/'manifest.json').read_text())
    reference_path, masks_path = SOURCE/source['reference'], SOURCE/source['masks']
    out.mkdir(exist_ok=True)
    runs = []
    with ZipFile(DEXTER/source['source_run']/'dataset.zip') as archive:
        profile = arrays(BytesIO(archive.read('profile.npz')))
        entries = json.loads(archive.read('report.json'))['scenes']
        annotation = annotation_geometry(json.loads(archive.read('soma.json')))
        for entry, row in zip(entries, study['verification'], strict=True):
            seed = row['seed']
            branch = RAYS/seed/'rays-8'
            preview = open_manifest(branch/'manifest.json')
            layout = arrays(BytesIO(archive.read(entry['path'])))
            assert str(int(layout['seed'])) == seed
            archived = LightPreview(preview.reference, profile, layout, preview.real_geometry, [], 'packed')
            if not runs:
                domain = calibration_domain(preview.reference, annotation[0], windows, preview.allowed,
                                            preview.background_weights[0])
                audit = audit_windows(preview.reference.shape, domain, windows, crop, preview.allowed) if visibility else []
                if visibility and len(audit) < 4:
                    raise ValueError('Not enough independent audit windows.')
                if args.broad or args.spatial or args.conditioned or args.soft:
                    domain = broad_domain(preview.allowed, preview.background_weights[0], windows, audit, crop)
                ref_geometry = select(preview.real_geometry, domain)
                ref = preview.reference.astype(np.float32)
                target, center = summaries(sample(ref, ref_geometry), *image_features(ref, domain))
                print(f'Calibration: {domain.sum()} pixels, {len(ref_geometry[0])} reference somas', flush=True)
            full = (0, 0, *preview.reference.shape)
            chosen = select((preview.centers, *(preview.geometry[key] for key in AXES)), domain)
            runs.append((preview, preview.light(full, preview.config), archived.noise, chosen, branch))
    trials = []
    adjusted = {}
    if args.soft:
        first = json.loads((conditioned_out/'report.json').read_text())['settings']['conditioned']
        scale = .85
        original, adjusted = lower_emission(runs, conditioned_out, scale)
        settings = dict(conditioned=first, soft=first | dict(gain=first['gain']*scale, emission_scale=scale))
    elif args.spatial or args.conditioned:
        first = json.loads((stable_out/'report.json').read_text())['settings']['stable']
        first.pop('calibration_features', None)
        name = 'conditioned' if args.conditioned else 'spatial'
        envelope = gaussian_filter(profile['median_envelope'], 12.) if args.conditioned else None
        adjusted, trials = fit_spatial_photometry(ref, ref_geometry, runs, domain, first, envelope=envelope)
        settings = dict(stable=first) | {name: first | dict(background_bandwidth_px=60.,
                                                            coarse_reference_envelope=args.conditioned)}
    elif visibility:
        first = json.loads((stable_out/'report.json').read_text())['settings']['stable']
        fitted = fit_visibility(target, center, runs, domain, first)
        first.pop('calibration_features', None)
        settings = dict(stable=first, visibility=fitted)
    elif args.stabilize:
        first = json.loads((refined_out/'report.json').read_text())['settings']['refined']
        first.pop('calibration_features', None)
        stable, trials = fit_spatial_gain(target, center, runs, domain, first)
        settings = dict(refined=first, stable=stable)
    elif args.refine:
        first = json.loads((OUT/'report.json').read_text())['settings']['calibrated']
        first.pop('calibration_features', None)
        refined, trials = fit_refinement(target, center, runs, domain)
        settings = dict(calibrated=first, refined=refined)
    else:
        settings = {'intensity': fit(target, center, runs, domain, [0.]),
                    'calibrated': fit(target, center, runs, domain, np.arange(.35, 1.51, .10))}
    print(settings, flush=True)
    y, x, h, w = crop
    records = []
    audit_records = []
    for preview, _, noise, _, branch in runs:
        seed = str(preview.seed)
        reference = preview.reference
        root = out/seed
        root.mkdir(exist_ok=True)
        initial = arrays(branch/'scene.npz')
        profile = arrays(branch/'profile.npz')
        core = arrays(CORE/f'seed-{seed}'/'core-4'/'scene.npz')['image_structured']
        frames = {'reference': reference, 'core-4': core, 'initial': initial['image_structured']}
        for name, row in settings.items():
            output = root/name
            output.mkdir(exist_ok=True)
            config = dict(preview.config, amplitude=preview.config['amplitude']*row['gain'],
                          emission_blur_px=row['sigma'])
            if 'field_scale' in row:
                config['gain_field_sd'] *= row['field_scale']
            tuned = profile | dict(median_config=np.array(json.dumps(config)))
            if args.soft and name == 'conditioned':
                layout = original[seed]
            elif name in ('spatial', 'conditioned', 'soft'):
                layout = adjusted[seed]
            elif 'angle_power' in row:
                layout = reshape_templates(initial, profile, row['angle_power'], row['center_fill'])
            else:
                layout = initial
            if not np.isfinite(layout['soma_radial_profiles']).all():
                raise ValueError(f'Nonfinite radial profile in {name}, seed {seed}.')
            emitter = LightPreview(reference, tuned, layout, preview.real_geometry, source['crops'], 'packed')
            light = emitter.light((0, 0, *reference.shape), config)
            background = layout.get('background_adu', row['offset'])

            def compose(grain):
                return quantize(blend_reference_background(light+grain+background, reference, emitter.background_weights))

            scene = layout | dict(image=compose(0), image_structured=compose(noise))
            np.savez_compressed(output/'scene.npz', **scene)
            np.savez_compressed(output/'profile.npz', **tuned)
            manifest = output/'manifest.json'
            write_json(manifest, source | dict(reference=os.path.relpath(reference_path, output),
                masks=os.path.relpath(masks_path, output), scene='scene.npz', profile='profile.npz',
                uniform_offset_adu=row['offset'], seed=seed, variant=name)
                | ({'background_array': 'background_adu'} if 'background_adu' in layout else {}))
            saved = open_manifest(manifest)
            np.testing.assert_array_equal(saved.light(crop, saved.config), light[y:y+h, x:x+w])
            frames[name] = scene['image_structured']
        images = [display(frame, limits) for frame in frames.values()]
        panel([[im.crop((x,y,x+w,y+h)) for im in images]], list(frames), root/'preset.png', width=240, labels=LABELS)
        panel([[im.crop((j,i,j+64,i+64)) for im in images] for i,j in windows], list(frames),
              root/'windows.png', width=192, labels=LABELS)
        if audit:
            panel([[im.crop((j,i,j+64,i+64)) for im in images] for i,j in audit], list(frames),
                  root/'audit.png', width=192, labels=LABELS)
        for name, frame in frames.items():
            points, *axes = (preview.real_geometry if name == 'reference'
                             else (preview.centers, *(preview.geometry[k] for k in AXES)))
            if name != 'reference':
                values = metrics(frame, points, windows, 64, preview.allowed, axes)
                distribution = contrast_distribution(frame, points, axes, windows, preview.allowed)
                records.append(values | dict(seed=seed, variant=name, distribution=distribution))
            if audit:
                values = metrics(frame, points, audit, 64, preview.allowed, axes)
                distribution = contrast_distribution(frame, points, axes, audit, preview.allowed)
                audit_records.append(values | dict(seed=seed, variant=name, distribution=distribution))
        print(seed, 'calibrated scenes rendered', flush=True)
    reference_distribution = contrast_distribution(reference, preview.real_geometry[0], preview.real_geometry[1:],
                                                   windows, preview.allowed)
    write_json(out/'report.json', dict(settings=settings, trials=trials,
        calibration_target=target.tolist(), calibration_center=center,
        calibration_features=['rim p25','rim p50','rim p75','local sd','relative gradient rms','arc variation','rim p90'],
        calibrated_pixels=int(domain.sum()), calibration_reference_somas=len(ref_geometry[0]),
        calibration_synthetic_somas=[len(run[3][0]) for run in runs],
        reference=study['reference'] | dict(distribution=reference_distribution), records=records,
        audit_windows=audit, audit_records=audit_records))
    variant = ('soft' if args.soft else 'conditioned' if args.conditioned else 'spatial' if args.spatial
               else 'visibility' if visibility
               else 'stable' if args.stabilize else 'refined' if args.refine else 'calibrated')
    sections = ''.join(f'<h2>Seed {p.seed}</h2><img src="{p.seed}/preset.png">'
        f'<p><a href="{p.seed}/windows.png">Отложенные окна</a> · '
        + (f'<a href="{p.seed}/audit.png">Дополнительные окна</a> · ' if audit else '')
        +
        f'<a href="{p.seed}/{variant}/manifest.json">Манифест Light Lab</a></p>' for p, *_ in runs)
    (out/'index.html').write_text(f'''<!doctype html><meta charset="utf-8"><title>Калибровка 8 лучей</title>
<style>body{{max-width:1240px;margin:2rem auto;font:16px system-ui}}img{{max-width:100%}}</style>
<h1>Калибровка свечения восьми лучей · fish001/z002</h1><p><a href="report.json">Параметры и метрики</a></p>{sections}''')


if __name__ == '__main__':
    main()
