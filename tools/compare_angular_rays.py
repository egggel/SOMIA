"""Replay four or eight donor rays on the paired Figure 5l,m Light Lab layouts."""

from io import BytesIO
import json
import os
from zipfile import ZipFile

import numpy as np
from scipy.integrate import trapezoid
import tifffile

from analyze_somas import measure
from build_figure5lm_light import ABLATION, DEXTER, OUT as CORE, SOURCE, display, metrics, quantize, write_json
from calibration_lab.light import LightPreview, arrays, mask_geometry, open_manifest
from compare_radial_edges import OUT as EDGES, REPLAY, panel
from compare_radial_profiles import OUT as INSIDE, contour_ray_scale
from soma_shell_model import interpolate_radial_rays
from training.plane20.generate_median import AXES, extend_mask_light
from training.plane20.photometry import blend_reference_background, reference_background_weights

OUT = INSIDE.with_name('figure5lm_angular_rays')
BASE = EDGES.with_name(EDGES.name+'_weak')
LABELS = {'reference': 'Референс', 'core-4': 'Текущий core-4', 'radial': 'Радиальный профиль',
          'rays-4': '4 луча одного донора', 'rays-8': '8 лучей одного донора'}


def direction_indices(offsets, count):
    return (offsets[..., None]+np.arange(count)*(64//count)) % 64


def choose_rays(polar, bank, seed, radii):
    donors = bank['radial_profile_donor']
    rng = np.random.default_rng(np.random.SeedSequence([seed, 4821]))
    offsets = rng.integers(64, size=len(donors))
    raw = polar[donors]
    floor = np.percentile(np.median(raw, axis=2), 10, axis=1)[:, None, None]
    positive = np.maximum(raw-floor, 0)
    target = trapezoid(bank['soma_radial_profiles']*radii, radii, axis=1)
    result = {}
    for count in (4, 8):
        profiles = np.take_along_axis(positive, direction_indices(offsets, count)[:, None, :], axis=2)
        flux = trapezoid(profiles.mean(axis=2)*radii, radii, axis=1)
        if np.any(flux <= 0):
            raise ValueError('A selected donor has no positive emission.')
        result[count] = (profiles*(target/flux)[:, None, None]).astype(np.float32)
        np.testing.assert_allclose(trapezoid(result[count].mean(axis=2)*radii, radii, axis=1), target,
                                   rtol=1e-6, atol=1e-8)
    return result, offsets


def replay(annotations, distances, tail, limits):
    data = arrays(REPLAY)
    by_number = {item.get('number', i+1): item for i, item in enumerate(annotations)}
    rows = []
    errors = []
    for number, original, mask, rendered, raw, origin in zip(
            data['soma_numbers'], data['real_adu'], data['masks'], data['symmetric_adu'],
            data['rays_adu'], data['origins_yx'], strict=True):
        contour = np.asarray(by_number[number]['points_xy'], float)
        geometry = measure(contour)
        center = np.array([geometry['centroid_x'], geometry['centroid_y']])-.5
        pixels = np.column_stack(np.nonzero(mask))[:, ::-1]+origin[::-1]
        vectors = pixels-center
        nonzero = (vectors != 0).any(axis=1)
        rho = np.zeros(len(vectors))
        rho[nonzero] = 1/contour_ray_scale(contour-.5, center, vectors[nonzero])
        theta = np.radians(geometry['orientation_deg'])
        x, y = vectors.T
        angle = np.arctan2((-x*np.sin(theta)+y*np.cos(theta))/geometry['minor_axis_px'],
                           (x*np.cos(theta)+y*np.sin(theta))/geometry['major_axis_px'])
        floor = float(np.percentile(np.median(raw, axis=1), 10))
        images = [original, floor+extend_mask_light(np.where(mask, rendered-floor, 0.), mask, distances, tail)]
        offset = np.asarray(int(number) % 64)
        for count in (4, 8):
            directional = raw[:, direction_indices(offset, count)]
            values = interpolate_radial_rays(rho, angle-float(offset)*2*np.pi/64, data['radii'],
                                             directional, extend_edge=True)
            signal = np.zeros(mask.shape)
            signal[mask] = values-floor
            images.append(floor+extend_mask_light(signal, mask, distances, tail))
        rows.append([display(value, limits) for value in images])
        errors.append(dict(soma=int(number), mae_adu={name: float(np.abs(value[mask]-original[mask]).mean())
            for name, value in zip(('radial', 'rays-4', 'rays-8'), images[1:], strict=True)}))
    panel(rows, ['reference', 'radial', 'rays-4', 'rays-8'], OUT/'eight-somas.png', width=196,
          row_labels=[f'Сома {n}' for n in data['soma_numbers']], labels=LABELS)
    return errors


def main():
    study = json.loads((ABLATION/'report.json').read_text())
    source = json.loads((SOURCE/'manifest.json').read_text())
    archive_path = DEXTER/source['source_run']/'dataset.zip'
    reference_path, masks_path = SOURCE/source['reference'], SOURCE/source['masks']
    reference = tifffile.imread(reference_path)
    real_geometry = mask_geometry(masks_path)
    windows, limits, crop = study['evaluation_windows_yx'], study['display_adu'], study['preset']['crop']
    y, x, h, w = crop
    crop_slice = np.s_[y:y+h, x:x+w]
    full = (0, 0, *reference.shape)
    OUT.mkdir(exist_ok=True)
    records = []
    data = arrays(INSIDE/'bank.npz')
    radii, polar = data['radii'], data['polar_adu']
    with ZipFile(archive_path) as archive:
        profile = arrays(BytesIO(archive.read('profile.npz')))
        archived = json.loads(archive.read('report.json'))['scenes']
        annotations = json.loads(archive.read('soma.json'))['annotations']
        for index, (info, check) in enumerate(zip(archived, study['verification'], strict=True)):
            seed = check['seed']
            archived_scene = arrays(BytesIO(archive.read(info['path'])))
            assert str(int(archived_scene['seed'])) == seed
            parent = BASE/seed/'exponential'
            baseline = open_manifest(parent/'manifest.json')
            bank = arrays(parent/'scene.npz')
            fitted = arrays(parent/'profile.npz')
            tail = bank['soma_radial_edge_weights']
            assert np.all(tail == tail[0])
            if index == 0:
                isolated = replay(annotations, fitted['soma_radial_edge_px'], tail[0], limits)
            weights = reference_background_weights(fitted['reference_background_support'])
            noise = LightPreview(reference, profile, archived_scene, real_geometry, [], 'packed').noise
            offset = check['offset']
            light = baseline.light(full, baseline.config)

            def compose(signal, grain=0):
                return quantize(blend_reference_background(signal+grain+offset, reference, weights))

            np.testing.assert_array_equal(compose(light, noise), bank['image_structured'])
            core = arrays(CORE/f'seed-{seed}'/'core-4'/'scene.npz')['image_structured']
            frames = {'reference': reference, 'core-4': core, 'radial': bank['image_structured']}
            trajectories, phases = choose_rays(polar, bank, int(seed), radii)
            branch = OUT/seed
            for count, curves in trajectories.items():
                variant = f'rays-{count}'
                config = dict(baseline.config, angular_sd=0.)
                tuned = fitted | dict(median_config=np.array(json.dumps(config)))
                scene = bank | dict(soma_radial_profiles=curves, donor_ray_offset=phases)
                preview = LightPreview(reference, tuned, scene, real_geometry, source['crops'], 'packed')
                signal = preview.light(full, config)
                scene |= dict(image=compose(signal), image_structured=compose(signal, noise))
                output = branch/variant
                output.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(output/'scene.npz', **scene)
                np.savez_compressed(output/'profile.npz', **tuned)
                manifest = output/'manifest.json'
                write_json(manifest, source | dict(reference=os.path.relpath(reference_path, output),
                    masks=os.path.relpath(masks_path, output), scene='scene.npz', profile='profile.npz',
                    uniform_offset_adu=offset, seed=seed, variant=variant))
                saved = open_manifest(manifest)
                np.testing.assert_array_equal(saved.light(crop, saved.config), signal[crop_slice])
                frames[variant] = scene['image_structured']

            images = [display(frame, limits) for frame in frames.values()]
            panel([[im.crop((x, y, x+w, y+h)) for im in images]], list(frames), branch/'preset.png',
                  width=240, labels=LABELS)
            panel([[im.crop((j, i, j+64, i+64)) for im in images] for i, j in windows], list(frames),
                  branch/'windows.png', width=196, labels=LABELS)
            for name, frame in frames.items():
                if name != 'reference':
                    values = metrics(frame, bank['centers'], windows, 64, fitted['neuron_support'],
                                     [bank[key] for key in AXES])
                    records.append(values | dict(seed=seed, variant=name))
            print(seed, '4 and 8 donor rays rendered', flush=True)
    write_json(OUT/'report.json', dict(records=records, isolated_replay=isolated, reference=study['reference'], display_adu=limits,
        rays=[4, 8], donors=len(polar), angle_interpolation='periodic raised cosine',
        decay_scale_px=.75, tail_max_px=2, tail_scale=float(tail[0, 0])))
    sections = ''.join(f'<h2>Seed {check["seed"]}</h2><img src="{check["seed"]}/preset.png">'
        f'<p><a href="{check["seed"]}/windows.png">Восемь отложенных окон</a> · Light Lab · '
        + ' · '.join(f'<a href="{check["seed"]}/rays-{n}/manifest.json">{n} лучей</a>' for n in (4, 8))
        + '</p>' for check in study['verification'])
    (OUT/'index.html').write_text(f'''<!doctype html><meta charset="utf-8"><title>Профили по направлениям</title>
<style>body{{max-width:1240px;margin:2rem auto;padding:0 1rem;font:16px system-ui}}img{{max-width:100%}}</style>
<h1>Четыре и восемь лучей одной сомы · fish001/z002</h1>
<p><a href="eight-somas.png">Восемь реальных сом</a> · <a href="report.json">Настройки и измерения</a></p>
{sections}''')


if __name__ == '__main__':
    main()
