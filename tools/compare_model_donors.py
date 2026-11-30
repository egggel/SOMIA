"""Recalibrate the eight-ray experiment from second-round U-Net contours."""

from io import BytesIO
import json
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from build_figure5lm_light import ABLATION, DEXTER, SOURCE, display, metrics, quantize, write_json
from calibrate_angular_scene import (AXES, RADII, OUT as CAL, broad_domain, contrast_distribution,
                                    fit_spatial_photometry, sample, select, smooth_calibration)
from calibration_lab.light import LightPreview, arrays, open_manifest
from compare_angular_rays import choose_rays
from compare_radial_edges import OUT as EDGES, panel
from compare_radial_profiles import contour_rays, manual_contours
from soma_shell_model import normalize_profiles
from training.plane20.photometry import blend_reference_background

OUT = CAL.with_name('figure5lm_model_donors')
EXPORT = Path('outputs/segmentation-preview')
THRESHOLD, NEIGHBOR_RADIUS = .4, 25.
LABELS = {'reference': 'Референс', 'previous': 'Ручной банк + Cellpose', 'model': 'Контуры модели'}


def model_bank(reference, domain):
    meta = json.loads((EXPORT/'candidates.json').read_text())
    lo, hi = np.percentile(reference, [5,95])
    rendered = (np.clip((reference.astype(np.float32)-lo)/max(hi-lo, 1e-6), 0, 1)*255).astype(np.uint8)
    with Image.open(EXPORT/'scene.png') as saved:
        np.testing.assert_array_equal(rendered, np.asarray(saved))
    candidates = meta.pop('candidates')
    scores = np.asarray([c['score'] for c in candidates])
    centers = np.asarray([c['center'][::-1] for c in candidates])-.5
    y, x = np.rint(centers).astype(int).T
    marked = np.flatnonzero((scores >= THRESHOLD) & domain[y,x])
    graph = cKDTree(centers[marked]).query_ball_point(centers[marked], NEIGHBOR_RADIUS, return_length=True)-1
    clustered = marked[graph>=2]
    # The export suppresses centres within one pixel. Remove remaining near-identical raster masks.
    by_score = sorted(clustered, key=lambda i: (-scores[i], i))
    accepted = {}
    for i in by_score:
        obj = candidates[i]
        pixels = np.concatenate([np.arange(start, start+length) for start,length in obj['runs']])
        yy, xx = np.unravel_index(pixels, reference.shape)
        if not domain[yy,xx].all():
            continue
        if any(np.linalg.norm(centers[i]-centers[j]) <= 12 and
               (overlap := np.intersect1d(pixels, old, assume_unique=True).size) >= .6*(len(pixels)+len(old)-overlap)
               for j, old in accepted.items()):
            continue
        accepted[i] = pixels
    # Count neighbours among the distinct usable masks that remain in the training region.
    ids = np.array(sorted(accepted))
    graph = cKDTree(centers[ids]).query_ball_point(centers[ids], NEIGHBOR_RADIUS, return_length=True)-1
    ids = ids[graph>=2]
    entries = [dict(confidence='confident', truncated=False,
                    points_xy=max(candidates[i]['contours'], key=len)) for i in ids]
    geometry, polygons, selected = manual_contours(dict(annotations=entries), np.array([[-1000,-1000]]))
    radii = np.linspace(0., 1., 41)
    retained, rays = [], []
    for i in selected:
        try:
            curve = contour_rays(reference, polygons[i], *(v[i] for v in geometry), radii)
        except ValueError:
            continue
        emission = np.maximum(curve-np.percentile(np.median(curve, axis=1), 10), 0.)
        if not all(emission[:,phase::8].sum() > 1 for phase in range(8)):
            continue
        retained.append(i)
        rays.append(curve)
    if len(rays) < 51:
        raise ValueError('Too few usable predicted contours.')
    return tuple(v[retained] for v in geometry), np.stack(rays), radii, meta | dict(
        exported=len(candidates), score_pass=int((scores>=THRESHOLD).sum()), domain_pass=len(marked),
        with_neighbors=len(clustered), distinct_with_neighbors=len(ids), usable=len(rays),
        threshold=THRESHOLD, radius_px=NEIGHBOR_RADIUS, min_neighbors=2)


def main():
    previous = CAL.with_name(CAL.name+'_soft')
    prior = json.loads((previous/'report.json').read_text())
    base = prior['settings']['conditioned']
    scale = prior['settings']['soft']['emission_scale']
    study = json.loads((ABLATION/'report.json').read_text())
    windows, audit, crop = study['evaluation_windows_yx'], prior['audit_windows'], study['preset']['crop']
    source = json.loads((SOURCE/'manifest.json').read_text())
    ref_path, mask_path = SOURCE/source['reference'], SOURCE/source['masks']
    runs = []
    OUT.mkdir(exist_ok=True)
    with ZipFile(DEXTER/source['source_run']/'dataset.zip') as archive:
        archive_profile = arrays(BytesIO(archive.read('profile.npz')))
        archived = json.loads(archive.read('report.json'))['scenes']
        for entry, check in zip(archived, study['verification'], strict=True):
            seed = check['seed']
            prior_branch = previous/seed/'soft'
            control = open_manifest(prior_branch/'manifest.json')
            ref = control.reference.astype(np.float32)
            if not runs:
                domain = broad_domain(control.allowed, control.background_weights[0], windows, audit, crop)
                model_geometry, polar, radii, provenance = model_bank(ref, domain)
                print(f"Model bank and calibration targets: {provenance['usable']} masks", flush=True)
            original = arrays(BytesIO(archive.read(entry['path'])))
            assert str(int(original['seed'])) == seed
            noise = LightPreview(control.reference, archive_profile, original, control.real_geometry, [], 'packed').noise
            ray_branch = CAL.with_name('figure5lm_angular_rays')/seed/'rays-8'
            scene = arrays(ray_branch/'scene.npz')
            profile = arrays(ray_branch/'profile.npz')
            # The integral target is held fixed, as with the manually measured donor bank.
            ray_preset = open_manifest(ray_branch/'manifest.json')
            rng = np.random.default_rng(np.random.SeedSequence([int(seed), 7729]))
            donors = rng.integers(len(polar), size=len(control.centers))
            radial_average = scene['soma_radial_profiles'].mean(axis=2)
            rays, phases = choose_rays(polar, dict(radial_profile_donor=donors, soma_radial_profiles=radial_average),
                                        int(seed), radii)
            work = OUT/seed/'model_input'
            work.mkdir(parents=True, exist_ok=True)
            model_scene = scene | dict(soma_radial_profiles=rays[8], donor_ray_offset=phases, radial_profile_donor=donors)
            np.savez_compressed(work/'scene.npz', **model_scene)
            np.savez_compressed(work/'profile.npz', **profile)
            fit_geometry = select((control.centers, *(control.geometry[key] for key in AXES)), domain)
            runs.append((ray_preset, None, noise, fit_geometry, work))

    layouts, training = fit_spatial_photometry(ref, model_geometry, runs, domain, base,
                                              envelope=gaussian_filter(archive_profile['median_envelope'],12.))
    records = []
    y,x,h,w = crop
    for preview, _, noise, geometry, work in runs:
        seed = str(preview.seed)
        reference = preview.reference
        initial = layouts[seed]
        fitted = arrays(work/'profile.npz')
        config = dict(preview.config, gain_field_sd=preview.config['gain_field_sd']*base['field_scale'],
                      amplitude=preview.config['amplitude']*base['gain'], emission_blur_px=base['sigma'])
        conditioned = fitted | dict(median_config=np.array(json.dumps(config)))
        p = LightPreview(reference, conditioned, initial, preview.real_geometry, [], 'packed')
        light = p.light((0, 0, *reference.shape), config)
        _, center, _ = normalize_profiles(RADII, np.median(sample(light, geometry), axis=2))
        background = initial['background_adu']+(1-scale)*smooth_calibration(reference.shape, geometry[0], center)
        config['amplitude'] *= scale
        tuned = fitted | dict(median_config=np.array(json.dumps(config)))
        def compose(grain):
            return quantize(blend_reference_background(light*scale+grain+background, reference, p.background_weights))
        scene = initial | dict(image=compose(0), image_structured=compose(noise), background_adu=background)
        result = OUT/seed/'model'
        result.mkdir(exist_ok=True)
        np.savez_compressed(result/'scene.npz', **scene)
        np.savez_compressed(result/'profile.npz', **tuned)
        write_json(result/'manifest.json', source | dict(reference=os.path.relpath(ref_path,result), masks=os.path.relpath(mask_path,result),
            scene='scene.npz', profile='profile.npz', background_array='background_adu', seed=seed, variant='model'))
        saved = open_manifest(result/'manifest.json')
        np.testing.assert_allclose(saved.light(crop, config), light[y:y+h,x:x+w]*scale, rtol=1e-6, atol=1e-4)
        old = arrays(previous/seed/'soft'/'scene.npz')
        for key in ('centers','instance_offsets','instance_pixel_index','growth_reach'):
            np.testing.assert_array_equal(scene[key], old[key])
        frames = dict(reference=reference, previous=old['image_structured'], model=scene['image_structured'])
        visuals = [display(frame,study['display_adu']) for frame in frames.values()]
        panel([[v.crop((x,y,x+w,y+h)) for v in visuals]], list(frames), OUT/seed/'preset.png', width=270, labels=LABELS)
        for group, boxes in (('control',windows),('audit',audit)):
            panel([[v.crop((j,i,j+64,i+64)) for v in visuals] for i,j in boxes], list(frames), OUT/seed/f'{group}.png',
                  width=192, labels=LABELS)
            for name, frame in frames.items():
                points,*axes = preview.real_geometry if name=='reference' else (p.centers,*(p.geometry[k] for k in AXES))
                records.append(metrics(frame,points,boxes,64,p.allowed,axes) | dict(seed=seed, group=group,
                    variant=name, distribution=contrast_distribution(frame,points,axes,boxes,p.allowed)))
        print(seed, 'comparison rendered', flush=True)
    write_json(OUT/'report.json',dict(candidates=provenance, training=training, model_targets=len(model_geometry[0]),
        controls=windows, audit=audit, records=records, settings=base | dict(final_emission_scale=scale)))
    sections = ''.join(f'<h2>{p.seed}</h2><img width="810" src="{p.seed}/preset.png">'
        f'<p><a href="{p.seed}/control.png">Основные окна</a> · <a href="{p.seed}/audit.png">Дополнительные окна</a> · '
        f'<a href="{p.seed}/model/manifest.json">Light Lab</a></p>' for p,*_ in runs)
    (OUT/'index.html').write_text(f'<!doctype html><meta charset="utf-8"><title>Контуры второй итерации</title>'
        f'<h1>Вторая итерация · донорские лучи и цели подгонки</h1><a href="report.json">Отчёт</a>{sections}')


if __name__ == '__main__':
    main()
