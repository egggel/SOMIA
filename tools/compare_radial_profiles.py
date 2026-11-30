"""Compare complete empirical and FPCA radial profiles on saved Light Lab scenes."""

import csv
from io import BytesIO
import json
import os
from zipfile import ZipFile

import numpy as np
from matplotlib.figure import Figure
from matplotlib.path import Path as Polygon
from PIL import Image, ImageDraw, ImageFont
from scipy.integrate import trapezoid
import tifffile

from analyze_somas import measure
from build_figure5lm_light import (ABLATION, DEXTER, OUT as BASE, SOURCE, display, metrics,
                                   quantize, within, write_json)
from calibration_lab.light import LightPreview, annotation_geometry, arrays, mask_geometry, open_manifest
from soma_shell_model import radial_profiles, shell_patch
from training.plane20.generate_median import AXES, light_strength
from training.plane20.photometry import (BACKGROUND_BLEND, blend_reference_background,
                                         reference_background_weights)
from training.plane20.soma_growth import light_reaches

PREVIOUS = BASE.with_name('figure5lm_radial_profiles')
OUT = BASE.with_name('figure5lm_radial_profiles_inside')
LABELS = {'reference': 'Референс', 'core-4': 'Текущий core-4',
          'empirical': 'Банк внутри маски', 'fpca': 'PCA внутри маски'}
ABLATION_LABELS = LABELS | {'old': 'Старый банк', 'clipped': 'Те же профили, обрезка'}


def unit_flux(radii, curves):
    return curves / trapezoid(curves*radii, radii, axis=-1)[..., None]


def contour_ray_scale(polygon, center, direction):
    start = polygon-center
    edge = np.roll(start, -1, axis=0)-start

    def cross(a, b):
        return a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]

    denominator = cross(direction[:, None], edge)
    with np.errstate(divide='ignore', invalid='ignore'):
        distance = cross(start, edge)/denominator
        position = cross(start, direction[:, None])/denominator
    valid = (distance > 0) & np.isfinite(distance) & (position >= 0) & (position <= 1)
    reach = np.where(valid, distance, np.inf).min(axis=1)
    if not np.isfinite(reach).all():
        raise ValueError('Ray failed to intersect the hand contour.')
    return reach


def contour_rays(reference, polygon, center_yx, major, minor, angle, radii, *, outside=False):
    phase = np.arange(64)*2*np.pi/64
    angle = np.radians(angle)
    u, v = major/2*np.cos(phase), minor/2*np.sin(phase)
    direction = np.column_stack((u*np.cos(angle)-v*np.sin(angle), u*np.sin(angle)+v*np.cos(angle)))
    center = center_yx[::-1]
    reach = contour_ray_scale(polygon, center, direction)
    if outside:
        unit = direction/np.linalg.norm(direction, axis=1, keepdims=True)
        points = center+reach[:, None]*direction+radii[:, None, None]*unit
    else:
        points = center+radii[:, None, None]*reach[:, None]*direction
    base = np.floor(points).astype(int)
    fraction = points-base
    offsets = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    neighbors = base[:, :, None, :]+offsets
    shape_xy = np.array(reference.shape[::-1])
    visible = ((neighbors >= 0) & (neighbors < shape_xy)).all(axis=-1)
    path = Polygon(np.vstack((polygon, polygon[0])), closed=True)
    inside = path.contains_points(neighbors.reshape(-1, 2), radius=1e-7).reshape(visible.shape)
    weights = np.where(offsets, fraction[:, :, None, :], 1-fraction[:, :, None, :]).prod(axis=-1)
    weights *= (inside != outside) & visible
    x, y = np.clip(neighbors, 0, shape_xy-1).transpose(3, 0, 1, 2)
    total = weights.sum(axis=2)
    result = (reference[y, x]*weights).sum(axis=2)/np.maximum(total, 1e-12)
    for index in range(result.shape[1]):
        good = total[:, index] > 0
        if not good.any():
            raise ValueError('No pixels on the requested side of a calibration ray.')
        result[~good, index] = np.interp(radii[~good], radii[good], result[good, index])
    return result


def manual_contours(soma, windows):
    annotation = annotation_geometry(soma)
    centers, major, _, _ = annotation
    polygons = []
    for item in soma['annotations']:
        if item['confidence'] == 'confident' and not item['truncated']:
            row = measure(item['points_xy'])
            if all(np.isfinite(list(row.values()))) and row['minor_axis_px'] >= 2:
                polygon = np.asarray(item['points_xy'], float)-.5
                polygons.append(polygon)
    assert len(polygons) == len(centers)
    windows = np.asarray(windows)
    points = centers[:, None, :]
    reach = np.array([np.linalg.norm(polygon-center[::-1], axis=1).max()
                      for polygon, center in zip(polygons, centers)])[:, None, None]+1
    overlap = (points+reach >= windows) & (points-reach < windows+64)
    keep = ~overlap.all(axis=-1).any(axis=-1)
    keep &= [Polygon(np.vstack((p, p[0])), closed=True).contains_point(c[::-1])
             for p, c in zip(polygons, centers)]
    return annotation, polygons, np.flatnonzero(keep)


def profile_bank(reference, soma, windows):
    annotation, polygons, selected = manual_contours(soma, windows)
    radii = np.linspace(0, 1, 41)
    polar = np.stack([contour_rays(reference, polygons[i], *(values[i] for values in annotation), radii)
                      for i in selected])
    raw = np.median(polar, axis=2)
    floor = np.percentile(raw, 10, axis=1, keepdims=True)
    emission = np.maximum(raw-floor, 0)
    valid = emission.max(axis=1) > 1
    _, ellipse = radial_profiles(reference, *(values[selected[valid]] for values in annotation), radii,
                                 return_samples=True)
    return radii, unit_flux(radii, emission[valid]), raw[valid], polar[valid], ellipse


def sample_profiles(radii, bank, config, seed, count):
    mean = bank.mean(axis=0)
    _, singular, components = np.linalg.svd(bank-mean, full_matrices=False)
    basis = components[:3]
    scores = (bank-mean) @ basis.T
    rng = np.random.default_rng(np.random.SeedSequence([seed, 7729]))
    donor = rng.integers(len(bank), size=count)
    # A small kernel around each donor score vector gives new, paired draws.
    score = scores[donor]+rng.normal(size=(count, len(basis)))*(.2*scores.std(axis=0))
    reconstructed = np.maximum(mean+score @ basis, 0)
    fitted = unit_flux(radii, reconstructed)

    peak, width, fill = (config[key] for key in ('peak', 'width', 'core_fill'))
    nominal_r = np.linspace(0, 1, 401)
    half = .7*peak*np.log(2)**(1/8)
    nominal = ((1-fill)*np.exp(-.5*((nominal_r-peak)/width)**2)
               + fill*np.exp(-np.log(2)*(nominal_r/half)**4))
    flux = trapezoid(nominal*nominal_r, nominal_r)
    curves = {name: (values*flux).astype(np.float32)
              for name, values in (('empirical', bank[donor]), ('fpca', fitted))}
    return curves, donor, (singular[:3]**2/np.sum(singular**2)).tolist()


def evaluation_curves(image, geometry, windows):
    points = geometry[0]
    keep = np.logical_or.reduce([within(points, y, x, 64, 12) for y, x in windows])
    radii, curves = radial_profiles(image, *(values[keep] for values in geometry))
    return curves-curves[:, radii <= .25].mean(axis=1, keepdims=True)


def mask_overlaps(layout, owners):
    pixels = layout['instance_pixel_index']
    instances = np.repeat(np.arange(len(layout['centers'])), np.diff(layout['instance_offsets']))
    shared = np.bincount(pixels) > 1
    contacts = []
    for left, right in ((owners[:, :-1], owners[:, 1:]), (owners[:-1], owners[1:])):
        touch = (left >= 0) & (right >= 0) & (left != right)
        contacts.append(np.sort(np.column_stack((left[touch], right[touch])), axis=1))
    pairs = np.unique(np.concatenate(contacts), axis=0)
    return dict(somas=len(layout['centers']), shared_pixels=int(shared.sum()),
                intersecting_somas=int(len(np.unique(instances[shared[pixels]]))),
                touching_somas=int(len(np.unique(pairs))), touching_pairs=len(pairs))


def light_overlaps(preview):
    config = preview.config
    field, noise, coeffs, _ = preview.fields()
    amplitudes = light_strength(field, preview.centers, config, noise)
    scales = light_reaches(preview.growth_reach)
    owners = preview.growth_owners
    total = outside = other = 0.
    strong = 0
    for i, center in enumerate(preview.centers):
        template = None if preview.radial_profiles is None else (preview.radial_radii, preview.radial_profiles[i])
        origin, patch, _ = shell_patch(center, *(preview.geometry[key][i] for key in AXES),
            True, config['core_fill'], config['blur_px'], peak_radius=config['peak'], width=config['width'],
            radial_scale=scales[i], angular_coefficients=config['angular_sd']*coeffs[i],
            core_power=config['core_power'], radial_profile=template)
        start, stop = np.maximum(0, origin), np.minimum(owners.shape, origin+patch.shape)
        zone = tuple(slice(a, b) for a, b in zip(start, stop))
        local = tuple(slice(a-o, b-o) for a, b, o in zip(start, stop, origin))
        values = patch[local]*preview.edge_gain[zone]*amplitudes[i]
        foreign = (owners[zone] != i) & (owners[zone] >= 0)
        total += values.sum(dtype=float)
        outside += values[owners[zone] != i].sum(dtype=float)
        other += values[foreign].sum(dtype=float)
        strong += bool(values.max() > 0 and np.any(values[foreign] >= .1*values.max()))
    return dict(outside_fraction=float(outside/total), inside_other_fraction=float(other/total),
                somas_reaching_other_at_10pct=strong)


def rise_widths(radii, curves):
    widths = []
    for curve in curves:
        peak = np.argmax(np.where(radii >= .55, curve, -np.inf))
        center = curve[radii <= .25].mean()
        contrast = curve[peak]-center
        if contrast < 10:
            continue
        edges = []
        for fraction in (.2, .8):
            level = center+fraction*contrast
            lower = np.flatnonzero(curve[:peak] < level)
            if not len(lower):
                break
            i = lower[-1]
            edges.append(np.interp(level, curve[i:i+2], radii[i:i+2]))
        if len(edges) == 2 and edges[1] >= edges[0]:
            widths.append(edges[1]-edges[0])
    return dict(n=len(widths), median=float(np.median(widths)))


def plot_polar(radii, polar, ellipse):
    band = radii >= .55
    peak = radii[band][np.argmax(polar[:, band, :], axis=1)]
    order = np.argsort(np.std(peak, axis=1))
    selected = order[np.round(np.array([.25, .5, .75])*(len(order)-1)).astype(int)]
    figure = Figure(figsize=(11, 6), layout='constrained')
    for j, i in enumerate(selected):
        rays = polar[i]-np.median(polar[i, :10])
        axis = figure.add_subplot(2, 3, j+1)
        axis.imshow(rays.T, aspect='auto', origin='lower', extent=(0, 1, 0, 360), cmap='magma')
        axis.plot(peak[i], (np.arange(64)+.5)*360/64, color='#9DEAF3', lw=1, label='Пик по лучу')
        axis.set(xlabel='Доля пути до контура', ylabel='Угол, °', title=f'Сома {i+1} · карта яркости')
        axis.legend(loc='lower left', fontsize=8)
        axis = figure.add_subplot(2, 3, j+4)
        axis.plot(radii, rays, color='#a24830', alpha=.09, lw=.8)
        axis.plot(radii, np.median(rays, axis=1), color='#a24830', lw=2, label='Медиана по контуру')
        axis.plot(radii, np.median(ellipse[i], axis=1)-np.median(polar[i, :10]), color='#176270',
                  lw=1.5, label='Медиана по эллипсу')
        axis.set(xlabel='Нормированный радиус', ylabel='Яркость, ADU')
        axis.legend(fontsize=8)
    figure.savefig(OUT/'polar.png', dpi=150)


def plot_curves(radii, groups, path, *, ylabel):
    figure = Figure(figsize=(10, 6), layout='constrained')
    axes = figure.subplots(2, 2, sharex=True, sharey=True).ravel()
    for ax, (label, curves) in zip(axes, groups.items()):
        ax.plot(radii, curves.T, color='#3280a3', alpha=.12, linewidth=.8)
        ax.plot(radii, np.median(curves, axis=0), color='#123953', linewidth=2)
        ax.set_title(f'{label} · {len(curves)} профилей')
        ax.axvline(1, color='#666666', linestyle=':', linewidth=1)
        ax.grid(alpha=.16)
    for ax in axes[2:]:
        ax.set_xlabel('Нормированный радиус')
    for ax in axes[::2]:
        ax.set_ylabel(ylabel)
    for ax in axes[len(groups):]:
        ax.set_visible(False)
    figure.savefig(path, dpi=150)


def crop_panel(frames, boxes, output, size):
    gap, header = 5, 34
    canvas = Image.new('RGB', (len(frames)*(size+gap)-gap, header+len(boxes)*(size+gap)-gap), '#242424')
    labels = ImageDraw.Draw(canvas)
    font = ImageFont.truetype('DejaVuSans.ttf', 16)
    for col, (name, image) in enumerate(frames.items()):
        left = col*(size+gap)
        labels.text((left+size/2, header/2), ABLATION_LABELS[name], fill='white', font=font, anchor='mm')
        for row, (y, x, h, w) in enumerate(boxes):
            patch = image.crop((x, y, x+w, y+h)).resize((size, size), Image.Resampling.NEAREST)
            canvas.paste(patch, (left, header+row*(size+gap)))
    canvas.save(output)


def write_gallery(report):
    sections = []
    for seed in report['seeds']:
        images = ''.join(f'<figure><img src="{seed}/{key}.png"><figcaption>{label}</figcaption></figure>'
                         for key, label in LABELS.items())
        sections.append(f'<section><h2>Seed {seed}</h2><div class="frames">{images}</div>'
                        f'<h3>Кроп Light Lab с зерном</h3><img src="{seed}/preset.png">'
                        f'<p><a href="{seed}/windows.png">Все восемь окон оценки</a></p>'
                        f'<p>Манифесты Light Lab · <a href="{seed}/empirical/manifest.json">банк</a> · '
                        f'<a href="{seed}/fpca/manifest.json">PCA</a></p></section>')
    (OUT/'index.html').write_text(f'''<!doctype html>
<html lang="ru"><meta charset="utf-8"><title>Радиальные профили сом · fish001/z002</title>
<style>
body{{font:16px system-ui;background:#191919;color:#eee;max-width:1230px;margin:24px auto;padding:12px}}
a{{color:#a9d4ff}} img{{max-width:100%}} figure{{margin:0}} .frames{{display:grid;grid-template-columns:repeat(4,1fr);gap:8px}}
section{{margin:3rem 0}} figcaption{{text-align:center}}
</style>
<h1>Радиальные профили сом · fish001/z002</h1>
<p><a href="report.json">Параметры</a> · <a href="metrics.csv">Метрики</a> ·
<a href="templates.png">Профили модели</a> · <a href="evaluation.png">Профили на отложенных окнах</a> ·
<a href="polar.png">Карты яркости по углу и радиусу</a></p>
<p><a href="{report['seeds'][0]}/clipping.png">Отдельная проверка обрезки света по маске</a></p>
<p>Общая шкала {report['display_adu'][0]:.0f}–{report['display_adu'][1]:.0f} ADU.</p>
{''.join(sections)}</html>''')


def main():
    study = json.loads((ABLATION/'report.json').read_text())
    template = json.loads((SOURCE/'manifest.json').read_text())
    source = DEXTER/template['source_run']
    archive_report = json.loads((source/'report.json').read_text())
    reference_path = SOURCE/template['reference']
    masks_path = SOURCE/template['masks']
    reference = tifffile.imread(reference_path)
    geometry = mask_geometry(masks_path)
    windows, limits, crop = study['evaluation_windows_yx'], study['display_adu'], study['preset']['crop']
    full = (0, 0, *reference.shape)
    region_weights = reference_background_weights(arrays(ABLATION/'profile.npz')['reference_background_support'])
    OUT.mkdir(parents=True, exist_ok=True)
    records = [study['reference'] | dict(variant='reference', seed='')]
    evaluation = {'reference': evaluation_curves(reference, geometry, windows)}
    seeds = []
    overlaps = {}
    with ZipFile(source/'dataset.zip') as archive:
        profile = arrays(BytesIO(archive.read('profile.npz')))
        soma = json.loads(archive.read('soma.json'))
        radii, bank, raw, polar, elliptical = profile_bank(reference, soma, windows)
        for entry, verification in zip(archive_report['scenes'], study['verification'], strict=True):
            layout = arrays(BytesIO(archive.read(entry['path'])))
            seed = str(int(layout['seed']))
            assert seed == verification['seed']
            seeds.append(seed)
            baseline_path = BASE/f'seed-{seed}'/'core-4'/'manifest.json'
            baseline = open_manifest(baseline_path)
            archived = LightPreview(reference, profile, layout, geometry, [], 'packed')
            offset = verification['offset']
            control = arrays(baseline_path.with_name('scene.npz'))
            baseline_profile = arrays(baseline_path.with_name('profile.npz'))

            def compose(light, noise=0):
                return quantize(blend_reference_background(light+noise+offset, reference, region_weights))

            light = baseline.light(full, baseline.config)
            np.testing.assert_array_equal(control['image'], compose(light))
            np.testing.assert_array_equal(control['image_structured'], compose(light, archived.noise))
            curves, donor, variance = sample_profiles(radii, bank, baseline.config, int(seed), len(baseline.centers))
            folder = OUT/seed
            folder.mkdir(exist_ok=True)
            frames = {'reference': display(reference, limits), 'core-4': display(control['image_structured'], limits)}
            scenes = {'core-4': control}
            previous_path = PREVIOUS/seed/'empirical'/'manifest.json'
            previous = open_manifest(previous_path)
            overlaps[seed] = dict(masks=mask_overlaps(control, baseline.growth_owners),
                                  core_4=light_overlaps(baseline), previous_bank=light_overlaps(previous))
            for name, profiles in curves.items():
                branch = folder/name
                branch.mkdir(exist_ok=True)
                config = dict(baseline.config, mask_radial_light=True)
                tuned = baseline_profile | dict(soma_radial_radii=radii, median_config=np.array(json.dumps(config)))
                scene = layout | dict(soma_radial_profiles=profiles, radial_profile_donor=donor,
                                      background_blend=np.array(BACKGROUND_BLEND))
                preview = LightPreview(reference, tuned, scene, geometry, template['crops'], 'packed')
                signal = preview.light(full, preview.config)
                assert not signal[preview.growth_owners < 0].any()
                scene |= dict(image=compose(signal), image_structured=compose(signal, archived.noise))
                np.savez_compressed(branch/'scene.npz', **scene)
                np.savez_compressed(branch/'profile.npz', **tuned)
                manifest = branch/'manifest.json'
                write_json(manifest, template | dict(reference=os.path.relpath(reference_path, branch),
                    masks=os.path.relpath(masks_path, branch), scene='scene.npz', profile='profile.npz',
                    uniform_offset_adu=offset, seed=seed, variant=name))
                saved = open_manifest(manifest)
                y, x, h, w = crop
                np.testing.assert_array_equal(saved.light(crop, saved.config), signal[y:y+h, x:x+w])
                for key in ('centers', *AXES, 'instance_offsets', 'instance_pixel_index', 'growth_reach'):
                    np.testing.assert_array_equal(scene[key], control[key])
                scenes[name] = scene
                frames[name] = display(scene['image_structured'], limits)

            for name, image in frames.items():
                image.save(folder/f'{name}.png')
            crop_panel(frames, [crop], folder/'preset.png', 288)
            crop_panel(frames, [(y,x,64,64) for y,x in windows], folder/'windows.png', 176)
            if len(seeds) == 1:
                old_manifest = json.loads(previous_path.read_text())
                old_scene = arrays(previous_path.parent/old_manifest['scene'])
                clipped = previous.light(full, previous.config | dict(mask_radial_light=True))
                crop_panel({'reference': frames['reference'], 'old': display(old_scene['image_structured'], limits),
                            'clipped': display(compose(clipped, archived.noise), limits),
                            'empirical': frames['empirical']}, [crop], folder/'clipping.png', 288)
            for name, scene in scenes.items():
                scene_geometry = (scene['centers'], *(scene[key] for key in AXES))
                frame = scene['image_structured']
                values = metrics(frame, scene_geometry[0], windows, 64,
                                 profile['neuron_support'], scene_geometry[1:])
                records.append(values | dict(variant=name, seed=seed))
                if len(seeds) == 1:
                    evaluation[name] = evaluation_curves(frame, scene_geometry, windows)
            if len(seeds) == 1:
                plot_curves(radii, {'Ручная разметка': bank, 'Банк · выборка': unit_flux(radii, curves['empirical'][:51]),
                    'PCA · выборка': unit_flux(radii, curves['fpca'][:51])}, OUT/'templates.png',
                    ylabel='Профиль при единичном радиальном интеграле')
            print(f'{seed}: core-4, эмпирический банк и PCA', flush=True)

    plot_curves(np.linspace(0, 1.8, next(iter(evaluation.values())).shape[1]),
                {LABELS[k]: v for k,v in evaluation.items()}, OUT/'evaluation.png',
                ylabel='Яркость относительно центра, ADU')
    plot_polar(radii, polar, elliptical)
    np.savez_compressed(OUT/'bank.npz', radii=radii, normalized_profiles=bank, raw_adu=raw, polar_adu=polar)
    with (OUT/'metrics.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    report = dict(seeds=seeds, reference='fish001/z002', manual_profiles=len(bank),
                  display_adu=limits, preset_crop_yxhw=crop, evaluation_windows_yx=windows,
                  fpca_explained_variance=variance, fpca_relative_score_bandwidth=.2,
                  background_percentile=10, radial_smoothing_samples=0, radial_support_max=1,
                  normalization='canonical radial flux inside rho=1 with canonical amplitudes',
                  mask_radial_light=True, overlaps=overlaps, records=records,
                  rise_widths=dict(contour_rays=rise_widths(radii, polar.transpose(0, 2, 1).reshape(-1, len(radii))),
                                   pooled_contour=rise_widths(radii, raw),
                                   pooled_ellipse=rise_widths(radii, np.median(elliptical, axis=2))))
    write_json(OUT/'report.json', report)
    write_gallery(report)


if __name__ == '__main__':
    main()
