"""Compare short edge tails on fixed Figure 5l,m radial-bank layouts."""

import argparse
from io import BytesIO
import json
import os
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import tifffile

from build_figure5lm_light import ABLATION, DEXTER, OUT as CORE, SOURCE, display, metrics, quantize, write_json
from calibration_lab.light import LightPreview, arrays, mask_geometry, open_manifest
from compare_radial_profiles import OUT as INSIDE, contour_rays, manual_contours, profile_bank
from training.plane20.generate_median import AXES, extend_mask_light
from training.plane20.photometry import blend_reference_background, reference_background_weights

OUT = INSIDE.with_name('figure5lm_radial_edges')
REPLAY = INSIDE.with_name('figure5lm_symmetric_replay')/'patches.npz'
DISTANCES = np.linspace(0, 2, 81)
LABELS = {'reference': 'Референс', 'core-4': 'Текущий core-4', 'inside': 'Только внутри маски',
          'measured': 'Измеренная полоса', 'exponential': 'Экспонента', 'half': 'Половина яркости'}


def edge_bank(reference, soma, windows):
    annotation, polygons, selected = manual_contours(soma, windows)
    _, _, inside, _, _ = profile_bank(reference, soma, windows)
    np.testing.assert_array_equal(inside, arrays(INSIDE/'bank.npz')['raw_adu'])
    assert len(inside) == len(selected)
    positions = np.linspace(0, 2, 9)
    raw = np.array([np.median(contour_rays(reference, polygons[i],
                    *(values[i] for values in annotation), positions, outside=True), axis=1) for i in selected])
    floor = np.percentile(inside, 10, axis=1, keepdims=True)
    rim = np.maximum(inside[:, -1:]-floor, 1)
    measured = np.clip((raw-floor)/rim, 0, .5)
    ratios = np.array([np.interp(DISTANCES, positions, ratio) for ratio in measured])
    taper = np.clip((2-DISTANCES)/.5, 0, 1)
    flat_shape = ratios.shape
    curves = dict(measured=ratios*taper,
                  exponential=np.broadcast_to(np.exp(-DISTANCES/.75)*taper, flat_shape),
                  half=np.broadcast_to(np.where(DISTANCES <= 1, .5, 0), flat_shape))
    ids = [item.get('number', i+1) for i, item in enumerate(soma['annotations'])
           if item['confidence'] == 'confident' and not item['truncated']]
    assert len(ids) == len(polygons)
    return curves, np.asarray(ids)[selected]


def panel(rows, names, path, *, width, row_labels=None, labels=LABELS):
    gap, banner = 5, 32
    left = 76 if row_labels else 0
    output = Image.new('RGB', (left+len(names)*(width+gap)-gap, banner+len(rows)*(width+gap)-gap), '#232323')
    draw = ImageDraw.Draw(output)
    font = ImageFont.truetype('DejaVuSans.ttf', 15)
    for col, name in enumerate(names):
        draw.text((left+col*(width+gap)+width/2, banner/2), labels[name], fill='white', font=font, anchor='mm')
    for row, images in enumerate(rows):
        y = banner+row*(width+gap)
        if row_labels:
            draw.text((left/2, y+width/2), row_labels[row], fill='white', font=font, anchor='mm')
        for col, image in enumerate(images):
            output.paste(image.resize((width, width), Image.Resampling.NEAREST), (left+col*(width+gap), y))
    output.save(path)


def replay(curves, ids, limits, out, labels):
    data = arrays(REPLAY)
    rows = []
    for number, original, mask, rendered, profile in zip(data['soma_numbers'], data['real_adu'], data['masks'],
            data['symmetric_adu'], data['profiles_adu'], strict=True):
        donor = np.flatnonzero(ids == number).item()
        floor = float(np.percentile(profile, 10))
        signal = np.where(mask, rendered-floor, 0.)
        frames = [original, signal+floor]
        for values in curves.values():
            frames.append(floor+extend_mask_light(signal, mask, DISTANCES, values[donor]))
        rows.append([display(frame, limits) for frame in frames])
    names = ['reference', 'inside', *curves]
    panel(rows, names, out/'eight-somas.png', width=176, row_labels=[f'Сома {n}' for n in data['soma_numbers']],
          labels=labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weak', action='store_true', help='Match all tails to 8% added light using the first run')
    args = parser.parse_args()
    out = OUT.with_name(OUT.name+'_weak') if args.weak else OUT
    labels = LABELS | {'half': 'Ступень'} if args.weak else LABELS
    study = json.loads((ABLATION/'report.json').read_text())
    source = json.loads((SOURCE/'manifest.json').read_text())
    archive_path = DEXTER/source['source_run']/'dataset.zip'
    reference_path, masks_path = SOURCE/source['reference'], SOURCE/source['masks']
    reference = tifffile.imread(reference_path)
    real_geometry = mask_geometry(masks_path)
    windows, limits, crop = study['evaluation_windows_yx'], study['display_adu'], study['preset']['crop']
    full = (0, 0, *reference.shape)
    y, x, h, w = crop
    crop_slice = np.s_[y:y+h, x:x+w]
    out.mkdir(exist_ok=True)
    records = []
    with ZipFile(archive_path) as archive:
        profile = arrays(BytesIO(archive.read('profile.npz')))
        archived = json.loads(archive.read('report.json'))['scenes']
        curves, ids = edge_bank(reference, json.loads(archive.read('soma.json')), windows)
        scales = dict.fromkeys(curves, 1.)
        if args.weak:
            base = json.loads((OUT/'report.json').read_text())['records']
            scales = {name: .08/float(np.mean([row['added_light'] for row in base if row['variant']==name]))
                      for name in curves}
            curves = {name: values*scales[name] for name, values in curves.items()}
        replay(curves, ids, limits, out, labels)
        for info, check in zip(archived, study['verification'], strict=True):
            seed = check['seed']
            archived_scene = arrays(BytesIO(archive.read(info['path'])))
            assert str(int(archived_scene['seed'])) == seed
            bank_branch = INSIDE/seed/'empirical'
            baseline = open_manifest(bank_branch/'manifest.json')
            masks = arrays(bank_branch/'scene.npz')
            fitted = arrays(bank_branch/'profile.npz')
            weights = reference_background_weights(fitted['reference_background_support'])
            noise = LightPreview(reference, profile, archived_scene, real_geometry, [], 'packed').noise
            offset = check['offset']
            light = baseline.light(full, baseline.config)

            def compose(signal, grain=0):
                return quantize(blend_reference_background(signal+grain+offset, reference, weights))

            np.testing.assert_array_equal(compose(light, noise), masks['image_structured'])
            branch = out/seed
            branch.mkdir(exist_ok=True)
            core = arrays(CORE/f'seed-{seed}'/'core-4'/'scene.npz')['image_structured']
            frames = {'reference': reference, 'core-4': core, 'inside': masks['image_structured']}
            for name, donor_curves in curves.items():
                tuned = fitted | dict(soma_radial_edge_px=DISTANCES)
                edge_scene = masks | dict(soma_radial_edge_weights=donor_curves[masks['radial_profile_donor']])
                preview = LightPreview(reference, tuned, edge_scene, real_geometry, source['crops'], 'packed')
                signal = preview.light(full, preview.config)
                assert np.all(signal >= light-1e-5)
                assert (signal > light).any()
                edge_scene |= dict(image=compose(signal), image_structured=compose(signal, noise))
                output = branch/name
                output.mkdir(exist_ok=True)
                np.savez_compressed(output/'scene.npz', **edge_scene)
                np.savez_compressed(output/'profile.npz', **tuned)
                manifest = output/'manifest.json'
                write_json(manifest, source | dict(reference=os.path.relpath(reference_path, output),
                    masks=os.path.relpath(masks_path, output), scene='scene.npz', profile='profile.npz',
                    uniform_offset_adu=offset, seed=seed, variant=name))
                saved = open_manifest(manifest)
                np.testing.assert_array_equal(saved.light(crop, saved.config), signal[crop_slice])
                frames[name] = edge_scene['image_structured']
                added_light = float((signal-light).sum(dtype=float)/light.sum(dtype=float))
                records.append(dict(seed=seed, variant=name, added_light=added_light))

            images = {name: display(frame, limits) for name, frame in frames.items()}
            names = list(images)
            panel([[im.crop((x,y,x+w,y+h)) for im in images.values()]], names, branch/'preset.png', width=240,
                  labels=labels)
            panel([[im.crop((j,i,j+64,i+64)) for im in images.values()] for i,j in windows], names,
                  branch/'windows.png', width=176, labels=labels)
            for name, frame in frames.items():
                if name == 'reference':
                    continue
                values = metrics(frame, masks['centers'], windows, 64, fitted['neuron_support'],
                                 [masks[key] for key in AXES])
                record = next((r for r in records if r['seed']==seed and r['variant']==name), None)
                if record is None:
                    record = dict(seed=seed, variant=name)
                    records.append(record)
                record.update(values)
            print(seed, 'three edge tails compared', flush=True)
    write_json(out/'report.json', dict(records=records, reference=study['reference'], display_adu=limits,
        widths_px=dict(measured=2, exponential=2, half=1), decay_scale_px=.75, measured_cap=.5,
        scales=scales, target_added_light=.08 if args.weak else None))
    sections = ''.join(f'<h2>Seed {row["seed"]}</h2><img src="{row["seed"]}/preset.png">'
        f'<p><a href="{row["seed"]}/windows.png">Восемь отложенных окон</a> · Light Lab · '
        + ' · '.join(f'<a href="{row["seed"]}/{name}/manifest.json">{labels[name]}</a>' for name in curves)
        + '</p>' for row in study['verification'])
    (out/'index.html').write_text(f'''<!doctype html><meta charset="utf-8"><title>Хвост за краем маски</title>
<style>body{{max-width:1460px;margin:2rem auto;padding:0 1rem;font:16px system-ui}}img{{max-width:100%}}</style>
<h1>Свечение за краем маски · fish001/z002</h1>
<p><a href="eight-somas.png">Восемь реальных сом</a> · <a href="report.json">Настройки и измерения</a></p>
{sections}''')


if __name__ == '__main__':
    main()
