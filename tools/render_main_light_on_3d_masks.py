"""Render saved 3D masks with Light Lab functions from a separate main checkout."""
import argparse
import inspect
import json
from pathlib import Path
import subprocess
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import distance_transform_edt, find_objects, gaussian_filter
import tifffile

from simcalc_zebrafish_pipeline.generate_volume import write_ome
from simcalc_zebrafish_pipeline.generate_zenodo import read_reference
from simcalc_zebrafish_pipeline.soma_growth import load_growth, rasterize
from simcalc_zebrafish_pipeline.volume import Acquisition
from simcalc_zebrafish_pipeline.zenodo_contrast import label_image
from tools.render_relaxed_zenodo_plane import _results


def _load_main(checkout):
    sys.path.insert(0, str(checkout))
    from training.plane20 import generate_median, photometry, soma_growth

    for function in (generate_median.render_somas, generate_median.shell_patch,
                     soma_growth.radial_reaches, photometry.blend_reference_background):
        if not Path(inspect.getfile(function)).is_relative_to(checkout):
            raise RuntimeError('A Light Lab function resolved outside the supplied main checkout')
    return generate_median, photometry, soma_growth


def _geometry(labels):
    ids, centers, axes, angles = [], [], [], []
    for id_, box in enumerate(find_objects(labels), 1):
        if box is None:
            continue
        points = np.column_stack(np.nonzero(labels[box] == id_))
        mean = points.mean(axis=0)
        centered = points-mean
        covariance = centered.T @ centered / len(points) + np.eye(2)/12
        values, vectors = np.linalg.eigh(covariance)
        if not np.any(np.all(points == np.rint(mean), axis=1)):
            mean = points[np.argmin(np.sum(centered**2, axis=1))]
        ids.append(id_)
        centers.append(mean + [item.start for item in box])
        axes.append(4*np.sqrt(values[::-1]))
        angles.append(np.degrees(np.arctan2(vectors[0,1], vectors[1,1])))
    if not ids:
        return np.empty(0, dtype=int), np.empty((0,2)), {}
    major, minor = np.asarray(axes).T
    return np.asarray(ids), np.asarray(centers), dict(major_axis_px=major,minor_axis_px=minor,
                                                      orientation_deg=np.asarray(angles))


def _init(state):
    global _STATE
    _STATE = state


def _render_slice(k):
    labels, seen, amplitudes, coefficients, config, seed, main, growth = _STATE
    frame = labels[k]
    ids, centers, geom = _geometry(frame)
    signals = []
    for include in (seen[ids], ~seen[ids]):
        if not include.any():
            signals.append(np.zeros(frame.shape,dtype=np.float32))
            continue
        chosen = ids[include]
        mapping = np.full(len(seen),-1,dtype=np.int32)
        mapping[chosen] = np.arange(len(chosen))
        owners = mapping[frame]
        xy = centers[include]
        g = {key:values[include] for key,values in geom.items()}
        reaches = growth.radial_reaches(owners,xy,g)
        rendered = main.render_somas(np.ones(frame.shape,dtype=bool),xy,g,config,
                                     {'amplitude_cv':0.},seed,amplitudes[chosen],coefficients[chosen],
                                     growth=(owners,reaches))
        # Main's labels are compact and one-based. Confirm that the adapter handed
        # the renderer exactly the foreground and ownership of the source masks.
        np.testing.assert_array_equal(rendered['labels'],owners+1)
        signals.append(rendered['signal'])
    return k,*signals


def _show(output, views, limits, crop, depth):
    fig,axes = plt.subplots(3,len(views),figsize=(14.,10.2),layout='constrained')
    y,x,n = crop
    crops = (np.s_[y:y+n,x:x+n],np.s_[486:486+n,553:553+n])
    for j,(title,frame) in enumerate(views):
        axes[0,j].set_title(title)
        for ax,image in zip(axes[:,j],(frame,*(frame[c] for c in crops))):
            ax.imshow(image,cmap='gray',vmin=limits[0],vmax=limits[1],interpolation='nearest')
            ax.axis('off')
    fig.suptitle(f'Z = {depth:g} мкм · ядро Light Lab из main')
    fig.savefig(output/'comparison.png',dpi=160)
    plt.close(fig)


def _load_geometry(slab, scene, output, depth, z_sigma, pixel):
    if scene is None:
        with np.load(slab) as saved:
            np.testing.assert_array_equal(saved['pixel_yx_um'],pixel)
            return saved['labels'],saved['z_positions_um'],slab
    growth = load_growth(scene)
    half_width = int(np.ceil(6*z_sigma/.25))
    z = depth+.25*np.arange(-half_width,half_width+1)
    z = z[(z>=0)&(z<=growth.tissue_zyx_um[0])]
    print(f'Rasterizing the full 3D scene at {len(z)} depths.',flush=True)
    masks = rasterize(growth,z,pixel)
    if masks.occupancy().max() > 1:
        raise ValueError('The main adapter requires disjoint geometric masks')
    labels = label_image(masks.shape_zyx,masks.instance_voxel_index,masks.instance_offsets,masks.cell_id)
    path = output/'slab.npz'
    np.savez_compressed(path,labels=labels,z_positions_um=z,pixel_yx_um=pixel)
    return labels,z,path


def run(checkout, base, slab, output, preset, seed, workers, scene=None, calibration=None, axial_sigma=None, plane_index=1):
    main, photometry, growth = _load_main(checkout.resolve())
    revision = subprocess.check_output(['git','-C',str(checkout),'rev-parse','HEAD'],text=True).strip()
    metadata = json.loads((base/'summary.json').read_text())
    reference, ref_masks, pixel, step, _, borders = read_reference(Path(metadata['reference']))
    if not 0 <= plane_index < len(reference):
        raise ValueError("Invalid reference plane index")
    depth = (plane_index + .5)*step
    real = reference[plane_index].astype(np.float32)
    output.mkdir(parents=True,exist_ok=True)
    z_sigma = metadata['optics']['psf_sigma_zyx_um'][0] if axial_sigma is None else axial_sigma
    if not np.isfinite(z_sigma) or z_sigma <= 0.:
        raise ValueError('Axial PSF sigma must be positive and finite')
    labels,z,source_masks = _load_geometry(slab,scene,output,depth,z_sigma,pixel)
    k, = np.flatnonzero(z == depth)
    seen = np.zeros(int(labels.max())+1,dtype=bool)
    seen[np.unique(labels[k])] = True
    seen[0] = False
    config = dict(peak=.865,width=.29,core_fill=.45,blur_px=.6)
    if preset is not None:
        supplied = json.loads(preset.read_text())
        config.update(supplied.get('settings',supplied))
    config.update(core_power=4,angular_modes=1,spatial_blur=False,grow_somas=False)

    weights = np.exp(-.5*((z-depth)/z_sigma)**2)
    cutoff = 6
    used = np.flatnonzero(np.abs(z-depth)<=cutoff*z_sigma)
    weights /= weights[used].sum()
    anchor = np.zeros((len(seen),2))
    assigned = np.zeros(len(seen),dtype=bool)
    for index in sorted(used,key=lambda i:abs(z[i]-depth)):
        ids,centers,_ = _geometry(labels[index])
        new = ~assigned[ids]
        anchor[ids[new]] = centers[new]
        assigned[ids] = True
    field,jitter,coefficients,_ = main.light_fields(real.shape,len(seen),config,seed)
    amplitudes = main.light_strength(field,anchor,config,jitter)
    state = labels,seen,amplitudes,coefficients,config,seed,main,growth
    in_focus = np.zeros_like(real)
    out_of_focus = np.zeros_like(real)
    for j,(i,on,off) in enumerate(_results(_render_slice,state,used,workers,initializer=_init),1):
        if i == k:
            np.testing.assert_array_equal(off,0.)
            plane = on
        in_focus += weights[i]*on
        out_of_focus += weights[i]*off
        if j%5 == 0 or j == len(used):
            print(f'Rendered {j}/{len(used)} sections with main.',flush=True)

    density = gaussian_filter((ref_masks[plane_index]>0).astype(np.float32),17.)
    support = (density>.13) | (gaussian_filter((labels[k]>0).astype(np.float32),5.)>.10)
    edge = np.clip(distance_transform_edt(support)/2,0.,1.)
    plane,in_focus,out_of_focus = (edge*a for a in (plane,in_focus,out_of_focus))
    full = in_focus+out_of_focus
    high = lambda frame: frame-gaussian_filter(frame,3.)
    comparison_tissue = density>.35
    gain = float(high(real)[comparison_tissue].std()/high(full)[comparison_tissue].std())
    offset = float(np.mean(real[comparison_tissue]-gain*full[comparison_tissue]))
    if calibration is not None:
        frozen = json.loads(calibration.read_text())
        gain,offset = frozen['gain_adu'],frozen['background_offset_adu']
    weights_xy = photometry.reference_background_weights(support)
    noise_curve = photometry.spatial_noise(real)
    noise_frame = photometry.render_intensity_noise(np.full(real.shape,offset,dtype=np.float32),gain*full,
            gaussian_filter(real,12.),labels[k]>0,noise_curve,seed) - (offset+gain*full)
    images = []
    acq = Acquisition(1,depth,step)
    for name,signal in (('plane_2d',plane),('focus_3d',in_focus),('full_3d',full)):
        image = photometry.blend_reference_background(offset+gain*signal+noise_frame,real,weights_xy)
        image = np.rint(np.clip(image,0,65535)).astype(np.uint16)
        border = borders[plane_index]
        if border:
            image[:border],image[-border:] = reference[plane_index,:border],reference[plane_index,-border:]
            image[:,:border],image[:,-border:] = reference[plane_index,:,:border],reference[plane_index,:,-border:]
        path=output/f'{name}.ome.tif'
        write_ome(path,image[None],acq,pixel)
        np.testing.assert_array_equal(tifffile.imread(path),image)
        images.append(image)
    np.savez_compressed(output/'clean_signal.npz', plane_2d=plane*gain, focus_3d=in_focus*gain,
                        offplane_3d=out_of_focus*gain, full_3d=full*gain,
                        focal_labels=labels[k], pixel_yx_um=pixel, depth_um=depth)
    with np.load(output/'clean_signal.npz') as saved:
        np.testing.assert_array_equal(saved['focal_labels'],labels[k])
        np.testing.assert_allclose(saved['focus_3d']+saved['offplane_3d'],saved['full_3d'],atol=1e-4,rtol=1e-6)
    limits = np.percentile(reference,[5,99.5])
    _show(output,list(zip(('Zenodo','main · один срез','main + Z · сомы в срезе','main + Z · все сомы'),
                         (real,*images))),limits,metadata['crop_yx_size'],depth)
    plt.imsave(output/'full_3d.png',images[-1],cmap='gray',vmin=limits[0],vmax=limits[1])
    share = float(out_of_focus[comparison_tissue].sum()/full[comparison_tissue].sum())
    report = dict(main_revision=revision,config=config,preset_source=str(preset) if preset else 'paper and main defaults',
                  gain_adu=gain,background_offset_adu=offset,seed=seed,axial_sigma_um=z_sigma,
                  focal_somas=int(seen.sum()),source_masks=str(source_masks),
                  source_scene=str(scene) if scene else None,z_cutoff_sigma=cutoff,
                  rendered_depths_um=z[used].tolist(),
                  offplane_fraction_clean=share)
    (output/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('checkout','base','output'):
        parser.add_argument(f'--{name}',type=Path,required=True)
    geometry = parser.add_mutually_exclusive_group(required=True)
    geometry.add_argument('--slab',type=Path)
    geometry.add_argument('--scene',type=Path)
    parser.add_argument('--preset',type=Path)
    parser.add_argument('--calibration',type=Path)
    parser.add_argument('--axial-sigma-um',type=float)
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--plane-index', type=int, default=1)
    parser.add_argument('--seed',type=int,default=44)
    args=parser.parse_args()
    run(args.checkout,args.base,args.slab,args.output,args.preset,args.seed,args.workers,
        args.scene,args.calibration,args.axial_sigma_um,args.plane_index)
