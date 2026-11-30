"""Regrow the experimental Zenodo scene around a 3D corridor exclusion."""
import argparse
from dataclasses import replace
from functools import partial
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.spatial import cKDTree

from simcalc_zebrafish_pipeline.generate_zenodo import read_reference
from simcalc_zebrafish_pipeline.soma_growth import fill_shared_boundaries, load_growth, rasterize, save_growth
from simcalc_zebrafish_pipeline.volume import Acquisition
from simcalc_zebrafish_pipeline.zenodo_contrast import label_image
from tools.render_zenodo_local_centers import _place_centers
from tools.reserve_zenodo_corridors import BRANCHES, _trace


def _corridor_distances(images, reference):
    native = []
    sideways = np.arange(34)
    for frame, masks in zip(images,reference):
        image = gaussian_filter(frame.astype(np.float32),3.)
        foreground = gaussian_filter((masks>0).astype(np.float32),3.)
        excluded = np.zeros(image.shape,dtype=bool)
        for axis, landmarks in BRANCHES:
            trace = _trace(image,foreground,axis,landmarks)
            for sign in (-1,1):
                cross = np.clip(trace[1-axis][:,None]+sign*sideways,0,image.shape[1-axis]-1)
                along = np.broadcast_to(trace[axis][:,None],cross.shape)
                yy,xx = (along,cross) if axis==0 else (cross,along)
                brightness = image[yy,xx]
                margin = np.percentile(brightness[:,17:],75,axis=1)
                threshold = brightness[:,0]+.58*np.maximum(margin-brightness[:,0],18.)
                detected = (brightness>=threshold[:,None])&(sideways>=6)
                half_width = np.where(detected.any(axis=1), detected.argmax(axis=1),24)
                half_width = gaussian_filter1d(np.clip(half_width,7,25).astype(float),6.)
                use = sideways[None] <= half_width[:,None]
                excluded[yy[use],xx[use]]=True
        native.append((distance_transform_edt(~excluded)-distance_transform_edt(excluded)).astype(np.float32))
    return np.stack(native)


def _sample_wall(points, signed, pixel, origin, step):
    ijk = points / np.r_[step,pixel] - np.r_[origin/step,.5,.5]
    flat = map_coordinates(signed,np.moveaxis(ijk,-1,0).reshape(3,-1),order=1,mode='nearest')
    return flat.reshape(points.shape[:-1])


def _move_seeds(centers, wall, pixel):
    result = centers.copy()
    blocked = np.flatnonzero(wall(centers)<1.8)
    tree = cKDTree(centers)
    yy,xx=np.mgrid[-34:35,-34:35]
    shift=np.column_stack((np.zeros(yy.size),yy.ravel()*pixel[0],xx.ravel()*pixel[1]))
    shift=shift[np.argsort(np.sum(shift**2,axis=1),kind='stable')]
    moved=list()
    for i in blocked:
        origin=centers[i]
        close=set(tree.query_ball_point(origin,18.)) | set(moved)
        close.discard(i)
        choices=origin+shift
        choices=choices[wall(choices)>=1.8]
        for point in choices:
            if np.all(np.linalg.norm(result[list(close)]-point,axis=1)>=.90):
                result[i]=point
                moved.append(int(i))
                break
        else:
            raise ValueError(f'No free placement near the wall for seed index {i}')
    return result,moved


def _cap_rays(centers, rays, wall, near_wall):
    result=np.ones(rays.shape[:2])
    close=np.flatnonzero(near_wall(centers)<np.linalg.norm(rays,axis=2).max(axis=1)+.5)
    scale=np.arange(1,101)/100.
    for start in range(0,len(close),96):
        sel=close[start:start+96]
        loc=centers[sel,None,None,:]+rays[sel,:,None,:]*scale[None,None,:,None]
        crossed=wall(loc)<=.55
        result[sel]=np.where(crossed.any(axis=-1),
                             np.maximum(.01,crossed.argmax(axis=-1)/100.),1.)
    return result


def _sample_centers(frame, depth, counts, pixel, rng, wall, min_spacing):
    density = gaussian_filter((frame > 0).astype(np.float32), 17.)
    accepted = np.empty((0, 2))
    for row, col in np.argwhere(counts > 0):
        origin = np.array([row, col]) * 100
        stop = np.minimum(origin + 100, frame.shape)
        points = np.indices(tuple(stop-origin)).reshape(2,-1).T + origin
        physical = (points+.5)*pixel
        good = (wall(np.column_stack((np.full(len(points),depth),physical))) >= 2.5)
        good &= density[tuple(points.T)] > .06
        points = points[good]
        weights = density[tuple(points.T)].astype(float)
        n = counts[row,col]
        order = rng.choice(len(points),len(points),replace=False,p=weights/weights.sum())
        adjacent = accepted[np.all((accepted >= origin-9)&(accepted <= stop+9),axis=1)]
        for spacing in np.unique([min_spacing, min(2.1,min_spacing)])[::-1]:
            chosen = []
            neighbors = adjacent
            for point in points[order]+.5:
                if np.all(np.sum(((neighbors-point)*pixel)**2,axis=1) >= spacing**2):
                    chosen.append(point)
                    neighbors = np.vstack((neighbors,point))
                    if len(chosen)==n:
                        break
            if len(chosen)==n:
                break
        if len(chosen)!=n:
            raise ValueError(f'Insufficient permitted seeds for window {(row,col)}')
        accepted = np.vstack((accepted,chosen))
    return accepted


def run(base, output, seed, min_spacing=1.6, diameter_cap=6.4):
    metadata=json.loads((base/'summary.json').read_text())
    real,reference,raw_pixel,step,_,_=read_reference(Path(metadata['reference']))
    pixel=np.asarray(raw_pixel)
    depths=Acquisition(len(reference),step/2,step).depths()
    signed=_corridor_distances(real,reference)
    wall=partial(_sample_wall,signed=signed,pixel=pixel,origin=depths[0],step=step)
    proj=distance_transform_edt((signed>0).all(axis=0),sampling=pixel)

    def near_wall(centers):
        return map_coordinates(proj,centers[:,1:].T/pixel[:,None]-.5,order=1,mode='nearest')

    base_scene=load_growth(Path(metadata['scene']))
    original,radius,offsets,_=_place_centers(reference,depths,pixel,base_scene,np.random.default_rng(seed),
                                            sampler=partial(_sample_centers,wall=wall,min_spacing=min_spacing),
                                            diameter_cap=diameter_cap)
    for frame, lo, hi in zip(reference,offsets[:-1],offsets[1:]):
        density=gaussian_filter((frame>0).astype(np.float32),18.)
        yx=original.centers_zyx_um[lo:hi,1:]/pixel-.5
        local=map_coordinates(density,yx.T,order=1,mode='nearest')
        radius[lo:hi]*=1.+.23*np.clip((local-.42)/.42,0.,1.)
    centers,moved=_move_seeds(original.centers_zyx_um,wall,pixel)
    assert np.all(wall(centers)>=1.8)
    somata=replace(original,centers_zyx_um=centers)
    print(f'Growing {len(centers)} somata between tissue walls ({len(moved)} seeds repositioned).',flush=True)
    growth=fill_shared_boundaries(somata,base_scene.tissue_zyx_um,centers,radius,subdivisions=1,
                                  smoothing=.12,wall_caps=partial(_cap_rays,wall=wall,near_wall=near_wall))
    output.mkdir(parents=True,exist_ok=True)
    save_growth(output/'scene.npz',growth)
    z=depths[1]+.25*np.arange(-17,18)
    masks=rasterize(growth,z,pixel)
    assert masks.occupancy().max()<=1
    labels=label_image(masks.shape_zyx,masks.instance_voxel_index,masks.instance_offsets,masks.cell_id)
    shape=labels.shape
    excluded=[]
    for offset in (z-depths[0])/step:
        ind=int(np.clip(np.floor(offset),0,len(signed)-2))
        frac=np.clip(offset-ind,0,1)
        excluded.append(((1.-frac)*signed[ind]+frac*signed[ind+1])<=0)
    excluded=np.stack(excluded)
    # Pixel sampling can still catch a triangle spanning a concavity between
    # two permitted rays, so enforce the same wall at rasterisation.
    trimmed=int(np.count_nonzero((labels>0)&excluded))
    labels[excluded]=0
    focal=labels[len(z)//2]
    np.savez_compressed(output/'slab.npz',labels=labels,z_positions_um=z,pixel_yx_um=pixel)
    np.savez_compressed(output/'corridor.npz',excluded=excluded,z_positions_um=z,pixel_yx_um=pixel,
                        native_signed_distance_px=signed,native_z_positions_um=depths)
    report=dict(depth_um=depths[1],seed=seed,placement='sampled from local density behind walls',
                requested_seed_spacing_um=min_spacing, input_diameter_cap_um=diameter_cap,
                repositioned_seeds=len(moved),
                max_seed_shift_um=float(np.linalg.norm(centers-original.centers_zyx_um,axis=1).max()),
                clipped_boundary_voxels=trimmed,scene_shape=list(shape),
                focal_somas=int(np.count_nonzero(np.unique(focal))),
                reference_occupancy_in_corridor=float(np.mean(reference[1][excluded[len(z)//2]]>0)),
                corridor_area_um2=float(excluded[len(z)//2].sum()*np.prod(pixel)))
    (output/'walls.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('base','output'):
        parser.add_argument(f'--{name}',type=Path,required=True)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--min-spacing-um',type=float,default=1.6)
    parser.add_argument('--diameter-cap-um',type=float,default=6.4)
    args=parser.parse_args()
    run(args.base,args.output,args.seed,args.min_spacing_um,args.diameter_cap_um)
