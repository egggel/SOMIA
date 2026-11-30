"""Trace a Y-shaped anatomical exclusion from Zenodo and shift colliding 3D masks."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, find_objects, gaussian_filter

from simcalc_zebrafish_pipeline.generate_zenodo import read_reference
from simcalc_zebrafish_pipeline.volume import Acquisition


# Coarse (row, column) landmarks in the native TIFF grid.
BRANCHES = (
    (1, [(474,45),(455,100),(431,165),(411,215),(377,280),(350,335),(325,395),(333,440)]),
    (1, [(333,440),(329,483),(347,530),(367,575),(396,625),(421,675),(443,728),(452,754)]),
    (0, [(330,438),(396,436),(465,433),(533,430),(610,431),(683,436),(752,442)]),
)


def _trace(image, foreground, axis, landmarks):
    pts = np.array(landmarks)
    coords = np.arange(pts[0,axis],pts[-1,axis]+1)
    nominal = np.interp(coords,pts[:,axis],pts[:,1-axis])
    shifts = np.arange(-25,26)
    options = np.rint(nominal[:,None]).astype(int)+shifts
    grid = np.broadcast_to(coords[:,None],options.shape)
    positions = (grid,options) if axis==0 else (options,grid)
    data = image[positions]
    cost = (data-np.median(data,axis=1,keepdims=True))/28. + 1.6*foreground[positions]
    cost += .38*(shifts/25.)**2
    transition = .16*np.abs(shifts[:,None]-shifts[None,:])**2
    back = np.zeros_like(options)
    score = cost[0]
    for i in range(1,len(coords)):
        links = score[:,None]+transition
        back[i] = links.argmin(axis=0)
        score = links[back[i],np.arange(len(shifts))]+cost[i]
    path = np.empty(len(coords),dtype=int)
    path[-1] = int(score.argmin())
    for i in range(len(coords)-1,0,-1):
        path[i-1] = back[i,path[i]]
    traced = options[np.arange(len(coords)),path]
    return (coords,traced) if axis==0 else (traced,coords)


def _corridors(images, reference, native_z, target_z, width_px):
    branch_maps = []
    for image, ref in zip(images,reference):
        gray = gaussian_filter(image.astype(np.float32),2.)
        density = gaussian_filter((ref>0).astype(np.float32),3.)
        skeleton = np.zeros(image.shape,dtype=bool)
        for axis, landmarks in BRANCHES:
            skeleton[_trace(gray,density,axis,landmarks)] = True
        # Use signed distances for interpolation so the exclusion moves smoothly in Z.
        branch_maps.append(distance_transform_edt(~skeleton).astype(np.float32)-width_px)
    exclusion = []
    for depth in target_z:
        j = np.clip(np.searchsorted(native_z,depth),1,len(native_z)-1)
        weight = np.clip((depth-native_z[j-1])/(native_z[j]-native_z[j-1]),0.,1.)
        exclusion.append((1.-weight)*branch_maps[j-1]+weight*branch_maps[j] <= 0.)
    return np.stack(exclusion)


def _move(labels, excluded, permission, max_shift_px):
    revised = labels.copy()
    chosen, occupancy = np.unique(labels[excluded],return_counts=True)
    occupancy = occupancy[chosen>0]
    chosen = chosen[chosen>0]
    boxes = find_objects(labels)
    radius = np.arange(-max_shift_px,max_shift_px+1)
    yy,xx=np.meshgrid(radius,radius,indexing='ij')
    deltas=np.column_stack((yy.ravel(),xx.ravel()))
    steps=np.sum(deltas**2,axis=1)
    deltas=deltas[np.argsort(steps,kind='stable')]
    moved = []
    for id_ in chosen[np.argsort(-occupancy,kind='stable')]:
        box = boxes[id_-1]
        points = np.argwhere(labels[box]==id_)+np.array([s.start for s in box])
        anchor = np.rint(points[:,1:].mean(axis=0)).astype(int)
        targets = anchor+deltas
        valid = ((targets>=0)&(targets<np.asarray(permission.shape))).all(axis=1)
        local = deltas[valid][permission[tuple(targets[valid].T)]]
        src = tuple(points.T)
        for shift in local:
            if not shift.any():
                continue
            dest = points + np.r_[0,shift]
            if np.any(dest<0) or np.any(dest>=labels.shape):
                continue
            dst = tuple(dest.T)
            if np.any(excluded[dst]):
                continue
            owners = revised[dst]
            if np.any((owners>0)&(owners!=id_)):
                continue
            revised[src]=0
            revised[dst]=id_
            moved.append((int(id_),*shift.tolist()))
            break
    return revised,moved


def run(base, source, output, width_px, max_shift_px):
    meta=json.loads((base/'summary.json').read_text())
    images,ref,pixel,step,_,_=read_reference(Path(meta['reference']))
    with np.load(source) as saved:
        labels,z=saved['labels'],saved['z_positions_um']
        np.testing.assert_array_equal(saved['pixel_yx_um'],pixel)
    levels=Acquisition(len(images),step/2,step).depths()
    depth=levels[1]
    k,=np.flatnonzero(z==depth)
    excluded=_corridors(images,ref,levels,z,width_px)
    permission=gaussian_filter((ref[1]>0).astype(np.float32),13.)>.26
    new,moves=_move(labels,excluded,permission,max_shift_px)
    np.testing.assert_array_equal(np.bincount(new.ravel()),np.bincount(labels.ravel()))
    np.testing.assert_array_equal(np.unique(new[k]),np.unique(labels[k]))
    output.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output/'slab.npz',labels=new,z_positions_um=z,pixel_yx_um=pixel)
    np.savez_compressed(output/'corridor.npz',excluded=excluded,z_positions_um=z,pixel_yx_um=pixel)
    report=dict(depth_um=depth,half_width_um=width_px*pixel[0],moved_somas=len(moves),moves_id_dy_dx_px=moves,
                focal_ids=int(np.unique(new[k]).size-1),
                occupied_corridor_fraction=[float(np.mean(a[excluded[k]]>0)) for a in (ref[1],labels[k],new[k])],
                residual_corridor_voxels=int(np.count_nonzero(excluded&(new>0))))
    (output/'placement.json').write_text(json.dumps(report,indent=2)+'\n')
    print({k:v for k,v in report.items() if k!='moves_id_dy_dx_px'})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('base','source','output'):
        parser.add_argument(f'--{name}',type=Path,required=True)
    parser.add_argument('--half-width-px',type=float,default=5.5)
    parser.add_argument('--max-shift-px',type=int,default=35)
    args=parser.parse_args()
    run(args.base,args.source,args.output,args.half_width_px,args.max_shift_px)
