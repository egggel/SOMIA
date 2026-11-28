"""Experimental two-contour soma light and Figure 5l,m calibration inputs."""
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.special import expit

import calibration_lab.light as light_lab
from calibration_lab.light import blend_reference_background
from simcalc_zebrafish_pipeline.soma_shell_model import angular_log_modulation, shell_patch_radius

SCENE = json.loads(Path(__file__).with_name("scene-config.json").read_text())
CONFIG = SCENE["config"]
ANCHOR = SCENE["inner_anchor"]
BASE = np.array(list(SCENE["shell_parameters"].values()))
PEAK = BASE[0]
PEDESTAL = .10
POWER = 1.25
ARC_SEED = 20261128
THETA = np.arange(96)*2*np.pi/96
SOURCE_ARC = CONFIG["angular_sd"]


def boundary(reaches):
    # Keep the oval entirely nested and preserve at least 0.12 normalized
    # units of cytoplasmic band in even the most compressed direction.
    return np.clip(reaches.min(axis=-1)-.12,.05,ANCHOR)


def profile_coordinates(radius, edge, inner):
    """Smooth radial map through the oval and the grown boundary."""
    slope_a = ANCHOR/inner
    slope_b = (1-ANCHOR)/(edge-inner)
    shared = 2*slope_a*slope_b/(slope_a+slope_b)
    outer_slope = 1/edge

    def hermite(t, a, b, da, db):
        t = np.clip(t,0,1)
        return (1-t)**2*((1+2*t)*a+t*da)+t**2*((3-2*t)*b+(t-1)*db)

    inner_piece = hermite(radius/inner,0,ANCHOR,slope_a*inner,shared*inner)
    band = hermite((radius-inner)/(edge-inner),ANCHOR,1,shared*(edge-inner),
                   outer_slope*(edge-inner))
    return np.where(radius<inner,inner_piece,np.where(radius<=edge,band,radius/edge))


def arc_sd(values):
    return np.std(np.log(np.maximum(values,1e-8)),axis=-1)


def arc_stats(values):
    ratio = np.percentile(values,90,axis=-1)/np.percentile(values,10,axis=-1)
    log = np.log(np.maximum(values,1e-8))
    centered = log-log.mean(axis=-1,keepdims=True)
    variance = np.mean(centered**2,axis=-1)
    quarter = np.mean(centered*np.roll(centered,8,axis=-1),axis=-1)/np.maximum(1e-9,variance)
    return dict(median_log_sd=float(np.median(arc_sd(values))),
                median_p90_p10=float(np.median(ratio)),
                median_correlation_at_30deg=float(np.median(quarter)))


def assignments(preview, train, test, pilot, bank_path):
    with np.load(bank_path) as bank:
        real_ids = bank["ids"]
        sizes = bank["equiv_radius_px"]
        curves = bank["arc_multiplier"]
    with np.load(pilot/"author/instances.npz") as instances:
        centers = dict(zip(instances["ids"], instances["centers"]))
    windows = json.loads((pilot/"windows.json").read_text())
    y,x = np.array([centers[id] for id in real_ids]).T
    keep = np.ones(len(real_ids),bool)
    for top,left in windows["evaluation_yx"]:
        margin = sizes+7
        keep &= ((y<top-margin)|(y>=top+windows["size"]+margin)|
                 (x<left-margin)|(x>=left+windows["size"]+margin))
    real_ids,sizes,curves = real_ids[keep],sizes[keep],curves[keep]
    geometry = preview.geometry
    sizes_synthetic = .5*np.sqrt(geometry["major_axis_px"]*geometry["minor_axis_px"])
    order = np.argsort(np.abs(np.log(sizes_synthetic[:,None]/sizes[None,:])),axis=1)[:,:48]
    rng = np.random.default_rng(ARC_SEED)
    draw = order[np.arange(len(order)),rng.integers(48,size=len(order))]
    phase = (np.arange(curves.shape[1])+rng.integers(curves.shape[1],size=(len(order),1)))%curves.shape[1]
    raw = np.log(curves[draw[:,None],phase])
    coeffs = preview.fields()[2]
    old = np.exp(np.stack([angular_log_modulation(THETA,SOURCE_ARC*c) for c in coeffs]))
    strength = np.median(arc_sd(old[train]))/np.median(raw[train].std(axis=1))
    new = np.exp(raw*strength)
    return new, dict(donors=len(curves),donors_excluded=int((~keep).sum()),strength=float(strength),
                     stock=arc_stats(old[test]),empirical=arc_stats(new[test]),
                     donor_overlap_with_real_holdout=0)


def renderer(preview, params, curves, y0, x0, *, normalization_shell=None, core_adjustment=None, profile=None):
    # Light Lab passes centers relative to the padded render rectangle.
    lookup = {tuple(c):i for i,c in enumerate(preview.centers-[y0,x0])}
    def draw(center,major,minor,angle,ring,fill,blur,*,peak_radius,width,
             angular_coefficients=None,radial_scale=None):
        assert radial_scale is not None
        n = shell_patch_radius(major,peak_radius,width,blur,scale_max=np.max(radial_scale))
        origin = np.floor(center).astype(int)-n
        yy,xx = np.indices((2*n+1,2*n+1),dtype=float)
        yy += origin[0]-center[0]
        xx += origin[1]-center[1]
        angle = np.radians(angle)
        c,s = np.cos(angle),np.sin(angle)
        u,v = (xx*c+yy*s)/(major/2),(-xx*s+yy*c)/(minor/2)
        rho = np.hypot(u,v)
        phi = np.mod(np.arctan2(v,u),2*np.pi)
        rays = np.arange(len(radial_scale))*2*np.pi/len(radial_scale)
        edge = np.interp(phi,rays,radial_scale,period=2*np.pi)
        inner = boundary(radial_scale)
        shell,core = profile(rho,edge,inner,params)
        modulation = 1.
        if curves is not None:
            donor = curves[lookup[tuple(center)]]
            # Index the empirical trace by distance around the actual boundary.
            arc_grid = np.r_[rays,2*np.pi]
            ellipse_edge = np.r_[radial_scale,radial_scale[0]]
            contour_x = .5*major*np.cos(arc_grid)*ellipse_edge
            contour_y = .5*minor*np.sin(arc_grid)*ellipse_edge
            arc = np.r_[0,np.cumsum(np.hypot(np.diff(contour_x),np.diff(contour_y)))]
            pos = np.interp(phi,arc_grid,arc)/arc[-1]*len(donor)
            mod = np.interp(pos,np.arange(len(donor)),donor,period=len(donor))
            reference = shell if normalization_shell is None else normalization_shell(rho,edge,inner)
            normalization = reference.sum()/(reference*mod).sum()
            if core_adjustment is not None:
                modulation = mod*normalization
            shell = shell*mod*normalization
        light = shell+core
        if core_adjustment is not None:
            light += core_adjustment(shell,rho,edge,inner,modulation)
        kernel = gaussian_filter(light,blur,mode="constant")
        return origin,kernel.astype(np.float32),rho<=edge
    return draw


def indices(preview, pilot):
    windows = json.loads((pilot/"windows.json").read_text())
    cy,cx = preview.centers.T
    result = []
    for key in ("calibration_yx","evaluation_yx"):
        use = np.zeros(len(cy),bool)
        for y,x in windows[key]:
            use |= (cy>=y+8)&(cy<y+windows["size"]-8)&(cx>=x+8)&(cx<x+windows["size"]-8)
        result.append(np.flatnonzero(use))
    assert not np.intersect1d(*result).size
    return result


def emission(radius, edge, inner_radius, p):
    midpoint,softness,width_in,width_out,gain = p
    depth = profile_coordinates(radius,edge,inner_radius)
    peak_factor = expit((np.minimum(depth,PEAK)-midpoint)/softness)
    peak_factor /= expit((PEAK-midpoint)/softness)
    width = np.where(depth<=PEAK,width_in,width_out)
    amplitude = gain*BASE[-1]*(1-BASE[-2])
    shell = amplitude*peak_factor*np.exp(-.5*((depth-PEAK)/width)**2)
    # Constant central pedestal. It tapers only on the outer side.
    floor = amplitude*PEDESTAL*np.exp(-.5*(np.maximum(0,depth-PEAK)/width_out)**2)
    return shell,floor


def adjustment(params,q):
    peak=params[-1]*BASE[-1]*(1-BASE[-2])
    assert 0<=q<=1/POWER
    def add(shell,radius,edge,oval,modulation):
        limit=peak*np.min(modulation)
        ratio=np.minimum(1,shell/limit)
        depth=profile_coordinates(radius,edge,oval)
        return np.where(depth<PEAK,q*limit*(1-ratio)**POWER,0)
    return add


def hotspot_scores(preview):
    field=preview.fields()[0]
    dots=np.zeros(preview.reference.shape,np.float32)
    yi,xi=np.rint(preview.centers).astype(int).T
    np.add.at(dots,(yi,xi),1)
    density=gaussian_filter(dots,10.)
    def standard(values):
        samples=values[yi,xi]
        return (values-np.median(samples))/max(1e-6,np.std(samples))
    combined=standard(field)+.85*standard(density)
    lo,hi=np.percentile(combined[yi,xi],[79,98])
    t=np.clip((combined-lo)/(hi-lo),0,1)
    score=t*t*(3-2*t)
    # Deliberately place test groups inside the saved comparison crop. Their
    # locations are ranked from the synthetic layout and field alone.
    y,x,h,w=SCENE["crops"][0][1]
    local=(yi>=y+27)&(yi<y+h-27)&(xi>=x+27)&(xi<x+w-27)
    order=np.flatnonzero(local)
    order=order[np.argsort(combined[yi[order],xi[order]])[::-1]]
    yy,xx=np.ogrid[:score.shape[0],:score.shape[1]]
    centers=[]
    for i in order:
        cy,cx=int(yi[i]),int(xi[i])
        if any((cy-ay)**2+(cx-ax)**2<48**2 for ay,ax in centers):
            continue
        centers.append([cy,cx])
        local_group=np.exp(-((yy-cy)**2+(xx-cx)**2)/(2*13.**2))
        score=np.maximum(score,local_group)
        if len(centers)==3:
            break
    assert len(centers)==3
    return score,centers


def render_cells(preview,params,curves,sigmas,*,column=3,preserve_arc_gain=False,core_adjustment=None,
           crop=None,padding=0,include_noise=True):
    crop = (0,0,*preview.reference.shape) if crop is None else crop
    y,x,h,w = crop
    top,left = max(0,y-padding),max(0,x-padding)
    bottom,right = min(preview.reference.shape[0],y+h+padding),min(preview.reference.shape[1],x+w+padding)
    padded = (top,left,bottom-top,right-left)
    region = np.s_[top:bottom,left:right]
    keep = np.s_[y-top:y-top+h,x-left:x-left+w]
    nominal=preview.nominal(padded)
    normalization = (lambda r,e,i: emission(r,e,i,params)[0]) if preserve_arc_gain else None
    offset=(max(0,top-8),max(0,left-8))
    p=params.copy()
    draw=renderer(preview,params,curves,*offset,normalization_shell=normalization,
                      core_adjustment=core_adjustment,profile=lambda r,e,i,_: emission(r,e,i,p))
    idx={tuple(c):i for i,c in enumerate(preview.centers-offset)}

    def selected(center,*args,**kwargs):
        p[column]=sigmas[idx[tuple(center)]]
        return draw(center,*args,**kwargs)

    with patch("training.plane20.generate_median.shell_patch",new=selected):
        light=preview.light(padded,preview.config|CONFIG)
    delta=light-nominal
    weights=tuple(weight[region] for weight in preview.background_weights)
    if preview.reference_background_saved:
        delta=blend_reference_background(delta,0,weights)
    result=preview.clean[region].astype(np.float32)+delta
    if include_noise and preview.noise is not None:
        result+=preview.noise[region]
    if not preview.reference_background_saved:
        result=blend_reference_background(result,preview.reference[region],weights)
    return np.clip(result[keep],0,65535)


def render(preview,params,curves,mids,score,white,settings,threshold,*,core_adjustment=None,
           crop=None,include_noise=True):
    source_gain,source_blur=light_lab.light_strength,light_lab.effective_blur
    layers=[]
    def gain(field,centers,config,seed):
        gain=source_gain(field,centers,config | {"gain_field_sd":settings.get("field",config["gain_field_sd"])},seed)
        if "hot" in settings:
            gain*=1+(settings["hot"]-1)*map_coordinates(score,centers.T,order=1)
        return gain*settings.get("global_gain",1.)
    def optics(signal,horizontal,vertical,mixture):
        result=source_blur(signal,horizontal,vertical,mixture)
        if "spill" in settings:
            fraction,sigma=settings["spill"]
            overload=np.maximum(0,result-threshold)
            result=result+fraction*(gaussian_filter(overload,sigma)-overload)
        layers.append(result)
        return result
    padding=light_lab.BACKGROUND_BLEND_PADDING+int(np.ceil(4*settings.get("spill",(0,0))[1]))
    with patch.object(light_lab,"light_strength",new=gain),patch.object(light_lab,"effective_blur",new=optics):
        img=render_cells(preview,params,curves,mids,column=0,preserve_arc_gain=True,
                         core_adjustment=core_adjustment,crop=crop,padding=padding,
                         include_noise=include_noise)
    if "noise" in settings:
        if crop is not None:
            y,x,h,w=crop
            region=np.s_[y:y+h,x:x+w]
        else:
            region=np.s_[:,:]
        scale=settings["noise"]
        if settings.get("signal_noise"):
            # An effective heteroscedastic residual in the time-average image.
            grain_layer=layers[-1] if layers else np.zeros(img.shape,np.float32)
            if crop is not None and layers:
                wy,wx=min(y,padding+8),min(x,padding+8)
                grain_layer=grain_layer[wy:wy+h,wx:wx+w]
            scale=scale*np.sqrt(.55+np.minimum(grain_layer/max(threshold,1),3.5))
        img=img+scale*white[region]*preview.allowed[region]
    return np.clip(img,0,65535),layers[-1] if layers else np.zeros(img.shape,np.float32)
