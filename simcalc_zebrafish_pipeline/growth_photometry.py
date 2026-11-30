"""Fluorescence preview from saved soma-growth meshes."""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
from scipy.special import expit

from .soma_growth import Growth, rasterize


@dataclass(frozen=True)
class GrowthOptics:
    internal_pitch_um: float = .2
    psf_sigma_zyx_um: tuple[float, float, float] = (1.65, .3456, .3456)
    shell_inset_um: float = .55
    shell_sigma_um: float = .24
    amplitude_adu: float = 85.
    background_adu: float = 120.
    interior_fraction: float = 0.

    def validate(self):
        sigma = np.asarray(self.psf_sigma_zyx_um)
        if sigma.shape != (3,):
            raise ValueError('Expected three PSF widths in ZYX order')
        parameters = (*sigma, self.internal_pitch_um, self.shell_sigma_um,
                      self.shell_inset_um, self.amplitude_adu, self.background_adu, self.interior_fraction)
        if not np.isfinite(parameters).all() or min(parameters[:5]) <= 0 or min(parameters[5:]) < 0:
            raise ValueError('Expected positive mesh-render pitches and widths, and nonnegative ADU and inset')
        if self.interior_fraction > 1.:
            raise ValueError('Interior emission must be between zero and the shell peak')


@dataclass(frozen=True)
class InteriorEllipsoids:
    """Per-ID optical ellipsoids in the same physical frame as the mask grid."""

    centers_zyx_um: np.ndarray
    rotations_zyx: np.ndarray
    axes_zyx_um: np.ndarray
    core_fraction: np.ndarray
    arc_profiles: np.ndarray | None = None
    inner_widths_um: np.ndarray | None = None

    def validate(self, size):
        if (self.centers_zyx_um.shape != (size, 3)
                or self.rotations_zyx.shape != (size, 3, 3)
                or self.axes_zyx_um.shape != (size, 3)
                or self.core_fraction.shape != (size,)
                or not all(np.isfinite(a).all() for a in
                           (self.centers_zyx_um, self.rotations_zyx, self.axes_zyx_um, self.core_fraction))
                or np.any(self.axes_zyx_um <= 0)
                or np.any((self.core_fraction <= 0) | (self.core_fraction >= 1))):
            raise ValueError('Expected one finite optical ellipsoid per mask ID')
        if self.arc_profiles is not None and (
                self.arc_profiles.ndim != 2 or self.arc_profiles.shape[0] != size
                or self.arc_profiles.shape[1] < 3 or not np.isfinite(self.arc_profiles).all()
                or np.any(self.arc_profiles <= 0)):
            raise ValueError('Expected one positive periodic arc profile per mask ID')
        if self.inner_widths_um is not None and (
                self.inner_widths_um.shape != (size,) or not np.isfinite(self.inner_widths_um).all()
                or np.any(self.inner_widths_um <= 0)):
            raise ValueError('Expected one positive inner ring width per mask ID')


def _ellipsoidal_profile(inside, signed_um, start, pad, pitch, optics, center, rotation, axes, core_fraction,
                         arc_direction=None, arc_strength=0., arc_profile=None, inner_width=.17):
    points = np.column_stack(np.nonzero(inside))
    coordinates_um = (points + start - pad + .5) * pitch - center
    ellipsoid_coords = (coordinates_um @ rotation) / axes
    radial = np.linalg.norm(ellipsoid_coords, axis=1)
    radius_um = np.cbrt(axes.prod())
    core_distance = (radial - core_fraction) * radius_um
    away_from_core = np.maximum(core_distance, 0.)
    distance_to_mask = signed_um[inside]
    # The inner ellipsoid is u=.685 and the grown surface is u=1.
    position = 1. - np.minimum(signed_um, 0.) / radius_um
    between = away_from_core / (away_from_core + distance_to_mask)
    position[inside] = np.where(core_distance <= 0,
                                .685 * radial / core_fraction, .685 + .315 * between)
    offset_um = (position - .915) * radius_um
    width_um = np.where(offset_um < 0., inner_width, .21)
    gate = expit((np.minimum(offset_um, 0.) + .20) / .065) / expit(.20 / .065)
    bell = np.exp(-.5 * (offset_um / width_um)**2) * gate
    if arc_profile is not None:
        emission_points = np.column_stack(np.nonzero(bell > 1e-5))
        local = ((emission_points + start - pad + .5)*pitch-center) @ rotation / axes
        theta = np.mod(np.arctan2(local[:, 1], local[:, 2]), 2*np.pi)
        bins = theta * len(arc_profile) / (2*np.pi)
        multiplier = np.interp(bins, np.arange(len(arc_profile)), arc_profile, period=len(arc_profile))
        bell[tuple(emission_points.T)] *= multiplier
        base = .10 * np.exp(-.5 * (np.maximum(offset_um, 0.) / .21)**2)
        weakest_peak = arc_profile.min()
        fill = optics.interior_fraction * weakest_peak * np.maximum(1.-bell/weakest_peak, 0.)**2
        return bell + base + np.where(offset_um < 0., fill, 0.)
    center_floor = min(optics.interior_fraction, .20)
    floor = center_floor * np.exp(-.5 * (np.maximum(offset_um, 0.) / .21)**2)
    light = bell + floor * (1. - bell)
    if arc_direction is not None:
        cos = (ellipsoid_coords @ arc_direction) / np.maximum(radial, 1e-8)
        variation = .70*cos + .30*(1.5*cos**2 - .5)
        light[inside] += arc_strength * bell[inside] * variation
    return light


def _emit_shells(masks, optics, cell_gain, interiors=None, arc_strength=0.):
    pitch = optics.internal_pitch_um
    # Leave room for Gaussian tails outside the tissue before sampling the camera.
    outer_width_um = max(optics.shell_sigma_um, .21) if interiors is not None else optics.shell_sigma_um
    shell_pad = int(np.ceil(4 * outer_width_um / pitch)) + 1
    pad = np.ceil(4 * np.asarray(optics.psf_sigma_zyx_um) / pitch).astype(int) + shell_pad
    volume = np.zeros(np.asarray(masks.shape_zyx) + 2 * pad, dtype=np.float32)
    for index, (lo, hi, gain) in enumerate(zip(masks.instance_offsets[:-1], masks.instance_offsets[1:], cell_gain)):
        if lo == hi:
            continue
        points = np.asarray(np.unravel_index(masks.instance_voxel_index[lo:hi], masks.shape_zyx))
        points += pad[:, None]
        start, stop = points.min(axis=1) - shell_pad, points.max(axis=1) + shell_pad + 1
        inside = np.zeros(stop - start, dtype=bool)
        inside[tuple(points - start[:, None])] = True
        inner = distance_transform_edt(inside)
        outer = distance_transform_edt(~inside)
        signed_um = np.where(inside, inner - .5, .5 - outer) * pitch
        if interiors is None:
            delta = (signed_um - optics.shell_inset_um) / optics.shell_sigma_um
            light = np.where(np.abs(delta) <= 4., np.exp(-.5 * delta**2), 0.)
            if optics.interior_fraction:
                light += optics.interior_fraction * np.clip(delta, 0., 1.)
        else:
            direction = None
            if arc_strength:
                rng = np.random.default_rng(int(masks.cell_id[index]) + 2095)
                direction = rng.standard_normal(3)
                direction /= np.linalg.norm(direction)
            light = _ellipsoidal_profile(inside, signed_um, start, pad, pitch, optics,
                                         interiors.centers_zyx_um[index], interiors.rotations_zyx[index],
                                         interiors.axes_zyx_um[index], interiors.core_fraction[index],
                                         direction, arc_strength,
                                         None if interiors.arc_profiles is None else interiors.arc_profiles[index],
                                         .17 if interiors.inner_widths_um is None else interiors.inner_widths_um[index])
        volume[tuple(slice(a, b) for a, b in zip(start, stop))] += gain * light.astype(np.float32)
    return volume, pad


def sample_fluorescence(internal, z_positions_um, pixel_yx_um, shape_yx, optics, cell_gain=None, *,
                        interiors=None, arc_strength=0.):
    """Sample blurred emission from instance masks on the internal optical grid."""
    optics.validate()
    if cell_gain is None:
        cell_gain = np.ones(len(internal.cell_id), dtype=np.float32)
    cell_gain = np.asarray(cell_gain, dtype=np.float32)
    if (cell_gain.shape != internal.cell_id.shape or not np.isfinite(cell_gain).all()
            or np.any(cell_gain < 0)):
        raise ValueError('Expected one finite nonnegative emission gain per soma')
    pitch = optics.internal_pitch_um
    if interiors is not None:
        interiors.validate(len(internal.cell_id))
    if not 0 <= arc_strength <= 1 or (arc_strength and interiors is None):
        raise ValueError('Arc strength must be in [0, 1] and requires ellipsoidal interiors')
    emission, pad = _emit_shells(internal, optics, cell_gain, interiors, arc_strength)
    blurred = gaussian_filter(emission, np.asarray(optics.psf_sigma_zyx_um) / pitch, mode='constant')
    height, width = shape_yx
    dy, dx = pixel_yx_um
    coords = np.ix_(z_positions_um, (np.arange(height) + .5) * dy, (np.arange(width) + .5) * dx)
    sample = [axis / pitch - .5 + offset for axis, offset in zip(coords, pad)]
    blurred = map_coordinates(blurred, np.stack(np.broadcast_arrays(*sample)), order=1, prefilter=False)
    return optics.background_adu + optics.amplitude_adu * blurred


def render_growth(growth: Growth, z_positions_um, pixel_yx_um=(.4, .4), *, stage=-1,
                  optics=GrowthOptics(), cell_gain=None):
    """Return fluorescence and exact geometric masks on the requested acquisition grid."""
    optics.validate()
    masks = rasterize(growth, z_positions_um, pixel_yx_um, stage=stage)
    pitch = optics.internal_pitch_um
    n = int(np.floor(growth.tissue_zyx_um[0] / pitch + .5))
    fixed_z = (np.arange(n) + .5) * pitch
    internal = rasterize(growth, fixed_z, (pitch, pitch), stage=stage)
    light = sample_fluorescence(internal, masks.z_positions_um, masks.pixel_yx_um,
                                masks.shape_zyx[1:], optics, cell_gain)
    return light, masks
