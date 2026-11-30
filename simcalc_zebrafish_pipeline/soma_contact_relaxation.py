"""Conservative local relaxation of shared boundaries on a fixed 3D label grid."""
from collections import defaultdict

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt, find_objects
from scipy.ndimage import gaussian_filter, generate_binary_structure, label


_FACE = generate_binary_structure(3, 1)
_NEIGHBORS = _FACE.copy()
_NEIGHBORS[1, 1, 1] = False


def _contacts(labels):
    contact = np.zeros(labels.shape, dtype=bool)
    for axis in range(3):
        a = [slice(None)] * 3
        b = a.copy()
        a[axis], b[axis] = slice(None, -1), slice(1, None)
        a, b = tuple(a), tuple(b)
        shared = (labels[a] > 0) & (labels[b] > 0) & (labels[a] != labels[b])
        contact[a] |= shared
        contact[b] |= shared
    return contact


def _proposal_fields(labels, movable, sigma):
    ids, inverse = np.unique(labels, return_inverse=True)
    if ids[0] != 0:
        ids, inverse = np.r_[0, ids], inverse + 1
    compact = inverse.reshape(labels.shape)
    own = np.zeros(labels.shape, dtype=np.float32)
    best = np.full(labels.shape, -np.inf, dtype=np.float32)
    alternative = np.zeros_like(labels)
    margin = np.ceil(3. * sigma).astype(int) + 1
    for index, box in enumerate(find_objects(compact), 1):
        region = tuple(slice(max(0, item.start - pad), min(size, item.stop + pad))
                       for item, pad, size in zip(box, margin, labels.shape))
        mask = compact[region] == index
        candidates = movable[region] & ~mask & binary_dilation(mask, structure=_FACE)
        blurred = gaussian_filter(mask.astype(np.float32), sigma, mode='constant', truncate=3.)
        own[region][mask] = blurred[mask]
        selected = candidates & (blurred > best[region])
        best[region][selected] = blurred[selected]
        alternative[region][selected] = ids[index]
    return alternative, best - own


def _incident_connected(block, target):
    region = block == target
    neighbors = region & _NEIGHBORS
    n = np.count_nonzero(neighbors)
    if n < 2:
        return n == 1
    region[1, 1, 1] = False
    components, _ = label(region, structure=_FACE)
    incident = components[neighbors]
    return bool(np.all(incident == incident[0]))


def _can_switch(labels, point, target):
    z, y, x = point
    block = labels[z-1:z+2, y-1:y+2, x-1:x+2]
    return _incident_connected(block, labels[point]) and _incident_connected(block, target)


def relax_contacts(labels, spacing_zyx_um, *, sigma_um=.65, band_um=.63, sweeps=3,
                   observation_yx=None, editable_yx=None, balance_slices=1):
    """Round contacts with balanced exchanges within narrow groups of Z sections.

    Paired edits preserve each ID's 3D volume, its presence in each Z section,
    and the foreground and outer rim. Use one slice for exact per-plane areas.
    """
    labels = np.asarray(labels)
    spacing = np.asarray(spacing_zyx_um, dtype=float)
    if (labels.ndim != 3 or not np.issubdtype(labels.dtype, np.integer) or np.any(labels < 0)
            or spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0)
            or not np.isfinite([sigma_um, band_um]).all() or min(sigma_um, band_um) <= 0
            or not isinstance(sweeps, (int, np.integer)) or sweeps < 1
            or not isinstance(balance_slices, (int, np.integer)) or balance_slices < 1):
        raise ValueError('Expected 3D labels, positive sampling pitches and relaxation parameters')
    result = labels.copy()
    contacts = _contacts(labels)
    if not contacts.any():
        return result, [0] * sweeps
    movable = binary_erosion(labels > 0, structure=_FACE, border_value=0)
    movable &= distance_transform_edt(~contacts, sampling=spacing) <= band_um + 1e-8
    if editable_yx is not None:
        editable = np.zeros(labels.shape[1:], dtype=bool)
        editable[editable_yx] = True
        movable &= editable
    region = np.zeros(labels.shape[1:], dtype=bool)
    if observation_yx is not None:
        region[observation_yx] = True
    area = {}
    if balance_slices > 1:
        for z, frame in enumerate(result):
            for observed in np.unique(region):
                ids, counts = np.unique(frame[region == observed], return_counts=True)
                area.update({(z, observed, int(id_)): int(count)
                             for id_, count in zip(ids, counts) if id_})
    swaps = []
    for sweep in range(sweeps):
        alternative, gain = _proposal_fields(result, movable, sigma_um / spacing)
        pairs = defaultdict(lambda: ([], []))
        for z, y, x in zip(*np.nonzero(alternative)):
            point = (z, y, x)
            a, b = sorted((int(result[point]), int(alternative[point])))
            direction = int(result[point] == b)
            z_group = (z + sweep % balance_slices) // balance_slices
            pairs[z_group, region[y, x], a, b][direction].append((gain[point], point))
        accepted = 0
        for (_, observed, a, b), (forward, backward) in pairs.items():
            if not forward or not backward:
                continue
            forward.sort(reverse=True)
            backward.sort(reverse=True)
            used = set()
            for benefit, first in forward:
                if benefit + backward[0][0] <= .012:
                    break
                if result[first] != a or not _can_switch(result, first, b):
                    continue
                for index, (other_benefit, second) in enumerate(backward):
                    if benefit + other_benefit <= .012:
                        break
                    if index in used or result[second] != b:
                        continue
                    cross_z = first[0] != second[0]
                    if cross_z:
                        remove = ((first[0], observed, a), (second[0], observed, b))
                        add = ((first[0], observed, b), (second[0], observed, a))
                        if any(area.get(key, 0) < 2 for key in remove) or any(key not in area for key in add):
                            continue
                    distance = np.hypot((first[1]-second[1]) * spacing[1], (first[2]-second[2]) * spacing[2])
                    if cross_z:
                        distance = np.hypot(distance, (first[0]-second[0]) * spacing[0])
                    if distance > 2.52:
                        continue
                    result[first] = b
                    if _can_switch(result, second, a):
                        result[second] = a
                        if cross_z:
                            for key in remove:
                                area[key] -= 1
                            for key in add:
                                area[key] += 1
                        used.add(index)
                        accepted += 1
                        break
                    result[first] = a
        swaps.append(accepted)
    return result, swaps


def open_contact_junctions(labels, spacing_zyx_um, *, threshold=.22):
    """Open submicron gaps at multi-soma junctions on the sampled 3D grid."""
    labels = np.asarray(labels)
    spacing = np.asarray(spacing_zyx_um, dtype=float)
    if (labels.ndim != 3 or not np.issubdtype(labels.dtype, np.integer) or np.any(labels < 0)
            or spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0)
            or not 0 < threshold <= 1):
        raise ValueError('Expected 3D labels, positive sampling pitches and a threshold in (0, 1]')
    score = np.zeros(labels.shape, dtype=np.float32)
    for frame, scores in zip(labels, score):
        corners = np.stack((frame[:-1, :-1], frame[1:, :-1],
                            frame[:-1, 1:], frame[1:, 1:]), axis=-1)
        corners.sort(axis=-1)
        junction = (corners[..., 0] > 0) & (np.count_nonzero(np.diff(corners, axis=-1), axis=-1) >= 2)
        scores[:-1, :-1] += junction
        scores[1:, :-1] += junction
        scores[:-1, 1:] += junction
        scores[1:, 1:] += junction
    np.minimum(score, 1., out=score)
    gaussian_filter(score, .28 / spacing, output=score)
    interior = binary_erosion(labels > 0, structure=_FACE)
    candidates = (score >= threshold) & interior
    edits = np.argwhere(candidates)
    order = np.argsort(-score[candidates], kind='stable')
    result = labels.copy()
    losses = {}
    budgets = []
    for frame in labels:
        ids, areas = np.unique(frame[frame > 0], return_counts=True)
        budgets.append(dict(zip(map(int, ids), (areas * .12).astype(int))))
    for z, y, x in edits[order]:
        cell = int(labels[z, y, x])
        key = (z, cell)
        if losses.get(key, 0) >= budgets[z][cell]:
            continue
        block = result[z-1:z+2, y-1:y+2, x-1:x+2]
        if _incident_connected(block, cell):
            result[z, y, x] = 0
            losses[key] = losses.get(key, 0) + 1
    return result


def reslice_labels(labels, z_grid_um, depths_um):
    """Resample a frozen label volume at physical depths using nearest Z samples."""
    z = np.asarray(z_grid_um, dtype=float)
    depths = np.asarray(depths_um, dtype=float)
    if (z.ndim != 1 or len(z) != len(labels) or len(z) < 2
            or not np.all(np.isfinite(z)) or not np.all(np.diff(z) > 0)
            or depths.ndim != 1 or not np.all(np.isfinite(depths))
            or np.any((depths < z[0]) | (depths > z[-1]))):
        raise ValueError('Requested depths must lie inside the sampled label volume')
    hi = np.clip(np.searchsorted(z, depths), 1, len(z) - 1)
    lo = hi - 1
    index = np.where(depths - z[lo] <= z[hi] - depths, lo, hi)
    return labels[index]
