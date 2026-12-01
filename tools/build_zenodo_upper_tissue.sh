#!/usr/bin/env bash
# Run from the repository root with the project Python environment activated.
set -euo pipefail
backup=${1:?Supply the archived article run directory}
checkout=${2:?Supply the Light Lab checkout from the article preset}
work=${3:?Supply a new output directory}
mkdir -p "$(dirname "$work")"
mkdir "$work"
preset=docs/article/zenodo_3d_preset.json
python -m tools.pack_zenodo_article_masks --backup "$backup" --output "$work/packed"
python -m tools.refine_zenodo_article_corridor geometry --backup "$backup" --source "$work/packed" --output "$work/refined"
for stage in packed refined; do
    for index in 1 2; do
        depth=$((5+10*index))
        python -m tools.render_main_light_on_3d_masks --checkout "$checkout" --base "$backup/source" \
            --slab "$work/$stage/slab_z$depth.npz" --output "$work/$stage/z$depth" --plane-index "$index" \
            --preset "$preset" --calibration "$preset" --axial-sigma-um .70 --seed 44
    done
done
python -m tools.refine_zenodo_article_corridor finish --backup "$backup" --source "$work/packed" --output "$work/refined"
python -m tools.render_zenodo_local_photometry --backup "$backup" --source "$work/refined" --output "$work/light" --refine-tissue --refine-background
python -m tools.redistribute_zenodo_contacts --backup "$backup" --geometry "$work/refined" --previous "$work/light" --output "$work/contacts"
python -m tools.exclude_zenodo_upper_corners --backup "$backup" --source "$work/contacts" --output "$work/final"
python -m tools.export_zenodo_article_figures "$work/final" --backup "$backup"
