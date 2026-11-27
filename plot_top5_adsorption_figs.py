#!/usr/bin/env python3
"""
Publication-quality figures of the strongest binding configurations in DFT-final.xyz.

DFT-final.xyz holds 1000 ALA images: 5 adsorbates x 2 entropy levels x 5 cluster
sizes x 20 configurations.  For every (adsorbate, entropy) group this script

  * ranks configurations by DFT_E_ads (most negative = strongest binding), pooled
    over all cluster sizes of that entropy level,
  * selects the top N (default 5),
  * renders a two-view (top-down + tilted) figure per selected structure,
  * renders one composite 2 x N grid figure per (adsorbate, entropy) group,
  * writes the selected structures to XYZ plus a CSV summary.

Entropy level == number of distinct metal elements per cluster
(Entropy=2.0 -> binary alloy cluster, Entropy=6.0 -> AgCuNiPdPtAu cluster).

Usage
-----
    python plot_top5_adsorption_figs.py                    # full run, 300 dpi
    python plot_top5_adsorption_figs.py --top-n 5 --dpi 300 --outdir figs_top5
    python plot_top5_adsorption_figs.py --adsorbates N2 --entropies 6
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np
from ase.io import read, write
from matplotlib import pyplot as plt
from matplotlib.patches import Circle

# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------

METALS = ("Ag", "Au", "Cu", "Ni", "Pd", "Pt")
ADSORBATE_ELEMENTS = ("H", "N", "C", "O", "S")

# Atomic drawing radii (Angstrom), tuned for a ball-and-stick look.
RADII = {
    "Ag": 0.88, "Au": 0.88, "Cu": 0.74, "Ni": 0.70, "Pd": 0.84, "Pt": 0.84,
    "H": 0.26, "N": 0.42, "C": 0.40, "O": 0.40, "S": 0.52,
}

# Six mutually distinguishable metal hues, plus adsorbate colours.
COLORS = {
    "Ag": "#8f949c",  # medium silver-grey
    "Au": "#e6b422",  # gold
    "Cu": "#c4703c",  # copper
    "Ni": "#43a35c",  # green
    "Pd": "#2f6fa8",  # blue
    "Pt": "#b9bcd6",  # pale blue-grey
    "H": "#f2f2f2",
    "N": "#3b58d8",
    "C": "#3a3a3a",
    "O": "#d8433a",
    "S": "#d8c23a",
}

EDGE = "#1a1a1a"
BOND = "#5f5f63"

ENTROPY_LABEL = {
    2.0: "2-element (binary) alloy clusters",
    6.0: "6-element high-entropy clusters",
}

ADSORBATE_LABEL = {
    "H": "H", "H2": "H$_2$", "N": "N", "N2": "N$_2$", "NH3": "NH$_3$",
}

TILT_DEG = 62.0  # second view: tilt away from the adsorbate axis


# --------------------------------------------------------------------------------------
# Structure helpers
# --------------------------------------------------------------------------------------

def classify(atoms):
    """Return (adsorbate_indices, metal_indices)."""
    symbols = np.array(atoms.get_chemical_symbols())
    ads = np.where(np.isin(symbols, ADSORBATE_ELEMENTS))[0]
    met = np.where(np.isin(symbols, METALS))[0]
    if len(ads) == 0 or len(met) == 0:  # fall back: split on the known metal list
        met = np.array([i for i, s in enumerate(symbols) if s in METALS])
        ads = np.array([i for i, s in enumerate(symbols) if s not in METALS])
    return ads, met


def composition(atoms) -> str:
    """Compact formula, adsorbate first, e.g. Pd4Pt6 or HAg1Au2Cu1Ni2Pd2Pt2."""
    counts = Counter(atoms.get_chemical_symbols())
    ads = sorted((s, c) for s, c in counts.items() if s not in METALS)
    metals = sorted((s, c) for s, c in counts.items() if s in METALS)
    return "".join(f"{s}{c if c > 1 else ''}" for s, c in ads + metals)


def view_matrix(atoms) -> np.ndarray:
    """Rotation that puts the adsorbate on the +z side, so a +z camera looks at it."""
    ads, met = classify(atoms)
    u = atoms.positions[ads].mean(axis=0) - atoms.positions[met].mean(axis=0)
    n = np.linalg.norm(u)
    u = u / n if n > 1e-8 else np.array([0.0, 0.0, 1.0])
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(u, z)
    c = float(u @ z)
    s = np.linalg.norm(v)
    if s < 1e-8:  # already (anti)parallel to z
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return np.eye(3) + vx + vx @ vx * (1.0 / (1.0 + c))


def rot_x(deg: float) -> np.ndarray:
    t = np.deg2rad(deg)
    ct, st = np.cos(t), np.sin(t)
    return np.array([[1.0, 0.0, 0.0], [0.0, ct, -st], [0.0, st, ct]])


def shaded(hex_color: str, t: float) -> tuple:
    """Blend a colour: darker for distant atoms, brighter for close ones."""
    rgb = np.array(plt.matplotlib.colors.to_rgb(hex_color))
    k = 0.76 + 0.24 * float(np.clip(t, 0.0, 1.0))
    return tuple(np.clip(rgb * k, 0.0, 1.0))


# --------------------------------------------------------------------------------------
# Renderer
# --------------------------------------------------------------------------------------

def draw_atoms(ax, atoms, R, *, bond_cut=1.55, highlight_nn=True,
               caption_frac=0.46):
    """Project `atoms` through rotation `R`, draw it, and reserve a caption band.

    Returns a dict with binding geometry ({nn_index, nn_element, d_bind}) and the
    axes-fraction position of the caption anchor.
    """
    ads, met = classify(atoms)
    symbols = atoms.get_chemical_symbols()

    pos = atoms.positions - atoms.positions.mean(axis=0)
    pos = pos @ R.T  # world -> view frame

    # binding geometry: adsorbate atom closest to a metal atom
    dmat = np.linalg.norm(pos[ads][:, None, :] - pos[met][None, :, :], axis=2)
    ia, im = np.unravel_index(np.argmin(dmat), dmat.shape)
    ads_atom, nn_atom = ads[ia], met[im]

    # ---- adsorbate bonds and the adsorbate-surface contact (under the atoms)
    for a in range(len(ads)):
        for b in range(a + 1, len(ads)):
            if np.linalg.norm(pos[ads[a]] - pos[ads[b]]) <= bond_cut:
                ax.plot(*zip(pos[ads[a]][:2], pos[ads[b]][:2]), color=BOND,
                        lw=2.4, solid_capstyle="round", zorder=1)
    ax.plot(*zip(pos[ads_atom][:2], pos[nn_atom][:2]), color="#20202a",
            lw=1.4, ls=(0, (4, 2.5)), zorder=1.5)

    # ---- atoms, painted back to front
    z = pos[:, 2]
    zlo, zhi = z.min(), z.max()
    span = max(zhi - zlo, 1e-6)
    for i in np.argsort(z):
        t = (z[i] - zlo) / span
        r = RADII.get(symbols[i], 0.6)
        ax.add_patch(Circle(pos[i][:2], r, facecolor=shaded(COLORS.get(symbols[i], "#888888"), t),
                            edgecolor=EDGE, lw=0.8, zorder=10 + t))
        if r > 0.4:  # soft specular highlight for depth
            ax.add_patch(Circle(pos[i][:2] + np.array([-0.28 * r, 0.28 * r]),
                                0.30 * r, facecolor="white", edgecolor="none",
                                alpha=0.20, zorder=10 + t))

    if highlight_nn:
        r = RADII.get(symbols[nn_atom], 0.6)
        ax.add_patch(Circle(pos[nn_atom][:2], r * 1.5, facecolor="none",
                            edgecolor="#101018", lw=0.9, ls=(0, (1.5, 1.5)),
                            zorder=60))

    # ---- framing: whole spheres fit snugly, with a reserved band underneath for the caption
    xy = pos[:, :2]
    rad = np.array([RADII.get(s, 0.6) for s in symbols])
    if highlight_nn:
        rad[nn_atom] *= 1.5  # include the dashed highlight ring
    lo = (xy - rad[:, None]).min(axis=0)
    hi = (xy + rad[:, None]).max(axis=0)
    pad = 0.05 * max(hi - lo)
    x0, x1 = lo[0] - pad, hi[0] + pad
    y0, y1 = lo[1] - pad, hi[1] + pad
    band = caption_frac * (y1 - y0)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0 - band, y1)
    ax.set_aspect("equal")
    ax.set_axis_off()

    caption_y = 0.5 * band / (y1 - y0 + band)  # centre of the reserved band
    return {
        "nn_index": int(nn_atom),
        "nn_element": symbols[nn_atom],
        "d_bind": float(dmat[ia, im]),
        "caption_xy": (0.015, caption_y),
    }


def add_caption(ax, atoms, rank, meta, *, fontsize=9, show_rank=True):
    info = atoms.info
    label = ADSORBATE_LABEL.get(info["Adsorbate"], info["Adsorbate"])
    head = f"#{rank}  {label} on {composition(atoms)}" if show_rank else \
        f"{label} on {composition(atoms)}"
    lines = [
        head,
        f"{int(info['Cluster_Size'])}-atom cluster  ·  {info['Adsorbate_Site']} site",
        f"$E_{{ads}}$ = {float(info['DFT_E_ads']):.2f} eV   "
        f"(NN {meta['nn_element']}, {float(info['Nearest_Neighbor_Distance']):.2f} Å)",
    ]
    ax.text(*meta["caption_xy"], "\n".join(lines), transform=ax.transAxes,
            ha="left", va="center", fontsize=fontsize, color="#101018",
            linespacing=1.5,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white",
                      edgecolor="#9a9aa4", alpha=0.92, lw=0.7))


def group_title(adsorbate, entropy, n, unit="cluster") -> str:
    label = ADSORBATE_LABEL.get(adsorbate, adsorbate)
    ent = ENTROPY_LABEL.get(float(entropy), f"{float(entropy):g}-element clusters")
    return (f"{label} adsorption on {ent}  ·  top {n} by DFT $E_{{ads}}$")


# --------------------------------------------------------------------------------------
# Selection
# --------------------------------------------------------------------------------------

def select_top(images, adsorbates, entropies, top_n):
    """{(adsorbate, entropy): [atoms, ...]} ranked by most negative DFT_E_ads."""
    groups = {}
    for ads in adsorbates:
        for ent in entropies:
            sub = [a for a in images
                   if a.info["Adsorbate"] == ads
                   and abs(float(a.info["Entropy"]) - float(ent)) < 1e-9]
            sub.sort(key=lambda a: float(a.info["DFT_E_ads"]))
            groups[(ads, float(ent))] = sub[:top_n]
    return groups


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------

def single_figure(atoms, rank, entropy, path, dpi=300):
    R = view_matrix(atoms)
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.8))
    meta = None
    for ax, RR, name in ((axes[0], R, "view along the adsorbate axis"),
                         (axes[1], rot_x(TILT_DEG) @ R, f"tilted view ({TILT_DEG:.0f}°)")):
        m = draw_atoms(ax, atoms, RR)
        meta = meta or m
        ax.set_title(name, fontsize=9.5, color="#4a4a55", pad=2)
    add_caption(axes[0], atoms, rank, meta, fontsize=9)
    info = atoms.info
    fig.suptitle(f"{ADSORBATE_LABEL.get(info['Adsorbate'], info['Adsorbate'])} on "
                 f"{composition(atoms)} — rank {rank} ({int(info['Cluster_Size'])}-atom "
                 f"cluster, entropy {entropy:g})", fontsize=11.5, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.95), w_pad=0.6)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def composite_figure(atoms_list, adsorbate, entropy, path, dpi=300):
    n = len(atoms_list)
    fig, axes = plt.subplots(2, n, figsize=(3.9 * n, 8.6), squeeze=False)
    for col, atoms in enumerate(atoms_list):
        R = view_matrix(atoms)
        meta = None
        for row, (RR, name) in enumerate(((R, "view along adsorbate axis"),
                                          (rot_x(TILT_DEG) @ R, f"tilted view ({TILT_DEG:.0f}°)"))):
            ax = axes[row][col]
            m = draw_atoms(ax, atoms, RR)
            meta = meta or m
            add_caption(ax, atoms, col + 1, m, fontsize=8.4)
            if row == 0:
                ax.set_title(f"#{col + 1}", fontsize=12, pad=6)
            if col == 0:
                ax.text(-0.02, 0.72, name, transform=ax.transAxes, rotation=90,
                        ha="center", va="center", fontsize=10, color="#4a4a55")
    fig.suptitle(group_title(adsorbate, entropy, n), fontsize=15, y=0.985)
    fig.text(0.5, 0.004,
             "ranked by DFT adsorption energy, most negative first  ·  dashed ring = binding "
             "metal atom, dashed line = adsorbate–surface contact",
             ha="center", fontsize=9.5, color="#5a5a66")
    fig.tight_layout(rect=(0, 0.018, 1, 0.955), w_pad=0.4, h_pad=0.8)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="DFT-final.xyz")
    ap.add_argument("--outdir", default="figs_top5")
    ap.add_argument("--top-n", type=int, default=5)
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--adsorbates", nargs="*", default=["H", "H2", "N", "N2", "NH3"])
    ap.add_argument("--entropies", nargs="*", type=float, default=[2.0, 6.0])
    args = ap.parse_args()

    out = Path(args.outdir)
    (out / "composites").mkdir(parents=True, exist_ok=True)
    (out / "single").mkdir(parents=True, exist_ok=True)

    images = read(args.input, index=":")
    print(f"read {len(images)} images from {args.input}")

    groups = select_top(images, args.adsorbates, args.entropies, args.top_n)

    rows, selected = [], []
    for (ads, ent), atoms_list in groups.items():
        if not atoms_list:
            print(f"  ! no images for {ads} / entropy {ent:g}")
            continue
        tag = f"{ads}_ent{ent:g}"
        for rank, atoms in enumerate(atoms_list, start=1):
            idx = int(atoms.info.get("Index", -1))
            single_figure(atoms, rank, ent,
                          out / "single" / f"{tag}_rank{rank}_idx{idx}.png", dpi=args.dpi)
            selected.append(atoms)
            rows.append({
                "adsorbate": ads,
                "entropy_elements": f"{ent:g}",
                "rank_in_group": rank,
                "image_index": idx,
                "composition": composition(atoms),
                "cluster_size": int(atoms.info["Cluster_Size"]),
                "site": atoms.info["Adsorbate_Site"],
                "DFT_E_ads_eV": round(float(atoms.info["DFT_E_ads"]), 4),
                "nearest_neighbor_element": atoms.info["Nearest_Neighbor_Element"],
                "nearest_neighbor_distance_A":
                    round(float(atoms.info["Nearest_Neighbor_Distance"]), 4),
                "DFT_Energy_eV": round(float(atoms.info["DFT_Energy"]), 4),
            })
        composite_figure(atoms_list, ads, ent, out / "composites" / f"{tag}.png", dpi=args.dpi)
        eads = ", ".join(f"{float(a.info['DFT_E_ads']):.2f}" for a in atoms_list)
        print(f"  {ads:>3s} / entropy {ent:g}: E_ads = [{eads}] eV")

    write(out / "selected_structures.xyz", selected)
    with open(out / "selected_top_sites.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nwrote {len(selected)} structures -> {out / 'selected_structures.xyz'}")
    print(f"wrote summary            -> {out / 'selected_top_sites.csv'}")
    print(f"figures                  -> {out / 'composites'} ({len(groups)} files), "
          f"{out / 'single'} ({len(selected)} files)")


if __name__ == "__main__":
    main()
