"""Utility functions for file I/O, geometry, and element symbols."""

import os
import numpy as np
import networkx as nx
from .constants import METALS, HALOGENS
from ase.io.cif import CIFBlock, parse_cif
from ase.neighborlist import neighbor_list
from ncitools.constants import RADII
from ase import Atoms
from ase.io import read
from ase.io.proteindatabank import read_proteindatabank
from pathlib import Path
import tempfile

def read_input(file):
    """Read molecular structure file (PDB or other ASE formats).
    Returns (filename, extension, directory, ASE Atoms object).
    """

    ext = os.path.splitext(file)[1]

    if ext == ".pdb":
        try:
            atoms = read_proteindatabank(file)
            atoms.set_pbc(False)
            return atoms
        except KeyError:
            atoms = read_pdb_normalized(file)
            atoms.set_pbc(False)
            return atoms
    elif ext == ".cif":
        return read_cif_clean(file)
    else:
        atoms = read(file)
        return atoms

def read_pdb_normalized(filename):
    filename = Path(filename)

    with open(filename, "r") as f:
        lines = f.readlines()

    fixed_lines = []

    for line in lines:
        if line.startswith(("ATOM  ", "HETATM")) and len(line) >= 78:
            element = line[76:78].strip().upper()

            if element == "D":
                line = line[:76] + " H" + line[78:]

        fixed_lines.append(line)

    # Temporal copy of loaded PDB
    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".pdb",
        delete=False
    ) as tmp:
        tmp.writelines(fixed_lines)
        tmp_path = Path(tmp.name)

    try:
        atoms = read_proteindatabank(str(tmp_path))
    finally:
        tmp_path.unlink(missing_ok=True)

    return atoms



def check_atomic_connectivity(atoms: Atoms, G: nx.Graph) -> list[str]:
    """Warn if nonmetals have unusual connectivity."""

    warnings = []

    max_covalent_connectivity = {
        "H": 1, "He": 0,
        "B": 4, "C": 4, "N": 4, "O": 2, "F": 1, "Ne": 0,
        "Si": 6, "P": 6, "S": 6, "Cl": 6, "Ar": 0,
        "As": 6, "Se": 6, "Br": 6,
        "Sb": 6, "Te": 6, "I": 7,

 }

    for atom_idx, atom in enumerate(atoms):
        symbol = atom.symbol

        count_covalent = sum(
            1
            for nbr in G.neighbors(atom_idx)
            if not isinstance(nbr, str)
            and G.edges[atom_idx, nbr].get("bond_type")
            == "covalent"
        )

        count_coordination = sum(
            1
            for nbr in G.neighbors(atom_idx)
            if not isinstance(nbr, str)
            and G.edges[atom_idx, nbr].get("bond_type")
            == "coordination"
        )

        count = count_covalent + count_coordination

        # All other nonmetals must have at least one neighbour
        if count == 0 and symbol in ("H", "B", "C", "N", "O", "Si",
                                     "P", "S", "As", "Se", "Sb", "Te"):
            message = (
                f"WARNING: {symbol} atom {atom_idx + 1} "
                "has no covalent or coordination neighbours."
            )
            warnings.append(message)
            continue

        # Check typical connectivity for selected elements
        if symbol in max_covalent_connectivity:
            if count_covalent > max_covalent_connectivity[symbol]:
                message = (
                    f"WARNING: {symbol} atom {atom_idx + 1} "
                    f"has an unusual number of covalent neighbours: {count}."
                )
                warnings.append(message)

    return warnings



def get_symbol(z):
    """Return element symbol for atomic number Z (common elements)."""

    symbols = {
        1: 'H', 2: 'He', 3: 'Li', 4: 'Be', 5: 'B', 6: 'C', 7: 'N', 8: 'O',
        9: 'F', 10: 'Ne', 11: 'Na', 12: 'Mg', 13: 'Al', 14: 'Si', 15: 'P',
        16: 'S', 17: 'Cl', 18: 'Ar', 19: 'K', 20: 'Ca', 21: 'Sc', 22: 'Ti',
        23: 'V', 24: 'Cr', 25: 'Mn', 26: 'Fe', 27: 'Co', 28: 'Ni', 29: 'Cu',
        30: 'Zn', 31: 'Ga', 32: 'Ge', 33: 'As', 34: 'Se', 35: 'Br', 36: 'Kr',
        37: 'Rb', 38: 'Sr', 39: 'Y', 40: 'Zr', 41: 'Nb', 42: 'Mo', 43: 'Tc',
        44: 'Ru', 45: 'Rh', 46: 'Pd', 47: 'Ag', 48: 'Cd', 49: 'In', 50: 'Sn',
        51: 'Sb', 52: 'Te', 53: 'I', 54: 'Xe', 55: 'Cs', 56: 'Ba', 57: 'La',
        58: 'Ce', 59: 'Pr', 60: 'Nd', 61: 'Pm', 62: 'Sm', 63: 'Eu', 64: 'Gd',
        65: 'Tb', 66: 'Dy', 67: 'Ho', 68: 'Er', 69: 'Tm', 70: 'Yb', 71: 'Lu',
        72: 'Hf', 73: 'Ta', 74: 'W', 75: 'Re', 76: 'Os', 77: 'Ir', 78: 'Pt',
        79: 'Au', 80: 'Hg', 81: 'Tl', 82: 'Pb', 83: 'Bi', 84: 'Po', 85: 'At',
        86: 'Rn', 87: 'Fr', 88: 'Ra', 89: 'Ac', 90: 'Th', 91: 'Pa', 92: 'U',
        93: 'Np', 94: 'Pu', 95: 'Am', 96: 'Cm', 97: 'Bk', 98: 'Cf', 99: 'Es',
        100: 'Fm', 101: 'Md', 102: 'No', 103: 'Lr', 104: 'Rf', 105: 'Db',
        106: 'Sg', 107: 'Bh', 108: 'Hs', 109: 'Mt', 110: 'Ds', 111: 'Rg',
        112: 'Cn', 113: 'Nh', 114: 'Fl', 115: 'Mc', 116: 'Lv', 117: 'Ts',
        118: 'Og'
    }

    return symbols.get(z, 'X')


# --------------------------------------------------------------------------- #
#  CIF loading and disorder filtering
# --------------------------------------------------------------------------- #
OCCUPANCY_TOL = 1e-3
DISORDER_OVERLAP_FACTOR = 0.60

def _parse_occupancy(value):
    """Parse CIF occupancy values including uncertainties"""
    if value is None:
        return 1.0
    if isinstance(value, (int, float, np.floating)):
        return float(value)
    text = str(value).strip()
    if text in ("", ".", "?"):
        return 1.0
    try:
        return float(text.split("(")[0])
    except ValueError:
        return 1.0


def _filter_cif_disorder_groups(block):
    """
    Keep only the major disorder group per assembly before symmetry expansion.
    Ordered atoms (group '.', '?', '0') and unassigned negative SHELXL groups
    (PART < 0) are preserved for ASE expansion and post-symmetry overlap pruning.
    """
    tags = dict(block._tags)
    xs = tags.get("_atom_site_fract_x")
    if xs is None:
        xs = tags.get("_atom_site_Cartn_x")
    if not isinstance(xs, (list, np.ndarray)) or len(xs) == 0:
        return block, []

    n_sites = len(xs)
    groups = tags.get("_atom_site_disorder_group")
    if not isinstance(groups, (list, np.ndarray)) or len(groups) != n_sites:
        return block, []

    assemblies = tags.get("_atom_site_disorder_assembly")
    if not isinstance(assemblies, (list, np.ndarray)) or len(assemblies) != n_sites:
        assemblies = ["."] * n_sites

    occs = tags.get("_atom_site_occupancy")
    if not isinstance(occs, (list, np.ndarray)) or len(occs) != n_sites:
        occs = [1.0] * n_sites

    assembly_map = {}
    ordered_indices = set()
    negative_groups = set()

    for idx in range(n_sites):
        grp = str(groups[idx]).strip()
        if grp in ("", ".", "?", "0"):
            ordered_indices.add(idx)
            continue

        asm = str(assemblies[idx]).strip() or "."
        if grp.startswith("-"):
            negative_groups.add(grp)
            # Without an explicit assembly, PART -1 / -2 are independent special-position
            # fragments and must not compete with each other or with PART 1/2
            if asm in (".", "?"):
                ordered_indices.add(idx)
                continue

        assembly_map.setdefault(asm, {}).setdefault(grp, []).append(idx)

    warnings = []
    if negative_groups:
        warnings.append(
            f"WARNING: Negative SHELXL disorder group(s) {sorted(negative_groups)} "
            "detected (special-position disorder); symmetry overlaps will be pruned."
        )

    if not assembly_map:
        return block, warnings

    kept_indices = set(ordered_indices)

    for asm, grp_dict in assembly_map.items():
        # Use MAX occupancy per group so special-position atoms (e.g. 0.5 * occ)
        # inside PART 1/2 do not drag down the group's score
        stats = {
            grp: float(max(_parse_occupancy(occs[i]) for i in idxs))
            for grp, idxs in grp_dict.items()
        }
        major_grp = min(stats, key=lambda g: (-round(stats[g], 6), g))
        kept_indices.update(grp_dict[major_grp])

        dropped = [g for g in grp_dict if g != major_grp]
        if dropped:
            n_dropped = sum(len(grp_dict[g]) for g in dropped)
            dropped_desc = ", ".join(f"'{g}' (occ={stats[g]:.2f})" for g in sorted(dropped))
            warnings.append(
                f"WARNING: CIF disorder assembly '{asm}': kept major group "
                f"'{major_grp}' (occ={stats[major_grp]:.2f}), removed minor "
                f"group(s) {dropped_desc} ({n_dropped} site(s))."
            )

    keep_sorted = sorted(kept_indices)
    if len(keep_sorted) == n_sites:
        return block, warnings

    filtered_tags = {}
    for key, val in tags.items():
        if (
            key.startswith("_atom_site_")
            and not key.startswith("_atom_site_aniso_")
            and isinstance(val, (list, np.ndarray))
            and len(val) == n_sites
        ):
            filtered_tags[key] = [val[i] for i in keep_sorted]
        else:
            filtered_tags[key] = val

    return CIFBlock(block.name, filtered_tags), warnings


def _resolve_residual_occupancy(atoms,
                                overlap_factor=DISORDER_OVERLAP_FACTOR):
    """
    Enforce the major element on substitutional disorder sites and prune
    unphysically overlapping fractional-occupancy atoms after symmetry expansion.
    """
    occ_map = atoms.info.get("occupancy", {})
    if not occ_map:
        return atoms, []

    warnings = []
    tags = atoms.get_tags()
    symbols = atoms.get_chemical_symbols()
    atom_occ = np.ones(len(atoms), dtype=float)
    reported_sub_tags = set()

    for i, (tag, sym) in enumerate(zip(tags, symbols)):
        entry = occ_map.get(str(tag), occ_map.get(tag, {}))
        if not entry:
            continue

        # Explicitly enforce the highest-occupancy species on mixed sites (EXYZ)
        if len(entry) > 1:
            major_sym = max(entry, key=lambda el: (round(float(entry[el]), 6), el))
            if sym != major_sym:
                atoms[i].symbol = major_sym
                symbols[i] = major_sym
                sym = major_sym
            if tag not in reported_sub_tags:
                reported_sub_tags.add(tag)
                comp = ", ".join(f"{el}:{float(val):.2f}" for el, val in entry.items())
                warnings.append(
                    f"WARNING: Substitutional disorder at crystallographic site {tag} "
                    f"({comp}); kept major species '{sym}'."
                )

        atom_occ[i] = float(entry.get(sym, 1.0))

    occ_limit = 1.0 - OCCUPANCY_TOL
    if np.any(atom_occ < occ_limit):
        max_cutoff = max(
            1.0,
            2.0 * overlap_factor * max(RADII.get(s, 1.5) for s in set(symbols)),
        )
        i_list, j_list, d_list = neighbor_list("ijd", atoms, cutoff=max_cutoff)

        overlaps = []
        for i, j, d in zip(i_list, j_list, d_list):
            if i >= j:
                continue
            if atom_occ[i] >= occ_limit and atom_occ[j] >= occ_limit:
                continue  # full-occupancy clash is left for check_spatial_clashes
            limit = overlap_factor * (RADII.get(symbols[i], 1.5) + RADII.get(symbols[j], 1.5))
            if d < limit:
                overlaps.append((float(d), int(i), int(j)))

        overlaps.sort(key=lambda item: item[0])
        removed = set()

        for d, i, j in overlaps:
            if i in removed or j in removed:
                continue
            drop = i if atom_occ[i] < atom_occ[j] else j
            removed.add(drop)

        if removed:
            keep_mask = [idx not in removed for idx in range(len(atoms))]
            removed_summary = ", ".join(
                f"{symbols[idx]}(occ={atom_occ[idx]:.2f})" for idx in sorted(removed)[:8]
            )
            if len(removed) > 8:
                removed_summary += f", ... (+{len(removed) - 8} more)"
            warnings.append(
                f"WARNING: Removed {len(removed)} overlapping fractional-occupancy "
                f"atom(s) after symmetry expansion: {removed_summary}."
            )
            atoms = atoms[keep_mask]
            atom_occ = atom_occ[keep_mask]

        remaining_partial = int(np.sum(atom_occ < occ_limit))
        if remaining_partial > 0:
            warnings.append(
                f"WARNING: {remaining_partial} atom(s) retain fractional occupancy "
                "(< 1.0) without steric overlap (partial solvent or special positions); kept as-is."
            )

    return atoms, warnings


def read_cif_clean(filename):
    """Read a CIF file, resolve disorder to the major component, and store warnings in atoms.info."""
    with open(filename, "r", encoding="utf-8", errors="replace") as fh:
        blocks = [b for b in parse_cif(fh) if b.has_structure()]

    if not blocks:
        raise ValueError(f"No valid crystal structure found in {filename}")

    # Keeps ASE's default behaviour (last block) until multi-block export is added
    block = blocks[-1]

    bulk_warnings = []
    squeeze_keys = (
        "_platon_squeeze_void_volume",
        "_platon_squeeze_void_count_electrons",
        "_smtbx_masks_void_volume",
        "_smtbx_masks_void_count_electrons",
    )
    meta_upper = (
        str(block._tags.get("_shelx_res_file", ""))
        + " "
        + str(block._tags.get("_refine_special_details", ""))
    ).upper()
    if (
        any(k in block._tags for k in squeeze_keys)
        or "SQUEEZE" in meta_upper
        or "SWAT" in meta_upper.split()
    ):
        bulk_warnings.append(
            "WARNING: Bulk/diffuse solvent correction (SQUEEZE/MASK/SWAT) detected "
            "in CIF; amorphous solvent in crystal voids is absent from coordinates."
        )

    filtered_block, pre_warnings = _filter_cif_disorder_groups(block)
    atoms = filtered_block.get_atoms(fractional_occupancies=True)
    atoms, post_warnings = _resolve_residual_occupancy(atoms)

    atoms.info["disorder_warnings"] = bulk_warnings + pre_warnings + post_warnings
    return atoms