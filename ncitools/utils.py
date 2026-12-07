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
    Filter CIF sites before symmetry expansion: keep ordered atoms ('.', '?', '0')
    and the major positive disorder group per assembly, and exclude negative SHELXL
    groups (PART < 0).
    """
    tags = dict(block._tags)
    xs = tags.get("_atom_site_fract_x")
    if xs is None:
        xs = tags.get("_atom_site_cartn_x")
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
    negative_groups = {}

    for idx in range(n_sites):
        grp = str(groups[idx]).strip()
        if grp in ("", ".", "?", "0"):
            ordered_indices.add(idx)
            continue

        asm = str(assemblies[idx]).strip() or "."
        if grp.startswith("-"):
            negative_groups.setdefault((asm, grp), []).append(idx)
            continue
        else:
            assembly_map.setdefault(asm, {}).setdefault(grp, []).append(idx)

    if not assembly_map and not negative_groups:
        return block, []


    warnings = []
    labels = tags.get("_atom_site_label")
    has_labels = isinstance(labels, (list, np.ndarray)) and len(labels) == n_sites
    kept_indices = set(ordered_indices)
    resolved_major_indices = set()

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
            resolved_major_indices.update(grp_dict[major_grp])
            dropped_indices = [i for g in sorted(dropped) for i in grp_dict[g]]
            dropped_desc = ", ".join(f"'{g}' (occ={stats[g]:.2f})" for g in sorted(dropped))
            label_note = ""
            if has_labels:
                preview = ", ".join(str(labels[i]) for i in dropped_indices)
                label_note = f" [{preview}]"
            warnings.append(
                f"WARNING: CIF disorder assembly '{asm}': kept major group "
                f"'{major_grp}' (occ={stats[major_grp]:.2f}), removed minor "
                f"group(s) {dropped_desc} ({len(dropped_indices)} CIF site(s){label_note})."
            )

    for (asm, grp), idxs in sorted(negative_groups.items()):
        max_occ = float(max(_parse_occupancy(occs[i]) for i in idxs))
        label_note = ""
        if has_labels:
            preview = ", ".join(str(labels[i]) for i in idxs)
            label_note = f" [{preview}]"
        warnings.append(
            f"WARNING: CIF negative disorder group '{grp}' (assembly '{asm}', "
            f"occ={max_occ:.2f}): excluded from final structure "
            f"({len(idxs)} CIF site(s){label_note}); special-position disorder "
            "(PART < 0) is not included."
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

    # Normalize occupancy to 1 for major-group sites whose minor partners were removed
    if "_atom_site_occupancy" in filtered_tags and resolved_major_indices:
        filtered_tags["_atom_site_occupancy"] = [
            1.0 if orig_idx in resolved_major_indices else val
            for orig_idx, val in zip
            (keep_sorted, filtered_tags["_atom_site_occupancy"])
        ]

    return CIFBlock(block.name, filtered_tags), warnings


def _resolve_residual_occupancy(atoms):
    """
    Post-symmetry occupancy check:
    - enforce the highest-occupancy species on substitutional sites (EXYZ),
    - report any remaining fractional-occupancy atoms (< 1.0) without modifying geometry.
    """
    occ_map = atoms.info.get("occupancy", {})
    if not occ_map:
        return atoms, []

    warnings = []
    site_kinds = atoms.arrays.get("spacegroup_kinds")
    symbols = atoms.get_chemical_symbols()
    reported_sub_kinds = set()
    partial_sites = {}
    occ_limit = 1.0 - OCCUPANCY_TOL

    for i, (kind, sym) in enumerate(zip(site_kinds, symbols)):
        entry = occ_map.get(str(kind), occ_map.get(kind, {}))
        if not entry:
            continue

        # Explicitly enforce the highest-occupancy species on mixed sites (EXYZ)
        if len(entry) > 1:
            major_sym = min(entry, key=lambda el: (-round(float(entry[el]), 6), el))
            if sym != major_sym:
                atoms[i].symbol = major_sym
                sym = major_sym
            if kind not in reported_sub_kinds:
                reported_sub_kinds.add(kind)
                comp = ", ".join(f"{el}:{float(val):.2f}" for el, val in entry.items())
                warnings.append(
                    f"WARNING: Substitutional disorder at crystallographic site {kind} "
                    f"({comp}); kept major species '{sym}'."
                )

        total_occ = sum(float(v) for v in entry.values())
        if total_occ < occ_limit:
            if kind not in partial_sites:
                partial_sites[kind] = [sym, total_occ, 0]
            partial_sites[kind][2] += 1

    if partial_sites:
        total_partial = sum(item[2] for item in partial_sites.values())
        items = list(partial_sites.values())
        preview = ", ".join(
            f"{sym}(occ={occ:.2f}, x{cnt})" for sym, occ, cnt in items)
        warnings.append(
                f"WARNING: {total_partial} atom(s) retain fractional occupancy (< 1.0) "
                "after symmetry expansion (special positions, partial solvent, or "
                f"untagged disorder): {preview}; kept as-is."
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