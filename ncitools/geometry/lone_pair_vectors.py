import numpy as np

PNICTOGENS = {"N", "P", "As", "Sb", "Bi"}
CHALCOGENS = {"O", "S", "Se", "Te"}
HALOGENS = {"F", "Cl", "Br", "I"}
NONMETALS = PNICTOGENS | CHALCOGENS | HALOGENS

# Standard VSEPR reference angles
ANGLE_LINEAR = 180.0
ANGLE_TRIGONAL = 120.0
ANGLE_TETRA = float(np.degrees(np.arccos(-1.0 / 3.0)))  # ~109 deg

# Single angular tolerance for linearity, coplanarity and planarity checks
ANGLE_TOL_DEG = 10.0
COS_LINEAR_TOL = -np.cos(np.radians(ANGLE_TOL_DEG))     # angle >= 165 deg
SIN_PLANAR_TOL = np.sin(np.radians(ANGLE_TOL_DEG))      # elevation <= 10 deg


def _bond_vector(atoms, idx_from, idx_to):
    """Return the vector from idx_from to idx_to, respecting PBC if enabled."""
    use_mic = bool(np.any(atoms.pbc))
    return atoms.get_distance(idx_from, idx_to, mic=use_mic, vector=True)


def _is_aromatic_atom(G, idx):
    """Check if an atom is marked as aromatic in the molecular graph."""
    if G.nodes[idx].get("aromatic", False) or G.nodes[idx].get("is_aromatic", False):
        return True
    if any(idx in ring for ring in G.graph.get("aromatic_rings", [])):
        return True
    return any(G[idx][n].get("aromatic", False) for n in G.neighbors(idx))


def compute_lone_pair_vectors(atoms, G, acc_idx):
    """
    Compute lone-pair directional geometry for a nonmetal acceptor atom
    with 0 to 3 covalent/coordination neighbors.

    Returns a dictionary:
      - {"mode": "isotropic", "vectors": []} for isolated ions (k = 0)
      - {"mode": "vectors", "vectors": [np.ndarray, ...]} for explicit unit vectors
      - {"mode": "cone", "axis": np.ndarray, "angle_deg": float} for rotational cones/rings
      - {"mode": "none", "vectors": []} when no lone-pair geometry is assigned
    """
    symbol = atoms[acc_idx].symbol
    if symbol not in NONMETALS or acc_idx not in G:
        return {"mode": "none", "vectors": []}

    nbr_ids = [
        n for n in G.neighbors(acc_idx)
        if G[acc_idx][n].get("bond_type") in ("covalent", "coordination")
    ]
    k = len(nbr_ids)

    if k == 0:
        return {"mode": "isotropic", "vectors": []}

    if k not in (1, 2, 3):
        return {"mode": "none", "vectors": []}

    vecs = np.array([_bond_vector(atoms, acc_idx, n) for n in nbr_ids], dtype=float)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    if np.any(norms < 1e-8):
        return {"mode": "none", "vectors": []}
    u = vecs / norms

    if k == 1:
        first_nbr = nbr_ids[0]
        sec_ids = [
            m for m in G.neighbors(first_nbr)
            if m != acc_idx and G[first_nbr][m].get("bond_type") in ("covalent", "coordination")
        ]
        sec_vecs = [_bond_vector(atoms, first_nbr, m) for m in sec_ids]
        return _lp_for_one_neighbor(symbol, u[0], sec_vecs)

    if k == 2:
        is_arom = _is_aromatic_atom(G, acc_idx)
        return _lp_for_two_neighbors(symbol, u[0], u[1], is_aromatic=is_arom)

    return _lp_for_three_neighbors(symbol, u)





def _lp_for_one_neighbor(symbol, u1, sec_vecs=None):
    """Lone-pair geometry for a terminal nonmetal (k = 1)."""
    outward = -u1

    if symbol in PNICTOGENS:
        # sp (1 LP): 180 deg from the bond
        return {"mode": "vectors", "vectors": [outward]}

    if symbol in CHALCOGENS:
        # sp2 (2 LP): 120 deg from the bond
        sp2_tilt_deg = ANGLE_LINEAR - ANGLE_TRIGONAL
        sec_vecs = sec_vecs or []
        m = len(sec_vecs)
        p_hat = None

        if m == 1:
            w = sec_vecs[0]
            w_perp = w - np.dot(w, u1) * u1
            w_norm = np.linalg.norm(w_perp)
            w_len = np.linalg.norm(w)
            if w_len > 1e-8 and w_norm / w_len > SIN_PLANAR_TOL:
                p_hat = w_perp / w_norm

        elif m == 2:
            p_hats = []
            for w in sec_vecs:
                w_perp = w - np.dot(w, u1) * u1
                w_norm = np.linalg.norm(w_perp)
                w_len = np.linalg.norm(w)
                if w_len > 1e-8 and w_norm / w_len > SIN_PLANAR_TOL:
                    p_hats.append(w_perp / w_norm)

            # Coplanar sp2 check: orthogonal projections must oppose each other within ANGLE_TOL_DEG
            if len(p_hats) == 2 and np.dot(p_hats[0], p_hats[1]) <= COS_LINEAR_TOL:
                p_sym = p_hats[0] - p_hats[1]
                p_hat = p_sym / np.linalg.norm(p_sym)

        if p_hat is not None:
            ang = np.radians(sp2_tilt_deg)
            lp1 = np.cos(ang) * outward + np.sin(ang) * p_hat
            lp2 = np.cos(ang) * outward - np.sin(ang) * p_hat
            return {"mode": "vectors", "vectors": [lp1, lp2]}

        return {"mode": "cone", "axis": outward, "angle_deg": sp2_tilt_deg}

    if symbol in HALOGENS:
        # sp3 (3 LP): 109 deg from the bond \ ~71 deg cone around outward
        return {"mode": "cone", "axis": outward, "angle_deg": ANGLE_LINEAR - ANGLE_TETRA}

    return {"mode": "none", "vectors": []}





def _lp_for_two_neighbors(symbol, u1, u2, is_aromatic=False):
    """Lone-pair geometry for a 2-coordinated nonmetal (k = 2)."""
    # Linear angle: equatorial ring (90 deg to axis)
    if np.dot(u1, u2) <= COS_LINEAR_TOL:
        axis = u1 - u2
        axis_norm = np.linalg.norm(axis)
        if axis_norm < 1e-8:
            return {"mode": "none", "vectors": []}
        return {"mode": "cone", "axis": axis / axis_norm, "angle_deg": ANGLE_LINEAR / 2.0}

    v_sum = u1 + u2
    s_norm = np.linalg.norm(v_sum)
    if s_norm < 1e-8:
        return {"mode": "none", "vectors": []}
    outward = -v_sum / s_norm

    # Pyridine-like pnictogens or aromatic chalcogens (furan, thiophene): 1 in-plane sp2 LP
    if symbol in PNICTOGENS or (symbol in CHALCOGENS and is_aromatic):
        return {"mode": "vectors", "vectors": [outward]}

    if symbol in CHALCOGENS or symbol in HALOGENS:
        # sp3 (2 LP): split by half the tetrahedral angle (~55 deg) out of the bond plane
        n_vec = np.cross(u1, u2)
        n_norm = np.linalg.norm(n_vec)
        if n_norm < 1e-8:
            return {"mode": "none", "vectors": []}

        n_hat = n_vec / n_norm
        ang = np.radians(ANGLE_TETRA / 2.0)
        lp1 = np.cos(ang) * outward + np.sin(ang) * n_hat
        lp2 = np.cos(ang) * outward - np.sin(ang) * n_hat
        return {"mode": "vectors", "vectors": [lp1, lp2]}

    return {"mode": "none", "vectors": []}





def _lp_for_three_neighbors(symbol, u):
    """Lone-pair geometry for a 3-coordinated nonmetal (k = 3)."""
    n_vec = np.cross(u[1] - u[0], u[2] - u[0])
    n_norm = np.linalg.norm(n_vec)
    if n_norm < 1e-8:
        return {"mode": "none", "vectors": []}
    n_hat = n_vec / n_norm

    # T-shaped hypervalent geometry: two axial ligands within ANGLE_TOL_DEG of 180 deg
    dots = [
        (np.dot(u[0], u[1]), 2),
        (np.dot(u[0], u[2]), 1),
        (np.dot(u[1], u[2]), 0),
    ]
    min_dot, eq_idx = min(dots, key=lambda x: x[0])
    if min_dot <= COS_LINEAR_TOL:
        outward = -u[eq_idx]
        if symbol in CHALCOGENS or symbol in HALOGENS:
            ang = np.radians(ANGLE_LINEAR - ANGLE_TRIGONAL)
            lp1 = np.cos(ang) * outward + np.sin(ang) * n_hat
            lp2 = np.cos(ang) * outward - np.sin(ang) * n_hat
            lp1 /= np.linalg.norm(lp1)
            lp2 /= np.linalg.norm(lp2)
            return {"mode": "vectors", "vectors": [lp1, lp2]}
        return {"mode": "vectors", "vectors": [outward]}

    # Planarity check via pyramid elevation angle
    is_planar = abs(np.dot(u[0], n_hat)) <= SIN_PLANAR_TOL
    if is_planar:
        if symbol in PNICTOGENS:
            # Planar sp2 pnictogen: no free directional LP
            return {"mode": "none", "vectors": []}
        return {"mode": "vectors", "vectors": [n_hat, -n_hat]}

    # Pyramidal center: 1 LP opposite to the sum of bond vectors
    v_sum = u.sum(axis=0)
    return {"mode": "vectors", "vectors": [-v_sum / np.linalg.norm(v_sum)]}


def lone_pair_deviation_angle(atoms, G, acc_idx, donor_idx=None, lp_info=None, target_vec=None):
    """
    Compute the deviation angle (in degrees, 0..180) between the acceptor->donor
    vector and the closest lone-pair direction on the acceptor atom.

    Returns 0.0 for isotropic ions (no penalty to confidence) and None when
    no lone-pair model applies.
    """
    if lp_info is None:
        lp_info = compute_lone_pair_vectors(atoms, G, acc_idx)

    mode = lp_info["mode"]
    if mode == "isotropic":
        return 0.0
    if mode == "none":
        return None

    if target_vec is not None:
        d_vec = np.asarray(target_vec, dtype=float)
    elif donor_idx is not None:
        d_vec = _bond_vector(atoms, acc_idx, donor_idx)
    else:
        return None


    d_norm = np.linalg.norm(d_vec)
    if d_norm < 1e-8:
        return None
    d_hat = d_vec / d_norm

    if mode == "vectors":
        max_cos = max(np.dot(d_hat, lp) for lp in lp_info["vectors"])
        return float(np.degrees(np.arccos(np.clip(max_cos, -1.0, 1.0))))

    if mode == "cone":
        cos_theta = np.clip(np.dot(d_hat, lp_info["axis"]), -1.0, 1.0)
        angle_to_axis = float(np.degrees(np.arccos(cos_theta)))
        return abs(angle_to_axis - lp_info["angle_deg"])

    return None