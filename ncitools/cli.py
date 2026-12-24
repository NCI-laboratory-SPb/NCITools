#!/usr/bin/env python3
"""
Command-line interface for NCITools.

Available subcommands
---------------------
- ``ncitools geom``     geometry-based NCI analysis from structure files
- ``ncitools topology`` topology-based NCI analysis from electron-density CUBE files
"""

from __future__ import annotations

import os
from ase.io import write
import click
from pathlib import Path

from ncitools.constants import BONDI, RADII, CHARRY_TKATCHENKO, BOHR_TO_ANGSTROM
from ncitools.utils import read_input, check_atomic_connectivity
from ncitools.geometry import (
    build_graph_with_covalent_pairs,
    find_carbonyl_interactions,
    find_intermetalls_contact,
    find_nci_bonds,
    find_nci_with_aromatic,
    check_spatial_clashes,
    output as geom_output,
)


# ---------------------------------------------------------------------- #
#  Human-readable labels for the report summary
# ---------------------------------------------------------------------- #

_INTERACTION_LABELS = {
    "HB":            "Hydrogen bonds",
    "XB":            "Halogen bonds",
    "ChB":           "Chalcogen bonds",
    "PnB":           "Pnictogen bonds",
    "TetB":          "Tetrel bonds",
    "stacking":      "π···π stacking",
    "H-pi":          "X–H···π",
    "X-pi":          "R-X···π",
    "n-pi":          "Lone pair···π",
    "ion-pi":        "Ion···π",
    "metallophilic": "Metallophilic",
    "carbonyl":      "Carbonyl n→π*",
}


# ---------------------------------------------------------------------- #
#  geom subcommand
# ---------------------------------------------------------------------- #

@click.command()
@click.argument("input_file", type=click.Path(exists=True, dir_okay=False))
@click.option(
    "-o", "--output", default=None,
    help="Output basename (without .nci). Defaults to the input file stem.",
)
@click.option(
    "--angle-tol-hb", default=110.0, show_default=True,
    help="Minimum D–X···A angle (degrees) for hydrogen bonds.",
)
@click.option(
    "--angle-tol", default=150.0, show_default=True,
    help="Minimum D–X···A angle (degrees) for  σ-hole bonds.",
)
@click.option(
    "--confidence", default=0.75, show_default=True,
    type=click.FloatRange(0.0, 1.0),
    help="Minimum confidence score to accept an interaction.",
)
@click.option(
    "--tolerance", default=0.2, show_default=True,
    help="Extra slack (Å) added to covalent radii for bond detection.",
)
@click.option(
    "--radii", default="bondi", show_default=True,
    type=click.Choice(["bondi", "charry-tkachenko"]),
    help="Van der Waals radii set used for contact detection.",
)
@click.option(
    "--skip", multiple=True,
    type=click.Choice(list(_INTERACTION_LABELS)),
    help="Interaction type(s) to skip (repeatable).",
)
@click.option(
    "--bohr", is_flag=True, default=False,
    help="Specifying coordinates units. In default, coordinates are assumed in angstroms.",
)
@click.option(
    "--clash", is_flag=True, default=False,
    help="Calling a function to search for intersecting or closely spaced bonds.",
)
@click.option(
    "--cell", type=str, default=None,
    help="Unit cell parameters given as a string: 'a b c' or 'a b c alpha beta gamma'."
)
@click.option(
    "--pbc", is_flag=True, default=False,
    help="Enable Periodic Boundary Conditions if a cell is provided."
)

def geom(input_file, output, angle_tol_hb, angle_tol, confidence,
         tolerance, radii, skip, bohr, clash, cell, pbc):
    """
    Detect non-covalent interactions from atomic coordinates only.

    INPUT_FILE must be a structure file readable by ASE
    (XYZ, PDB, CIF, …).  A human-readable report is written to
    ``<output>.nci``.
    """
    if output is None:
        output = Path(input_file).stem

    vdw_radii = BONDI if radii == "bondi" else CHARRY_TKATCHENKO

    atoms = read_input(input_file)
    click.echo(f"Loaded {len(atoms)} atoms from {input_file}")

    if bohr:
        atoms.positions *= BOHR_TO_ANGSTROM

    if cell is not None:
        try:
            cell_parameters = [float(x) for x in cell.split()]
            atoms.set_cell(cell_parameters)
            click.echo(f"Applied unit cell: {cell_parameters}")
        except ValueError:
            click.echo("Error: --cell must contain 3 or 6 numbers separated by spaces.")
            return

    if pbc or cell is not None:
        if atoms.get_cell().volume == 0:
            click.echo("Error: cannot enable PBC without a defined unit cell. Use --cell.")
            return
        atoms.set_pbc([True, True, True])
        click.echo(f"Periodic Boundary Conditions are enabled.")

    # ------------------------------------------------------------------ #
    # Covalent graph
    # ------------------------------------------------------------------ #
    G = build_graph_with_covalent_pairs(
        atoms,
        radii=RADII,
        tolerance=tolerance,
    )

    click.echo(f"  covalent bonds: {_count_edges(G, 'covalent')}")
    click.echo(f"  aromatic rings: {_count_aromatic_rings(G)}")
    click.echo()

    # ------------------------------------------------------------------ #
    # Non-covalent interactions
    # ------------------------------------------------------------------ #
    skipped = set(skip)

    if "HB" not in skipped:
        G = find_nci_bonds(
            atoms, G, ["H"], angle_tol_hb, "HB",
            desc="Searching for hydrogen bonds",
            radii=vdw_radii,
            confidence_threshold=confidence,
        )

    if "XB" not in skipped:
        G = find_nci_bonds(
            atoms, G, ["Cl", "Br", "I"], angle_tol, "XB",
            desc="Searching for halogen bonds",
            radii=vdw_radii,
            confidence_threshold=confidence,
        )

    if "ChB" not in skipped:
        G = find_nci_bonds(
            atoms, G, ["S", "Se", "Te"], angle_tol, "ChB",
            desc="Searching for chalcogen bonds",
            radii=vdw_radii,
            confidence_threshold=confidence,
        )

    if "PnB" not in skipped:
        G = find_nci_bonds(
            atoms, G, ["P", "As", "Sb", "Bi"], angle_tol, "PnB",
            desc="Searching for pnictogen bonds",
            radii=vdw_radii,
            confidence_threshold=confidence,
        )

    if "TetB" not in skipped:
        G = find_nci_bonds(
            atoms, G, ["Si", "Ge", "Sn", "Pb"], angle_tol, "TetB",
            desc="Searching for tetrel bonds",
            radii=vdw_radii,
            confidence_threshold=confidence,
        )

    aromatic_family = {"stacking", "H-pi", "X-pi", "n-pi", "ion-pi"}
    if not aromatic_family.issubset(skipped):
        G = find_nci_with_aromatic(
            atoms, G,
            radii=vdw_radii,
            confidence_threshold=confidence,
        )

    if "carbonyl" not in skipped:
        G = find_carbonyl_interactions(
            atoms, G,
            confidence_threshold=confidence,
        )

    if "metallophilic" not in skipped:
        G = find_intermetalls_contact(
            atoms, G,
            confidence_threshold=confidence,
        )

    # ------------------------------------------------------------------ #
    # Warning detection
    # ------------------------------------------------------------------ #
    disorder_warnings = atoms.info.get("disorder_warnings", [])
    if disorder_warnings:
        click.echo(click.style(
            "\n[!] Your CIF structure contains fractional occupancy / disorder:",
            fg="yellow",
        ))
        click.echo(
            "The disorder handling report is written in "
            f"the file {output}_warnings.nci"
        )
        click.echo()

    atom_connectivity_warnings = check_atomic_connectivity(atoms, G)
    if atom_connectivity_warnings:
        click.echo(click.style("\n[!] Your structure has several "
                               "atoms with an unusual number of neighbours:",
                               fg="red"))
        click.echo("The atomic connectivity warnings report is written in "
                       f"the file {output}_warnings.nci")
        click.echo()


    spatial_warnings=[]
    if clash:
        spatial_warnings = check_spatial_clashes(
            atoms, G, clash_threshold = 1.0
        )
        if spatial_warnings:
            click.echo(click.style("\n[!] Your structure has several "
                                    "close spatial or intersecting bonds:",
                                    fg="yellow"))
            click.echo(f"The spatial proximity warning report is written in "
                       f"the file {output}_warnings.nci")
            click.echo()

    # ---------------------------------------------------------------------- #
    # Saves the final .cif file in P1 structure that was analyzed by NCITools
    # if there were disorders groups in the structure.
    # ---------------------------------------------------------------------- #
    if Path(input_file).suffix.lower() == ".cif" and disorder_warnings:
        p1_path = f"{output}_p1.cif"
        write(p1_path, atoms)
        click.echo(f"Saved analyzed P1 structure to {p1_path}")

    # ------------------------------------------------------------------ #
    # Terminal summary and report
    # ------------------------------------------------------------------ #
    _print_summary(G)

    ext = os.path.splitext(input_file)[1]
    geom_output(G, filename=output, ext=ext,
                connect_warnings=atom_connectivity_warnings,
                spatial_warnings=spatial_warnings,
                disorder_warnings=disorder_warnings)
    click.echo(f"Report written to {output}.nci!\n\n Buy developer a coffee")


# ---------------------------------------------------------------------- #
#  topology subcommand
# ---------------------------------------------------------------------- #

_TOPOLOGY_INTERACTION_TYPES = [
    "HB", "XB", "ChB", "PnB", "TetB",
    "stacking", "H-pi", "n-pi", "X-pi", "ion-pi",
    "metallophilic", "carbonyl", "dihydrogen", "unrecognised",
]


@click.command()
@click.argument("input_file", type=click.Path(exists=True, dir_okay=False))
@click.option(
    "-o", "--output", default=None,
    help="Output basename (without .nci). Defaults to input file stem.",
)
@click.option(
    "--cube-units", default="auto",
    type=click.Choice(["auto", "bohr", "angstrom"]),
    show_default=True,
    help="Units used in the CUBE file.",
)
@click.option(
    "--nproc", default=4, show_default=True, type=int,
    help="Number of parallel workers for the BCP search.",
)
@click.option(
    "--bcp-search-radius", default=5.0, show_default=True, type=float,
    help="Atom-pair search radius for BCP search (Å).",
)
@click.option("--grad-tol", default=1.0e-6, show_default=True, type=float)
@click.option("--max-iter", default=60, show_default=True, type=int)
@click.option("--eig-tol", default=1.0e-8, show_default=True, type=float)
@click.option(
    "--min-bcp-angle", default=140.0, show_default=True, type=float,
    help="Minimum A–BCP–B angle (°) to accept a BCP.",
)
@click.option("--projection-margin", default=0.20, show_default=True, type=float)
@click.option("--max-line-fraction", default=0.35, show_default=True, type=float)
@click.option(
    "--min-alignment", default=0.9, show_default=True,
    type=click.FloatRange(0.0, 1.0),
    help="Minimum |cos| between the A–B direction and the positive "
         "Hessian eigenvector (hard gate). Use 0 to disable it.",
)
@click.option(
    "--rho-covalent-threshold", default=0.089,
    show_default=True, type=float,
    help="ρ threshold for covalent-like BCPs (a.u.).",
)
@click.option(
    "--require-negative-laplacian", is_flag=True, default=False,
    help="Require ∇²ρ < 0 to call a BCP covalent-like.",
)
@click.option(
    "--tolerance", default=0.2, show_default=True, type=float,
    help="Extra slack (Å) for covalent bond detection and "
         "covalent-like BCP screening.",
)
@click.option(
    "--confidence", default=0.2, show_default=True,
    type=click.FloatRange(0.0, 1.0),
    help="Minimum confidence score to accept an interaction.",
)
@click.option(
    "--skip", multiple=True, type=click.Choice(_TOPOLOGY_INTERACTION_TYPES),
    help="Interaction type(s) to skip (repeatable).",
)
def topology(
    input_file,
    output,
    cube_units,
    nproc,
    bcp_search_radius,
    grad_tol,
    max_iter,
    eig_tol,
    min_bcp_angle,
    projection_margin,
    max_line_fraction,
    min_alignment,
    rho_covalent_threshold,
    require_negative_laplacian,
    tolerance,
    confidence,
    skip,
):
    """
    Topological analysis of electron density from a CUBE file.

    The pipeline is:

        1. read CUBE and build a B-spline density model;
        2. locate (3,-1) BCPs and split them into covalent / NCI;
        3. build the covalent graph via geometry.build_graph_with_covalent_pairs;
        4. classify NCI BCPs with the detectors in ``topology.detectors``;
        5. write an .nci report.

    INPUT_FILE must be a Gaussian-style CUBE file.
    """
    # Lazy imports: keep `ncitools geom` startup light.
    import networkx as nx
    from ase import Atoms as AseAtoms

    from ncitools.utils import get_symbol
    from ncitools.topology import (
        BSplineAIM,
        find_bcps_parallel,
        find_nci,
        read_cube,
        find_nci_with_aromatic,
        find_sigma_hole_interactions,
        find_carbonyl_interactions,
        find_metallophilic_interactions,
        find_dihydrogen_interactions,
        find_unclassified_interactions,
        prepare_graph_for_nci,
        output as topology_output,
    )

    click.echo("=" * 70)
    click.echo("NCI TOPOLOGICAL ANALYSIS")
    click.echo("=" * 70)

    click.echo(f"\nReading electron density: {input_file}")
    cube = read_cube(input_file, cube_units=cube_units)
    click.echo(f"Detected coordinate units: {cube.coordinate_units}")
    click.echo(f"Grid shape: {cube.shape}")
    click.echo(f"Number of atoms: {len(cube.atoms)}")
    click.echo("Internal coordinate system: Bohr")

    click.echo("\nBuilding B-spline interpolator...")
    interp = BSplineAIM.from_density(cube.density, cube.origin, cube.axes)

    click.echo("\nSearching for (3,-1) critical points...")
    bcps = find_bcps_parallel(
        interp, cube.atoms,
        bcp_search_radius=bcp_search_radius,
        nproc=nproc,
        grad_tol=grad_tol,
        max_iter=max_iter,
        eig_tol=eig_tol,
        min_bcp_angle=min_bcp_angle,
        projection_margin=projection_margin,
        max_line_fraction=max_line_fraction,
        min_alignment=min_alignment,
    )
    click.echo(f"Unique (3,-1) BCPs found: {len(bcps)}")

    bcps_nci, bcps_covalent = find_nci(
        bcps, cube.atoms,
        rho_threshold=rho_covalent_threshold,
        tolerance=tolerance,
        require_negative_laplacian=require_negative_laplacian,
        filter_artifacts=True,
    )
    click.echo(f"Covalent-like BCPs: {len(bcps_covalent)}")
    click.echo(f"NCI BCPs (after filtering): {len(bcps_nci)}")

    # ------------------------------------------------------------------ #
    # Covalent graph — built by geometry.graph_builder
    # ------------------------------------------------------------------ #
    click.echo("\nBuilding covalent graph (geometry.graph_builder)...")

    symbols = [get_symbol(z) for z, _ in cube.atoms]
    positions_angstrom = [
        pos * BOHR_TO_ANGSTROM for _, pos in cube.atoms
    ]
    ase_atoms = AseAtoms(symbols=symbols, positions=positions_angstrom)

    G = build_graph_with_covalent_pairs(
        ase_atoms,
        radii=RADII,
        tolerance=tolerance,
    )

    # geometry works in Angstrom -> convert to Bohr, enrich rings.
    prepare_graph_for_nci(G, cube.atoms)

    click.echo(f"  atoms:          {sum(1 for _, d in G.nodes(data=True) if d.get('node_type') == 'atom')}")
    click.echo(f"  aromatic rings: {_count_aromatic_rings(G)}")
    click.echo(f"  covalent bonds: {_count_edges(G, 'covalent')}")
    click.echo()

    # ------------------------------------------------------------------ #
    # NCI detectors
    # ------------------------------------------------------------------ #
    skipped = set(skip)

    aromatic_families = {"stacking", "H-pi", "n-pi", "X-pi", "ion-pi"}
    if not aromatic_families.issubset(skipped):
        G = find_nci_with_aromatic(
            bcps_nci, G, cube.atoms, skipped=frozenset(skipped),
            confidence_threshold=confidence,
        )

    sigma_hole_families = {"HB", "XB", "ChB", "PnB", "TetB"}
    if not sigma_hole_families.issubset(skipped):
        G = find_sigma_hole_interactions(
            bcps_nci, G, cube.atoms, skipped=frozenset(skipped),
            confidence_threshold=confidence,
        )

    if "carbonyl" not in skipped:
        G = find_carbonyl_interactions(
            bcps_nci, G, cube.atoms, confidence_threshold=confidence,
        )

    if "metallophilic" not in skipped:
        G = find_metallophilic_interactions(
            bcps_nci, G, cube.atoms, confidence_threshold=confidence,
        )

    if "dihydrogen" not in skipped:
        G = find_dihydrogen_interactions(
            bcps_nci, G, cube.atoms, confidence_threshold=confidence,
        )

    if "unrecognised" not in skipped:
        G = find_unclassified_interactions(bcps_nci, G, cube.atoms)

    # ------------------------------------------------------------------ #
    # Output
    # ------------------------------------------------------------------ #
    _print_topology_summary(G)

    if output is None:
        output = os.path.splitext(input_file)[0]
    input_ext = os.path.splitext(input_file)[1]

    click.echo(f"Writing results to: {output}.nci")
    topology_output(
        G, filename=output, ext=input_ext, input_file=input_file,
    )

    click.echo("\nAnalysis completed.")


# ---------------------------------------------------------------------- #
#  Helpers
# ---------------------------------------------------------------------- #


def _count_edges(G, bond_type: str) -> int:
    """Number of edges of a given ``bond_type``."""
    return sum(
        1 for _, _, data in G.edges(data=True)
        if data.get("bond_type") == bond_type
    )


def _count_aromatic_rings(G) -> int:
    """Number of aromatic-centre nodes in the graph."""
    return sum(
        1 for _, data in G.nodes(data=True)
        if data.get("node_type") == "aromatic_center"
        and data.get("aromatic", False)
    )


def _print_summary(G) -> None:
    """Print a short per-family count of detected interactions."""
    click.echo("Detected interactions:")
    any_found = False

    for btype, label in _INTERACTION_LABELS.items():
        count = _count_edges(G, btype)
        if count:
            click.echo(f"  {label:<22s} {count}")
            any_found = True

    if not any_found:
        click.echo("  (none)")

    click.echo()


def _print_topology_summary(G) -> None:
    """Print a short per-family count of detected topology interactions."""
    click.echo("Detected interactions:")
    any_found = False
    for bond_type in _TOPOLOGY_INTERACTION_TYPES:
        count = _count_edges(G, bond_type)
        if count:
            click.echo(f"  {bond_type:<14s} {count}")
            any_found = True
    if not any_found:
        click.echo("  (none)")
    click.echo()


# ---------------------------------------------------------------------- #
#  Entry point
# ---------------------------------------------------------------------- #

@click.group()
@click.version_option(version="0.2.0", prog_name="ncitools")
def cli():
    """
    NCITools - analysis of non-covalent interactions.

    Use ``ncitools geom`` for geometry-based analysis or
    ``ncitools topology`` for electron-density topology analysis.
    """
    pass


cli.add_command(geom)
cli.add_command(topology)


if __name__ == "__main__":
    cli()