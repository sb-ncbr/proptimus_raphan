"""Comparative runs: whole-structure GFN-FF optimisation with fixed alpha carbons (GFN-FFca),
compared with PROPTIMUS RAPHAN. Used with the argument --fixed_alpha_carbons_optimisations."""
# gfnff_settings must be imported first (it sets OMP_NUM_THREADS before numpy, scipy and libgfnff are loaded)
from proptimus_raphan.gfnff_settings import SOLVENT, charge_settings
import json
from pathlib import Path
from time import time

import numpy as np
from proptimus_raphan.ancopt import l_ancopt
from ase import Atoms
from ase.constraints import FixAtoms
from Bio.PDB import PDBIO, PDBParser
from gfnff import GFNFF


def fixed_alpha_carbons_optimisation(input_pdb, output_pdb, formal_charges):
    """Whole structure optimised by GFN-FF (ASE) with fixed alpha carbons, by the port of the xtb L-ANC optimiser
    with the settings of "xtb --opt" (as the former xtb reference, which restrained the alpha carbons instead)."""
    structure = PDBParser(QUIET=True).get_structure("structure", input_pdb)
    atoms = list(structure.get_atoms())
    # alpha carbons of residues (not e.g. a calcium ion or a carbon named CA in a heteroresidue)
    alpha_carbons_indices = [i for i, atom in enumerate(atoms)
                             if atom.name == "CA" and atom.element == "C" and not atom.get_parent().id[0].startswith("H_")]
    residues = {residue.full_id: index for index, residue in enumerate(structure.get_residues())}
    ase_atoms = Atoms(symbols=[atom.element.capitalize() for atom in atoms],
                      positions=[atom.coord for atom in atoms])
    ase_atoms.set_constraint(FixAtoms(indices=alpha_carbons_indices))
    ase_atoms.calc = GFNFF(solvent=SOLVENT, **charge_settings(formal_charges, [residues[atom.get_parent().full_id] for atom in atoms]))
    t = time()
    converged, n_steps = l_ancopt(ase_atoms)
    calculation_time = time() - t
    with open(Path(output_pdb).parent / "gfnff_output.txt", "w") as log_file:
        log_file.write(f"atoms={len(atoms)} charge={sum(formal_charges)} steps={n_steps} converged={converged}\n")
    for atom, position in zip(atoms, ase_atoms.get_positions()):
        atom.coord = position.astype(np.float32)
    io = PDBIO()
    io.set_structure(structure)
    io.save(str(output_pdb))
    return calculation_time, converged, n_steps


def mean_absolute_deviation(pdb_file_1, pdb_file_2):
    """Mean distance of corresponding atoms. Alpha carbons are fixed in all optimisations, so no superposition is needed."""
    atoms_1 = PDBParser(QUIET=True).get_structure(id="structure", file=pdb_file_1).get_atoms()
    atoms_2 = PDBParser(QUIET=True).get_structure(id="structure", file=pdb_file_2).get_atoms()
    differences = [a1 - a2 for a1, a2 in zip(atoms_1, atoms_2)]
    return round(float(sum(differences) / len(differences)), 4)


def run_fixed_alpha_optimisations(raphan):
    print("Running fixed alpha carbons optimisation... ", end="", flush=True)

    ca_dir = raphan.data_dir / "fixed_alpha_carbons_optimisations"

    # optimise original structure
    (ca_dir / "original").mkdir(parents=True, exist_ok=True)
    GFNFFca_time, GFNFFca_converged, GFNFFca_steps = fixed_alpha_carbons_optimisation(input_pdb=raphan.data_dir / "input_PDB" / Path(raphan.PDB_file).name,
                                                                                            output_pdb=ca_dir / "original" / "optimised.pdb",
                                                                                            formal_charges=raphan.formal_charges)

    # optimise structure already optimised with raphan
    (ca_dir / "raphan").mkdir(parents=True, exist_ok=True)
    _, raphan_GFNFFca_converged, raphan_GFNFFca_steps = fixed_alpha_carbons_optimisation(input_pdb=raphan.data_dir / "optimised_PDB" / "optimised.pdb",
                                                                                               output_pdb=ca_dir / "raphan" / "optimised.pdb",
                                                                                               formal_charges=raphan.formal_charges)

    # write results
    results = {"PROPTIMUS RAPHANgfnff time": round(raphan.calculation_time, 4),
               "PROPTIMUS RAPHANgfnff iterations": raphan.iterations,
               "GFN-FFca time": round(GFNFFca_time, 4),
               "GFN-FFca converged / steps": [GFNFFca_converged, GFNFFca_steps],
               "PROPTIMUS RAPHANgfnff + GFN-FFca converged / steps": [raphan_GFNFFca_converged, raphan_GFNFFca_steps],
               "total formal charge": raphan.total_charge,
               "original / GFN-FFca MAD": mean_absolute_deviation(raphan.PDB_file, ca_dir / "original" / "optimised.pdb"),
               "PROPTIMUS RAPHANgfnff / GFN-FFca MAD": mean_absolute_deviation(raphan.data_dir / "optimised_PDB" / "optimised.pdb", ca_dir / "original" / "optimised.pdb"),
               "PROPTIMUS RAPHANgfnff / PROPTIMUS RAPHANgfnff + GFN-FFca MAD": mean_absolute_deviation(raphan.data_dir / "optimised_PDB" / "optimised.pdb", ca_dir / "raphan" / "optimised.pdb"),
               "GFN-FFca / PROPTIMUS RAPHANgfnff + GFN-FFca MAD": mean_absolute_deviation(ca_dir / "original" / "optimised.pdb", ca_dir / "raphan" / "optimised.pdb")}
    with open(raphan.data_dir / "comparison.json", 'w') as data_json:
        json.dump(results, data_json, indent=4)
    print("ok")
