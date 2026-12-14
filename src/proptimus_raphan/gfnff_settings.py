"""GFN-FF settings shared by RAPHAN and the comparative runs.
Import this module before numpy, scipy and gfnff: it sets OMP_NUM_THREADS, which is read when they are loaded."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")  # must be set before libgfnff (OpenMP) is loaded
import numpy as np

# GFN-FF / optimisation settings (ALPB water as the former "xtb --alpb water")
SOLVENT = "water"
FMAX = 0.005  # eV/A; ASE fmax equivalent of xtb "--opt tight" was too loose for RAPHAN (premature convergence)


def charge_settings(atom_charges, residues):
    """GFN-FF charge settings for a (sub)structure from per-atom formal charges.
    Every residue is a charge group, which keeps the sum of formal charges of its atoms (as xtb with PDB input)."""
    atom_charges = np.asarray(atom_charges, dtype=float)
    return {"charge": int(round(atom_charges.sum())),
            "ref_charges": atom_charges,
            "charge_groups": np.asarray(residues)}
