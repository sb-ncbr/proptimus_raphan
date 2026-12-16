#!/usr/bin/env python3
# gfnff_settings must be imported first (it sets OMP_NUM_THREADS before numpy, scipy and libgfnff are loaded)
from proptimus_raphan.gfnff_settings import FMAX, SOLVENT, charge_settings
import argparse
import os
import shutil
import numpy as np
import tqdm
from ase import Atoms
from ase.constraints import FixAtoms
from Bio.PDB import NeighborSearch, Structure
from gfnff import GFNFF
from math import dist
import multiprocessing
from multiprocessing import RawArray
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import rdDetermineBonds
from rdkit.Geometry import Point3D
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from proptimus_raphan.ancopt import ancopt
from proptimus_raphan.comparison import run_fixed_alpha_optimisations
from proptimus_raphan.structure_files import STRUCTURE_FORMATS, read_formal_charges, read_structure, structure_format, structure_io
from time import time

CAP_LENGTH = {"C": 1.09, "N": 1.01, "O": 0.96, "S": 1.34}  # A, bond lengths of hydrogen caps
MAX_CYCLE_START = 10  # maximum number of optimisation steps of a substructure in the first iteration, +1 in every next iteration


def load_arguments():
    print("\nParsing arguments... ", end="", flush=True)
    parser = argparse.ArgumentParser()
    parser.add_argument('--PDB_file', '--CIF_file',
                        dest='structure_file',
                        type=str,
                        required=True,
                        help='PDB file (extension .pdb) or mmCIF file (extension .cif or .mmcif) with structure, which should be optimised. '
                             'The optimised structure is saved in the format of the input file.')
    parser.add_argument('--data_dir',
                        type=str,
                        required=True,
                        help='Directory for saving results.')
    parser.add_argument('--cpu',
                        type=int,
                        required=False,
                        default=1,
                        help='How many CPUs should be used for the calculation.')
    parser.add_argument('--fixed_alpha_carbons_optimisations',
                        action="store_true",
                        help='For testing the methodology. '
                             'The original structure and the PROPTIMUS RAPHANgfnff optimized structure will be optimized with fixed alpha carbons.'
                             'Short comparison will be stored in <data_dir>/comparison.json. '
                             'Please note that optimization with fixed alpha carbons is computationally expensive for larger protein structures.')
    parser.add_argument("--substructure_trajectories",
                        action="store_true",
                        help="The optimisation trajectory of each substructure in each iteration will be stored "
                             "in <data_dir>/sub_<residue>/trajectory_<iteration>.xyz. "
                             "Please note that the trajectories need a lot of disk space.")
    parser.add_argument("--only_hydrogens",
                        action="store_true",
                        help="Only hydrogens will be optimised, all other atoms will be fixed. "
                             "Only the first phase of the optimisation is performed, the final refinement is skipped.")

    args = parser.parse_args()
    if not os.path.isfile(args.structure_file):
        print(f"\nERROR! File {args.structure_file} does not exist!\n")
        exit()
    if Path(args.structure_file).suffix.lower() not in STRUCTURE_FORMATS:
        print(f"\nERROR! File {args.structure_file} has an unsupported extension! "
              f"Supported extensions are {', '.join(STRUCTURE_FORMATS)}.\n")
        exit()
    if os.path.exists(args.data_dir):
        exit(f"\nError! Directory with name {args.data_dir} exists. "
             f"Remove existed directory or change --data_dir argument.")
    print("ok")
    return args


class Substructure_data:
    def __init__(self,
                 data_dir,
                 residue_id,
                 optimised_residue_index,
                 region,
                 optimised_atoms,
                 final_optimised_atoms):
        self.data_dir = data_dir
        self.residue_id = residue_id
        self.optimised_residue_index = optimised_residue_index
        self.archive = []
        self.converged = False
        self.region = region  # indices of atoms within 30 A
        self.optimised_atoms = optimised_atoms  # indices of atoms optimised in phase "optimisation"
        self.final_optimised_atoms = final_optimised_atoms  # indices of atoms optimised in phase "final refinement"
        self.cost = len(region)  # size of the last substructure (load balancing)


def init_worker(coordinates_param, updated_coordinates_param, formal_charges_param, static_param, substructure_trajectories_param, only_hydrogens_param):
    global coordinates, updated_coordinates, formal_charges, static, substructure_trajectories, only_hydrogens
    coordinates = coordinates_param
    updated_coordinates = updated_coordinates_param
    formal_charges = formal_charges_param
    static = static_param
    substructure_trajectories = substructure_trajectories_param
    only_hydrogens = only_hydrogens_param


def build_static_data(structure):
    """Per-atom properties and the covalent bond graph of the whole structure (computed once).
    Bonds are perceived by RDKit from the distances of atoms, in the same way as RDKit does it by reading a PDB file.
    The RDKit molecule is built from the Biopython structure, so it does not depend on the format of the input file."""
    atoms = list(structure.get_atoms())
    mol = Chem.RWMol()
    conformer = Chem.Conformer(len(atoms))
    for index, atom in enumerate(atoms):
        residue = atom.get_parent()
        try:
            rdkit_atom = Chem.Atom(atom.element.capitalize())
        except RuntimeError:
            exit(f"\nERROR! Atom {atom.get_id()} of residue {residue.get_parent().id}:{residue.id[1]}:{residue.resname} has unknown element {atom.element}.\n")
        residue_info = Chem.AtomPDBResidueInfo()  # residues are needed to perceive bonds of waters, metals and hydrogens
        residue_info.SetResidueName(residue.resname)
        residue_info.SetResidueNumber(residue.id[1])
        residue_info.SetInsertionCode(residue.id[2])
        residue_info.SetChainId(residue.get_parent().id)
        rdkit_atom.SetMonomerInfo(residue_info)
        mol.AddAtom(rdkit_atom)
        conformer.SetAtomPosition(index, Point3D(*(round(float(coord), 3) for coord in atom.coord)))
    mol.AddConformer(conformer)
    rdDetermineBonds.DetermineConnectivity(mol)
    rows, cols = [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        rows += [i, j]
        cols += [j, i]
    graph = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(len(atoms), len(atoms)))
    element = np.array([atom.element for atom in atoms])
    resname = np.array([atom.get_parent().resname for atom in atoms])
    residues = {residue.full_id: index for index, residue in enumerate(structure.get_residues())}
    return {"element": element,
            "is_H": element == "H",
            "is_C": element == "C",
            "is_CA": np.array([atom.name == "CA" and atom.element == "C" and not atom.get_parent().id[0].startswith("H_") for atom in atoms]),
            "residue": np.array([residues[atom.get_parent().full_id] for atom in atoms]),
            "is_water": resname == "HOH",
            "is_water_O": (resname == "HOH") & (element == "O"),
            "indptr": graph.indptr,
            "indices": graph.indices}


def optimise_substructure(substructure_data,
                          iteration,
                          phase):
    X = np.frombuffer(coordinates, dtype=np.float64).reshape(-1, 3)
    # substructure of atoms in minimum radius around optimised atoms, extended through bonds up to maximum radius
    # so that only C-C bonds are broken
    region = substructure_data.region
    if phase == "optimisation":
        optimised_atoms = substructure_data.optimised_atoms
        flexible_radius = 4
        minimum_radius = 6
        maximum_radius = 12
    elif phase == "final refinement":
        optimised_atoms = substructure_data.final_optimised_atoms
        flexible_radius = 4
        minimum_radius = 8
        maximum_radius = 12

    # find effective neighbourhood
    kdtree = cKDTree(X[region])
    in_minimum_radius = np.zeros(len(X), dtype=bool)
    in_maximum_radius = np.zeros(len(X), dtype=bool)
    for hits in kdtree.query_ball_point(X[optimised_atoms], minimum_radius):
        in_minimum_radius[region[hits]] = True
    for hits in kdtree.query_ball_point(X[optimised_atoms], maximum_radius):
        in_maximum_radius[region[hits]] = True

    # create a substructure that will have only C-C bonds broken
    indptr, indices, is_C = static["indptr"], static["indices"], static["is_C"]
    neighbours = lambda a: indices[indptr[a]:indptr[a + 1]]
    in_substructure = in_minimum_radius.copy()
    atoms_with_broken_bonds = [a for a in np.nonzero(in_minimum_radius)[0]
                               if any(in_maximum_radius[b] and not in_minimum_radius[b] for b in neighbours(a))]
    head = 0
    while head < len(atoms_with_broken_bonds):
        a = atoms_with_broken_bonds[head]
        head += 1
        for b in neighbours(a):
            if not in_maximum_radius[b] or in_substructure[b]:
                continue
            if is_C[a] and is_C[b]:
                continue
            in_substructure[b] = True
            atoms_with_broken_bonds.append(b)
    substructure_indices = np.nonzero(in_substructure)[0]
    # coordinates rounded to 0.001 A as by writing to and reading from PDB or mmCIF file
    positions = np.array([float(f"{v:.3f}") for v in X[substructure_indices].ravel()], dtype=np.float32).astype(np.float64).reshape(-1, 3)

    # definitions of which atoms should be fixed during optimisation
    # optimised atoms move during optimisation and are written into the overall structure
    # flexible atoms move during optimisation and are not written into the overall structure
    # fixed atoms do not move during optimisation and are not written into the overall structure
    is_optimised = np.zeros(len(X), dtype=bool)
    is_optimised[optimised_atoms] = True
    is_optimised = is_optimised[substructure_indices]
    is_flexible = cKDTree(X[optimised_atoms]).query(positions)[0] < flexible_radius
    substructure_kdtree = None
    modes = np.empty(len(substructure_indices), dtype="<U11")
    for k, i in enumerate(substructure_indices):
        if static["is_CA"][i] or (only_hydrogens and not static["is_H"][i]):  # with --only_hydrogens only hydrogens move
            modes[k] = "fixed"
        elif static["is_water_O"][i]:
            if substructure_kdtree is None:
                substructure_kdtree = cKDTree(positions)
            near = substructure_indices[substructure_kdtree.query_ball_point(positions[k], 3.5)]
            modes[k] = "optimised" if is_optimised[k] and np.any(~static["is_water"][near]) else "fixed"
        elif is_optimised[k]:
            modes[k] = "optimised"
        elif is_flexible[k]:
            modes[k] = "flexible"
        else:
            modes[k] = "fixed"

    optimised_atoms_indices = np.nonzero(modes == "optimised")[0]
    fixed_atoms_indices = np.nonzero(modes == "fixed")[0]
    symbols = [static["element"][i].capitalize() for i in substructure_indices]
    atom_charges = [formal_charges[i] for i in substructure_indices]
    residues = static["residue"][substructure_indices]

    # hydrogen caps on every bond broken by the substructure border (almost always C-C)
    in_substructure = np.zeros(len(X), dtype=bool)
    in_substructure[substructure_indices] = True
    caps_positions, caps_parents = [], []
    for k, i in enumerate(substructure_indices):
        for j in static["indices"][static["indptr"][i]:static["indptr"][i + 1]]:
            if not in_substructure[j]:
                v = X[j] - X[i]
                caps_positions.append(positions[k] + CAP_LENGTH.get(symbols[k], 1.09) * v / np.linalg.norm(v))
                caps_parents.append(k)
    if caps_positions:
        caps_parents = np.array(caps_parents)
        caps_fixed = len(substructure_indices) + np.nonzero(modes[caps_parents] == "fixed")[0]  # caps of fixed atoms are fixed too
        fixed_atoms_indices = np.concatenate([fixed_atoms_indices, caps_fixed])
        symbols += ["H"] * len(caps_positions)
        positions = np.concatenate([positions, caps_positions])
        atom_charges += [0] * len(caps_positions)
        residues = np.concatenate([residues, residues[caps_parents]])

    # optimise substructure by GFN-FF (ASE) with ancopt; fixed atoms do not move
    max_cycle = MAX_CYCLE_START + iteration - 1
    ase_atoms = Atoms(symbols=symbols,
                      positions=positions)
    ase_atoms.set_constraint(FixAtoms(indices=fixed_atoms_indices))
    ase_atoms.calc = GFNFF(solvent=SOLVENT, **charge_settings(atom_charges, residues))
    try:
        trajectory = substructure_data.data_dir / f"trajectory_{iteration}.xyz" if substructure_trajectories else None
        optimisation_converged, n_steps = ancopt(ase_atoms, fmax=FMAX, steps=max_cycle, trajectory=trajectory)
    except Exception as error:
        with open(substructure_data.data_dir / f"gfnff_error_{iteration}.txt", "w") as error_file:
            error_file.write(repr(error))
        return None, None, None
    with open(substructure_data.data_dir / f"gfnff_output_{iteration}.txt", "w") as log_file:
        log_file.write(f"atoms={len(substructure_indices)} caps={len(caps_positions)} charge={sum(atom_charges)} "
                       f"steps={n_steps} max_cycle={max_cycle} converged={optimisation_converged}\n")
    optimised_positions = ase_atoms.get_positions()

    # write coordinates of optimised atoms
    optimised_coordinates = []
    for optimised_atom_index in optimised_atoms_indices:
        optimised_atom_coord = optimised_positions[optimised_atom_index].astype(np.float32)
        original_atom_index = substructure_indices[optimised_atom_index]
        updated_coordinates[original_atom_index * 3] = optimised_atom_coord[0]
        updated_coordinates[original_atom_index * 3 + 1] = optimised_atom_coord[1]
        updated_coordinates[original_atom_index * 3 + 2] = optimised_atom_coord[2]
        optimised_coordinates.append(optimised_atom_coord)
    substructure_data.cost = len(substructure_indices)

    # check raphan convergence
    raphan_converged = False
    if len(substructure_data.archive) > 1:
        max_diffs = []
        for x in range(1, 3):
            diffs = [dist(a, b) for a, b in zip([x for x in optimised_coordinates], substructure_data.archive[-x])]
            max_diffs.append(max(diffs))
        if any([x < 0.01 for x in max_diffs]):
            raphan_converged = True
    return optimised_coordinates, raphan_converged, substructure_data


class Raphan:
    def __init__(self,
                 data_dir: str,
                 structure_file: str,
                 cpu: int,
                 substructure_trajectories: bool = False,
                 only_hydrogens: bool = False):
        self.data_dir = Path(data_dir)
        self.structure_file = structure_file
        self.format = structure_format(structure_file)  # "PDB" or "CIF", the optimised structure is saved in the same format
        self.input_dir = self.data_dir / f"input_{self.format}"
        self.optimised_dir = self.data_dir / f"optimised_{self.format}"
        self.optimised_file = self.optimised_dir / f"optimised.{self.format.lower()}"
        self.cpu = cpu
        self.substructure_trajectories = substructure_trajectories
        self.only_hydrogens = only_hydrogens

    def optimise(self):
        self._load_molecule()

        coordinates = RawArray("d", [coord for atom in self.structure.get_atoms() for coord in atom.coord])
        updated_coordinates = RawArray("d", [coord for atom in self.structure.get_atoms() for coord in atom.coord])
        formal_charges = RawArray("i", self.formal_charges)
        static_data = build_static_data(self.structure)
        bar = tqdm.tqdm(total=100,
                        desc="Structure optimisation",
                        unit=" iteration")
        with multiprocessing.get_context("fork").Pool(processes=self.cpu,
                                                      initializer=init_worker,
                                                      initargs=(coordinates, updated_coordinates, formal_charges, static_data, self.substructure_trajectories, self.only_hydrogens)) as pool:
            # optimisation
            for iteration in range(1, 50):
                bar.update(1)
                nonconverged_substructures = sorted(((substructure, iteration, "optimisation") for substructure in self.substructures_data if not substructure.converged),
                                                    key=lambda task: -task[0].cost)  # largest first
                iteration_results = pool.starmap(optimise_substructure, nonconverged_substructures, chunksize=1)
                coordinates[:] = updated_coordinates[:]
                for optimised_coordinates, convergence, substructure_data in iteration_results:
                    if optimised_coordinates is None and convergence is None and substructure_data is None:  # optimisation failed
                        continue
                    self.substructures_data[substructure_data.optimised_residue_index].archive.append(optimised_coordinates)
                    self.substructures_data[substructure_data.optimised_residue_index].converged = convergence
                    self.substructures_data[substructure_data.optimised_residue_index].cost = substructure_data.cost
                for i, atom in enumerate(self.structure.get_atoms()):
                    atom.coord = coordinates[i*3:i*3+3]
                step = self.structure[0].copy()
                step.id = iteration+1
                step.serial_num = iteration+2
                self.trajectory.add(step)
                if all([substructure_data.converged for substructure_data in self.substructures_data]):
                    break

            # final refinement (skipped with --only_hydrogens)
            if self.only_hydrogens:
                bar.update(100 - iteration)
                bar.refresh()
            else:
                for substructure_data in self.substructures_data:
                    substructure_data.converged = False
                for iteration in range(iteration + 1, iteration + 51):
                    bar.update(1)
                    nonconverged_substructures = sorted(((substructure, iteration, "final refinement") for substructure in self.substructures_data if not substructure.converged),
                                                        key=lambda task: -task[0].cost)  # largest first
                    iteration_results = pool.starmap(optimise_substructure, nonconverged_substructures, chunksize=1)
                    coordinates[:] = updated_coordinates[:]
                    for optimised_coordinates, convergence, substructure_data in iteration_results:
                        if optimised_coordinates is None and convergence is None and substructure_data is None:  # optimisation failed
                            continue
                        self.substructures_data[substructure_data.optimised_residue_index].archive.append(optimised_coordinates)
                        self.substructures_data[substructure_data.optimised_residue_index].converged = convergence
                        self.substructures_data[substructure_data.optimised_residue_index].cost = substructure_data.cost
                    for i, atom in enumerate(self.structure.get_atoms()):
                        atom.coord = coordinates[i*3:i*3+3]
                    step = self.structure[0].copy()
                    step.id = iteration+1
                    step.serial_num = iteration+2
                    self.trajectory.add(step)
                    if all([substructure_data.converged for substructure_data in self.substructures_data]):
                        bar.update(100 - iteration)
                        bar.refresh()
                        break
            bar.close()
            self.iterations = iteration

        # control of unconverged residues
        self.unconverged_residues_ids = [substructure_data.residue_id for substructure_data in self.substructures_data if not substructure_data.converged]
        if self.unconverged_residues_ids:
            formatted_unconverged_residues = "; ".join(f"{res['chain_id']}:{res['residue_id']}:{res['residue_name']}" for res in self.unconverged_residues_ids)
            print(f"WARNING! OPTIMISATION FOR RESIDUE(S) {formatted_unconverged_residues} DID NOT CONVERGE!")

        print(f"Saving optimised structure to {self.optimised_file}... ", end="", flush=True)
        for atom in self.structure.get_atoms():
            atom.coord = coordinates[(atom.serial_number - 1) * 3:(atom.serial_number - 1) * 3 + 3]
        self.io.save(str(self.optimised_file))
        self.io.set_structure(self.trajectory)
        self.io.save(str(self.optimised_dir / f"trajectory.{self.format.lower()}"))
        print("ok")


    def _load_molecule(self):
        print(f"Loading of structure from {self.structure_file}... ", end="", flush=True)

        # creation of data directories
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.input_dir.mkdir(exist_ok=True)
        self.optimised_dir.mkdir(exist_ok=True)
        shutil.copy(self.structure_file, self.input_dir)

        # open the structure file by Biopython and save it back to repair errors (e.g. wrong serial numbers of atoms)
        try:
            structure = read_structure(self.structure_file)
            repaired_file = self.input_dir / f"{Path(self.structure_file).stem}_biopython.{self.format.lower()}"
            io = structure_io(self.format)
            io.set_structure(structure)
            io.save(str(repaired_file))

            # load structure
            structure = read_structure(repaired_file)[0]
        except (KeyError, ValueError):
            exit(f"\nERROR! {self.format} file {self.structure_file} does not contain any structure or file is corrupted.\n")
        io = structure_io(self.format)
        io.set_structure(structure)
        self.io = io
        self.structure = io.structure
        self.trajectory = Structure.Structure("MultiModel")
        start = self.structure[0].copy()
        start.id = 1
        start.serial_num = 2
        self.trajectory.add(start)

        # formal charges from the original file (columns 79-80 of PDB file, _atom_site.pdbx_formal_charge of mmCIF file)
        # stored as a list in the order of self.structure.get_atoms() (atoms matched by chain, residue and atom name)
        charges_by_id = read_formal_charges(self.structure_file)
        self.formal_charges = []
        for atom in self.structure.get_atoms():
            residue = atom.get_parent()
            key = (residue.get_parent().id, residue.id[1], residue.id[2].strip(), atom.get_id())
            self.formal_charges.append(charges_by_id.get(key, 0))
        self.total_charge = sum(self.formal_charges)

        # prepared substructures data for optimisation
        self.substructures_data = []
        kdtree = NeighborSearch(list(self.structure.get_atoms()))
        hydrogens = {atom.serial_number for atom in self.structure.get_atoms() if atom.element == "H"}
        for residue_index, residue in enumerate(self.structure.get_residues()):
            substructure_data_dir = self.data_dir / f"sub_{residue.get_parent().id}_{residue.id[1]}_{residue.resname}"
            substructure_data_dir.mkdir(exist_ok=True)
            atoms_in_30A = kdtree.search(center=residue.center_of_mass(geometric=True),
                                         radius=30, # radius of AMK (6A) + outer substructure radius (12A) + maximum shift of atom (10A) + extra (2A)
                                         level="A")

            optimised_atoms = set()
            if residue.id[0] == " ":  # standard residue
                for atom in residue:
                    if residue == list(residue.get_parent().get_residues())[0]:  # in first residue optimise also -NH3 function group
                        optimised_atoms.add(atom.serial_number)
                    else:
                        if atom.name not in ["N", "H"]:
                            optimised_atoms.add(atom.serial_number)
                for atom in ["N", "H"]:  # add atoms from following bonded residue to optimise whole peptide bond
                    try:
                        optimised_atoms.add(structure[residue.get_parent().id][residue.id[1] + 1][atom].serial_number)
                    except KeyError:  # because of last residue
                        break
            else:  # heteroresidue
                for atom in residue:
                    optimised_atoms.add(atom.serial_number)
            if self.only_hydrogens:
                optimised_atoms &= hydrogens
            self.substructures_data.append(Substructure_data(data_dir=substructure_data_dir,
                                                             residue_id={"chain_id": residue.get_parent().id,
                                                                         "residue_id": residue.id[1],
                                                                         "residue_name": residue.resname},
                                                             optimised_residue_index=residue_index,
                                                             region=np.array(sorted(atom.serial_number - 1 for atom in atoms_in_30A)),
                                                             optimised_atoms=np.array(sorted(serial_number - 1 for serial_number in optimised_atoms)),
                                                             final_optimised_atoms=np.array(sorted(atom.serial_number - 1 for atom in residue))))
            if not optimised_atoms:  # nothing to optimise (residue without hydrogens with --only_hydrogens)
                self.substructures_data[-1].converged = True
        print("ok")
        print(f"Total formal charge read from {self.format} file: {self.total_charge:+d} "
              f"({sum(1 for charge in self.formal_charges if charge)} charged atoms)")


def main():
    args = load_arguments()
    t = time()
    raphan = Raphan(args.data_dir, args.structure_file, args.cpu, args.substructure_trajectories, args.only_hydrogens)
    raphan.optimise()
    raphan.calculation_time = time() - t
    with open(raphan.data_dir / "time.txt", "w") as time_file:
        time_file.write(str(raphan.calculation_time))
    if args.fixed_alpha_carbons_optimisations:
        run_fixed_alpha_optimisations(raphan)
    print("")


if __name__ == '__main__':
    main()
