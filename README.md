# PROPTIMUS RAPHAN

## Description

PROPTIMUS RAPHAN is a rapid alternative to fixed alpha-carbon optimisation. This approach divides a protein structure into overlapping substructures, allowing each to be optimised independently. As a result, the computation time is linear with respect to the size of the structure. Our approach can achieve results comparable to overall structure optimisation with fixed alpha carbons in significantly less time. PROPTIMUS RAPHAN employs an almost quantum-mechanically accurate force field, [GFN-FF](https://onlinelibrary.wiley.com/doi/10.1002/anie.202004239). This force field is generic, physics-based, and suitable for large molecular systems. Methodological details are described in the [article](https://www.biorxiv.org/content/10.1101/2025.11.24.690085v2.full).

## Getting Started
PROPTIMUS RAPHAN is a Python package installed with pip. It requires Python 3.9 or newer on Linux (x86_64 or aarch64) or macOS (Apple silicon). GFN-FF calculations are performed by the [gfnff](https://github.com/pprcht/gfnff) library through its [ASE](https://ase-lib.org) calculator; no external programs are needed.

**1. Clone GitHub repository:**

```
git clone https://github.com/sb-ncbr/proptimus_raphan
cd proptimus_raphan
```

**2. Create and activate a virtual environment** (recommended):

```
python3 -m venv venv
source venv/bin/activate
```

**3. Install PROPTIMUS RAPHAN with its dependencies:**

```
pip install .
```

After the installation, the `raphan` command is available in the activated virtual environment.

### Formal charges

Formal charges of atoms are read from columns 79-80 of the PDB file (e.g. `1+`, `1-`) or from the item `_atom_site.pdbx_formal_charge` of the mmCIF file (e.g. `1`, `-1`). Atoms without a charge are neutral. In GFN-FF calculations, every residue keeps the sum of formal charges of its atoms (the same treatment as in xtb with PDB input).

## Executing the calculation

### Required arguments

`--PDB_file STRUCTURE_FILE` or `--CIF_file STRUCTURE_FILE`          PDB or mmCIF file with structure, which should be optimised. Both arguments are equivalent; the format is given by the extension of the file: `.pdb` for PDB, `.cif` or `.mmcif` for mmCIF. Files with other extensions are not accepted. The optimised structure is saved in the format of the input file.

`--data_dir DATA_DIR`          Directory for saving results.

### Optional arguments

`--cpu CPU`                                       How many CPUs should be used for the calculation.

`--substructure_trajectories`                     The optimisation trajectory of each substructure in each iteration will be stored in <data_dir>/sub_<residue>/trajectory_<iteration>.xyz. Please note that the trajectories need a lot of disk space.

`--only_hydrogens`                                Only hydrogens will be optimised, all other atoms will be fixed. Only the first phase of the optimisation is performed, the final refinement is skipped.

`--fixed_alpha_carbons_optimisations`       To test the methodology. The original structure and the PROPTIMUS RAPHAN–optimised structure will be optimised with fixed alpha carbons. Short comparison will be stored in <data_dir>/comparison.json. Please note that optimisation with fixed alpha carbons is computationally expensive for larger protein structures.

### Example of executing the calculation:

```bash
raphan --PDB_file examples/P0DL07.pdb --data_dir P0DL07_test
```
For testing purposes, you can compare the optimised structure with the reference:

```bash
diff examples/P0DL07_optimised.pdb P0DL07_test/optimised_PDB/optimised.pdb
```
Please note that the resulting structures may vary slightly. This is due to numerical instabilities caused by running on different hardware.

The structure can also be in mmCIF format. In that case, the results are saved in mmCIF format too (`<data_dir>/optimised_CIF/optimised.cif`):

```bash
raphan --CIF_file examples/P0DL07.cif --data_dir P0DL07_cif_test
diff examples/P0DL07_optimised.cif P0DL07_cif_test/optimised_CIF/optimised.cif
```
The optimised mmCIF file contains only the `_atom_site` category (in the same way, the optimised PDB file contains only the records of atoms).

## Running the calculation in the Docker container

```bash
# Build Docker container
docker build -t local/proptimus .
# or download the image from the registry
docker pull cerit.io/ceitec-biodata-pub/proptimus-raphan:latest

# Create folder for the results
mkdir results

# Run the computation
docker run --rm --name proptimus \
  -v ./examples:/opt/proptimus/examples \
  -v ./results:/opt/proptimus/results \
  local/proptimus \
  raphan --PDB_file examples/P0DL07.pdb --data_dir results/P0DL07
```

## Reproduction of test results from the publication about PROPTIMUS RAPHAN

The comparison_scripts directory contains several Python scripts for reproducing the results from the publication. To run the scripts, you need to download and unzip the calculation.zip file from [supplementary files](https://onedata.e-infra.cz/ozw/onezone/i#/public/shares/baa17140ec395e18bd97e089d1c7b683ch7f7a).

## License

This project is licensed under the MIT License - see the [LICENSE](https://github.com/sb-ncbr/proptimus_raphan/blob/main/LICENSE) file for details.
