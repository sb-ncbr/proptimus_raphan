"""Reading and writing of structures in PDB and mmCIF format. The format is given by the extension of the file."""
from pathlib import Path

from Bio.PDB import MMCIFIO, MMCIFParser, PDBIO, PDBParser
from Bio.PDB.MMCIF2Dict import MMCIF2Dict


STRUCTURE_FORMATS = {".pdb": "PDB", ".cif": "CIF", ".mmcif": "CIF"}  # supported extensions of structure files


def structure_format(structure_file):
    """Format of the structure file ("PDB" or "CIF") given by its extension."""
    try:
        return STRUCTURE_FORMATS[Path(structure_file).suffix.lower()]
    except KeyError:
        raise ValueError(f"Unsupported extension of structure file {structure_file}. "
                         f"Supported extensions are {', '.join(STRUCTURE_FORMATS)}.") from None


def read_structure(structure_file):
    parser = MMCIFParser(QUIET=True) if structure_format(structure_file) == "CIF" else PDBParser(QUIET=True)
    return parser.get_structure("structure", str(structure_file))


def structure_io(file_format):
    """Biopython writer of structures (PDBIO and MMCIFIO have the same interface)."""
    return MMCIFIO() if file_format == "CIF" else PDBIO()


def read_formal_charges(structure_file):
    """Formal charges of atoms of the first model as {(chain, residue number, insertion code, atom name): charge}.
    Atoms are identified as in Biopython, so the charges can be assigned to atoms of the loaded structure."""
    if structure_format(structure_file) == "CIF":
        return _read_formal_charges_from_cif(structure_file)
    return _read_formal_charges_from_pdb(structure_file)


def _read_formal_charges_from_pdb(pdb_file):
    # formal charges from columns 79-80 of the PDB file ("1+", "1-", "2+", ...)
    def parse_charge_field(field):
        field = field.strip()
        if not field:
            return 0
        if field[-1] in "+-" and field[:-1].isdigit():
            return int(field[:-1]) * (1 if field[-1] == "+" else -1)
        if field[0] in "+-" and field[1:].isdigit():
            return int(field[1:]) * (1 if field[0] == "+" else -1)
        raise ValueError(f"Unknown formal charge '{field}'.")

    charges_by_id = {}
    with open(pdb_file) as pdb:
        for line in pdb:
            if line.startswith("ENDMDL"):
                break
            if line.startswith(("ATOM  ", "HETATM")):
                key = (line[21], int(line[22:26]), line[26].strip(), line[12:16].strip())
                charges_by_id.setdefault(key, parse_charge_field(line[78:80] if len(line) > 78 else ""))
    return charges_by_id


def _read_formal_charges_from_cif(cif_file):
    # formal charges from the item _atom_site.pdbx_formal_charge of the mmCIF file ("1", "-1", "?", ...)
    # chains and residues are identified by the same items as in Biopython MMCIFParser (auth_asym_id, auth_seq_id)
    cif = MMCIF2Dict(str(cif_file))
    charges = cif.get("_atom_site.pdbx_formal_charge")
    if charges is None:
        return {}
    chains = cif["_atom_site.auth_asym_id"]
    residue_numbers = cif["_atom_site.auth_seq_id" if "_atom_site.auth_seq_id" in cif else "_atom_site.label_seq_id"]
    insertion_codes = cif["_atom_site.pdbx_PDB_ins_code"]
    atom_names = cif["_atom_site.label_atom_id"]
    models = cif.get("_atom_site.pdbx_PDB_model_num")
    charges_by_id = {}
    for i, charge in enumerate(charges):
        if models is not None and models[i] != models[0]:  # only the first model
            break
        if residue_numbers[i] == ".":  # atom skipped by Biopython
            continue
        try:
            charge = 0 if charge in ("?", ".") else int(charge)
        except ValueError:
            raise ValueError(f"Unknown formal charge '{charge}'.") from None
        key = (chains[i], int(residue_numbers[i]), insertion_codes[i].strip("?."), atom_names[i])
        charges_by_id.setdefault(key, charge)
    return charges_by_id
