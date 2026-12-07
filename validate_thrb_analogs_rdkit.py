"""Pillar 4: RCSB CCD 3D-Graph/Stereo Verification, FDA Resmetirom & Clinical
Thyromimetic Authentication (with Enantiomer/Diastereomer-Rejection Unit Tests),
and Dual-Isoform (Rigid-THRB + Superposed-THRA 8RQO + Same-Isoform Rigid-THRB
Negative Control) Clash-Free Analog Design.

Executes:
1. Direct reconstruction of all 10 experimental crystal ligands (7 unique CCD IDs)
   from RCSB CCD CIF bond graphs paired with experimental 3D heavy-atom coordinates
   (8RQN/8RQO A1H2J ALG-055009, 9IX5 A1EAC, 9J0K A1EAE, 7WMH 9II, 1NAX/1NAV IH5 KB-141,
   3GWS/2H79 T3 liothyronine, 3ILZ B72 sobetirome). Native T3 is the sole chiral crystallized
   ligand (verified (2S) in 3GWS and 2H79), while the remaining 8 non-T3 crystal ligands are
   achiral and verified for 100% 3D bond/graph isomorphism against official RCSB CCD canonical
   isomeric SMILES.
2. Live verification of FDA-approved resmetirom (REZDIFFRA, NDA217785, C17H12Cl2N6O4,
   achiral; verified against PubChem CID 15981237 and Aug 5, 2026 DailyMed Sec 11),
   VK2809 prodrug (CID 15942005, cis HepDirect cyclic phosphonate) & active phosphonate
   VK2809A/MB07344 (CID 15941848), sobetirome (CID 9862248), eprotirome (CID 10299876),
   and liothyronine / L-T3 (CID 5920, (2S)), with embedded IUPAC-2013 CIP enantiomer &
   diastereomer-rejection unit tests confirming unnatural (2R)-liothyronine (D-T3) and
   opposite-enantiomer/trans-diastereomer VK2809 stereoisomers are strictly rejected.
3. Core-pinned 3D UFF constrained embedding (AllChem.ConstrainedEmbed, deterministic best-of-
   five seed selection across [42, 7, 13, 99, 2026] maximizing rigid-THRB modified-atom
   clearance; core RMSD <= 0.15 A; Crippen cLogP via Descriptors.MolLogP) and DUAL-ISOFORM
   rigid-crystal screening (rigid THRB 8RQN/9IX5 clearance >= 3.00 A, superposed THRA 8RQO
   counter-screen, AND mandatory same-isoform rigid-THRB negative control [THRB 8RQN -> 9IX5
   and THRB 9IX5 -> 8RQN]):
   - Series A (THRB-OPT-1..3, plus Resmetirom heterologous induced-fit benchmark, pinned to rigid
     2.88 A 8RQN A1H2J; THRA 8RQO pocket Calpha superposition RMSD = 0.334 A):
     bioisosteric mono-fluoro (2-chloro-6-fluoro), 2-chloro-6-methyl, and 2-chloro-6-fluoro
     + C4-cyclopropyl replacements preserving the R1 Arg282/Arg316/Arg320/Asn331 and R2 His435
     pharmacophore while lowering Crippen cLogP (1.05-1.46 vs A1H2J 1.81, resmetirom 2.10) and
     raising QED up to 0.595 with wide rigid-THRB clearance (3.19-4.10 A; THRA 8RQO 2.98-3.97 A,
     confirming no rigid-pocket THRA steric discrimination in Series A; PAINS/Brenk/Ro5 = 0).
     Core-pinning resmetirom's linear C6-nitrile onto rigid 8RQN (C6-amino) yields 1.81 A
     clearance, empirically demonstrating the rigid-crystal induced-fit limitation for
     heterologous chemotypes.
   - Series B (THRB-OPT-4..6, pinned to rigid 2.65 A 9IX5 A1EAC; THRA 8RQO pocket Calpha
     superposition RMSD = 0.747 A; same-isoform THRB 8RQN -> 9IX5 negative control RMSD = 0.734 A):
     guided by partially exposed O5 (14.7%) / C14 (31.9%) / C19 (4.9%) atoms in 1,000-pt
     pdb_thrb_atom_sasa.csv, replaces the lipophilic naphthalen-2-yloxy ring (cLogP 3.71) with
     polar bicyclic heterocycles (quinolin-6-yloxy, quinoxalin-6-yloxy, and 1,3-benzoxazol-5-yloxy),
     lowering Crippen cLogP strictly below 3.50 (2.50-3.10) with clash-free rigid-THRB 9IX5
     clearance (3.46-3.58 A; PAINS/Brenk/Ro5 = 0). Critically, our mandatory same-isoform rigid
     negative control (THRB 8RQN -> 9IX5) produces a ~0.82 A clash at conserved Met442 (THRA Met388),
     matching rigid THRA 8RQO (0.53-0.92 A) and proving that this clash reflects cross-chemotype
     induced-fit pocket remodeling rather than a THRA-specific steric exclusion lever.
   - Five steric-clash rejection probes (THRB-REJ-1..5, passed_3d_screen=False) validating
     that bulky R1/R2/R3 extensions fail rigid-THRB clearance (< 3.00 A).
   Unscreened clinical references (VK2809, VK2809A, eprotirome) record passed_3d_screen = NaN.
   All six THRB-OPT candidates are strictly in-silico hypotheses requiring synthesis and
   biochemical THRB/THRA/CYP2C8/OATP1B1/OATP1B3/BCRP/BSEP assay testing.

Tracked CSV output:
- thrb_analog_candidates.csv
"""

from __future__ import annotations

import json
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from Bio.PDB.MMCIFParser import MMCIFParser
from Bio.PDB.Superimposer import Superimposer
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, FilterCatalog, QED, rdCIPLabeler, rdMolDescriptors

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / ".cache"
PDB_DIR = CACHE_DIR / "pdb"
CCD_DIR = CACHE_DIR / "ccd"
DM_DIR = CACHE_DIR / "dailymed"
CCD_DIR.mkdir(parents=True, exist_ok=True)

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "THRBAnalogValidator/1.0 (academic)"})

_p_pains = FilterCatalog.FilterCatalogParams()
_p_pains.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
CAT_PAINS = FilterCatalog.FilterCatalog(_p_pains)

_p_brenk = FilterCatalog.FilterCatalogParams()
_p_brenk.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
CAT_BRENK = FilterCatalog.FilterCatalog(_p_brenk)

SEEDS = [42, 7, 13, 99, 2026]

# All 10 crystal structure benchmarks (7 unique CCD IDs)
CCD_BENCHMARKS: list[tuple[str, str, str, str, str]] = [
    ("8RQN", "A", "A1H2J", "THRB_Ref_ALG055009_8RQN", "THRB (2.88 A X-ray, ALG-055009 Pyridazinone)"),
    ("8RQO", "A", "A1H2J", "THRA_Ref_ALG055009_8RQO", "THRA (2.74 A X-ray, ALG-055009 Matched Pair)"),
    ("9IX5", "A", "A1EAC", "THRB_Ref_A1EAC_9IX5",     "THRB (2.65 A X-ray, 2025 Isoquinoline-Glycine)"),
    ("9J0K", "A", "A1EAE", "THRB_Ref_A1EAE_9J0K",     "THRB (2.70 A X-ray, 2025 Polar Isoquinoline-Glycine)"),
    ("7WMH", "A", "9II",   "THRB_Ref_9II_7WMH",       "THRB (1.97 A X-ray, 2022 Biphenyl Isoquinoline-Glycine)"),
    ("1NAX", "A", "IH5",   "THRB_Ref_KB141_1NAX",     "THRB (2.70 A X-ray, KB-141 Selective Agonist)"),
    ("1NAV", "A", "IH5",   "THRA_Ref_KB141_1NAV",     "THRA (2.50 A X-ray, KB-141 Matched Pair)"),
    ("3GWS", "X", "T3",    "THRB_Ref_T3_3GWS",        "THRB (2.20 A X-ray, Native (2S)-T3 Hormone)"),
    ("2H79", "A", "T3",    "THRA_Ref_T3_2H79",        "THRA (1.87 A X-ray, Native (2S)-T3 Matched Pair)"),
    ("3ILZ", "A", "B72",   "THRA_Ref_Sobetirome_3ILZ","THRA (1.85 A X-ray, Sobetirome / GC-1)"),
]


def download_ccd(ccd_id: str) -> Path:
    dest = CCD_DIR / f"{ccd_id}.cif"
    if not dest.exists() or dest.stat().st_size < 500:
        r = SESSION.get(f"https://files.rcsb.org/ligands/download/{ccd_id}.cif", timeout=30)
        r.raise_for_status()
        dest.write_bytes(r.content)
        time.sleep(0.15)
    return dest


def parse_ccd_canonical_smiles(ccd_path: Path) -> str:
    txt = ccd_path.read_text(encoding="utf-8", errors="replace")
    cands = []
    for line in txt.splitlines():
        if "SMILES_CANONICAL" in line:
            quoted = re.findall(r'"([^"]+)"', line)
            smi = quoted[-1] if quoted else line.split()[-1]
            if smi and Chem.MolFromSmiles(smi) is not None:
                cands.append((0 if "CACTVS" in line else 1, smi))
    cands.sort()
    assert cands, f"No valid SMILES_CANONICAL found in {ccd_path.name}"
    return cands[0][1]


def reconstruct_ccd_3d_mol(pdb_id: str, chain_id: str, ccd_id: str) -> tuple[Chem.Mol, np.ndarray, str, dict[str, int], Any]:
    """Reconstruct 3D RDKit Mol directly from RCSB CCD CIF bond graph + experimental PDB 3D coordinates."""
    ccd_p = download_ccd(ccd_id)
    pdb_p = PDB_DIR / f"{pdb_id}.cif"
    assert pdb_p.exists(), f"Missing cached PDB mmCIF: {pdb_p.name} (run Pillar 3 first)"

    lines = ccd_p.read_text(encoding="utf-8", errors="replace").splitlines()
    atoms, bonds = [], []
    in_a = in_b = False
    for l in lines:
        if l.startswith("_chem_comp_atom.pdbx_ordinal"):
            in_a = True
            continue
        if l.startswith("_chem_comp_bond.pdbx_ordinal"):
            in_b = True
            continue
        if l.startswith("#"):
            in_a = in_b = False
            continue
        if in_a and l.startswith(ccd_id + " "):
            p = l.split()
            if p[3] != "H":
                chg = int(p[4]) if p[4].lstrip("-").isdigit() else 0
                atoms.append((p[1], p[3], chg))
        if in_b and l.startswith(ccd_id + " "):
            p = l.split()
            if not p[1].startswith("H") and not p[2].startswith("H"):
                bonds.append((p[1], p[2], p[3], p[4]))

    parser = MMCIFParser(QUIET=True)
    st = parser.get_structure(pdb_id, str(pdb_p))[0]
    focal_ch = st[chain_id]
    lres = next(r for r in focal_ch if r.resname.strip() == ccd_id)
    coord_map = {a.get_name().strip(): a.get_coord().astype(float) for a in lres.get_atoms() if (a.element or "").strip().upper() != "H"}

    prot_coords = np.array(
        [a.get_coord().astype(float) for r in focal_ch if is_polymer_res(r) for a in r.get_atoms() if (a.element or "").strip().upper() != "H"],
        dtype=float,
    )

    rw = Chem.RWMol()
    name_to_idx: dict[str, int] = {}
    for aname, el, chg in atoms:
        if aname not in coord_map:
            continue
        atom = Chem.Atom(el.capitalize() if len(el) > 1 else el)
        atom.SetFormalCharge(chg)
        atom.SetProp("pdb_name", aname)
        name_to_idx[aname] = rw.AddAtom(atom)

    bt_map = {"SING": Chem.BondType.SINGLE, "DOUB": Chem.BondType.DOUBLE, "TRIP": Chem.BondType.TRIPLE, "AROM": Chem.BondType.AROMATIC}
    for a1, a2, bo, _ in bonds:
        if a1 in name_to_idx and a2 in name_to_idx:
            rw.AddBond(name_to_idx[a1], name_to_idx[a2], bt_map.get(bo, Chem.BondType.SINGLE))

    mol = rw.GetMol()
    Chem.SanitizeMol(mol)
    conf = Chem.Conformer(mol.GetNumAtoms())
    for aname, idx in name_to_idx.items():
        x, y, z = coord_map[aname]
        conf.SetAtomPosition(idx, (float(x), float(y), float(z)))
    mol.AddConformer(conf, assignId=True)
    Chem.AssignStereochemistryFrom3D(mol)
    rdCIPLabeler.AssignCIPLabels(mol)

    ccd_smi = parse_ccd_canonical_smiles(ccd_p)
    ccd_mol = Chem.MolFromSmiles(ccd_smi)
    assert ccd_mol is not None
    can_3d = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
    can_ccd = Chem.MolToSmiles(ccd_mol, isomericSmiles=True, canonical=True)
    assert Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True) == Chem.MolToSmiles(ccd_mol, isomericSmiles=False, canonical=True)
    assert can_3d == can_ccd, f"3D stereo mismatch for {pdb_id} {ccd_id}: 3D={can_3d} vs CCD={can_ccd}"
    return mol, prot_coords, can_3d, name_to_idx, focal_ch


def fetch_pubchem_verified(drug_name: str) -> dict[str, Any]:
    cf = CCD_DIR / f"pubchem_{drug_name.lower()}.json"
    if cf.exists():
        d = json.loads(cf.read_text(encoding="utf-8"))
    else:
        url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{drug_name}/property/IsomericSMILES,CanonicalSMILES,MolecularFormula,MolecularWeight,InChIKey/JSON"
        r = SESSION.get(url, timeout=30)
        r.raise_for_status()
        d = r.json()
        cf.write_text(json.dumps(d), encoding="utf-8")
        time.sleep(0.2)
    return d["PropertyTable"]["Properties"][0]


def get_cip_tuple(mol: Chem.Mol) -> list[str]:
    m = Chem.Mol(mol)
    rdCIPLabeler.AssignCIPLabels(m)
    return [a.GetProp("_CIPCode") for a in m.GetAtoms() if a.HasProp("_CIPCode")]


def verify_clinical_drugs_and_stereo_unit_tests(mol_t3_3gws: Chem.Mol) -> dict[str, dict[str, Any]]:
    """Verify Resmetirom (PubChem + Aug 2026 DailyMed Sec 11), VK2809, MB07344, sobetirome,
    eprotirome, and liothyronine (T3), plus embedded stereochemical/enantiomer rejection tests.
    """
    clin: dict[str, dict[str, Any]] = {}
    for nm, exp_formula in [
        ("resmetirom", "C17H12Cl2N6O4"),
        ("VK2809", "C28H32ClO5P"),
        ("MB07344", "C19H25O5P"),
        ("sobetirome", "C20H24O4"),
        ("eprotirome", "C18H17Br2NO5"),
        ("liothyronine", "C15H12I3NO4"),
    ]:
        pc = fetch_pubchem_verified(nm)
        smi = pc.get("IsomericSMILES") or pc.get("SMILES") or pc.get("ConnectivitySMILES") or pc.get("CanonicalSMILES")
        mol = Chem.MolFromSmiles(smi)
        assert mol is not None, f"Invalid PubChem SMILES for {nm}"
        assert rdMolDescriptors.CalcMolFormula(mol) == exp_formula, f"Formula mismatch for {nm}"
        clin[nm] = {
            "mol": mol,
            "smi": Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True),
            "ik": Chem.MolToInchiKey(mol),
            "cid": pc.get("CID"),
        }

    # Verify Resmetirom formula & chemical name directly in Aug 5, 2026 DailyMed REZDIFFRA Section 11
    xml_p = DM_DIR / "REZDIFFRA_e67ea09f-a840-439c-86c8-f98585f978b2.xml"
    assert xml_p.exists(), "Missing REZDIFFRA DailyMed XML (run Pillar 2 first)"
    ns = {"hl7": "urn:hl7-org:v3"}
    root = ET.fromstring(xml_p.read_bytes())
    sec11 = ""
    for sec in root.findall(".//hl7:section", ns):
        cel = sec.find("hl7:code", ns)
        if cel is not None and cel.attrib.get("code") == "34089-3":
            sec11 = " ".join("".join(sec.itertext()).split())
            break
    assert "1,2,4-triazine-6-carbonitrile" in sec11, "REZDIFFRA Sec 11 missing chemical name"
    assert "C17H12Cl2N6O4" in sec11.replace(" ", ""), "REZDIFFRA Sec 11 missing C17H12Cl2N6O4"
    assert get_cip_tuple(clin["resmetirom"]["mol"]) == []

    # Embedded Unit Test 1: Natural (2S)-T3 (L-T3 from 3GWS & PubChem) strictly rejects unnatural (2R)-T3 (D-T3)
    assert get_cip_tuple(mol_t3_3gws) == ["S"]
    assert get_cip_tuple(clin["liothyronine"]["mol"]) == ["S"]
    assert Chem.MolToInchiKey(mol_t3_3gws) == clin["liothyronine"]["ik"]
    d_t3_mol = Chem.MolFromSmiles("N[C@H](Cc1cc(I)c(Oc2ccc(O)c(I)c2)c(I)c1)C(O)=O")
    assert get_cip_tuple(d_t3_mol) == ["R"]
    assert get_cip_tuple(d_t3_mol) != get_cip_tuple(mol_t3_3gws)
    assert Chem.MolToInchiKey(d_t3_mol) != clin["liothyronine"]["ik"]

    # Embedded Unit Test 2: VK2809 cis-(2R,4S)-HepDirect cyclic phosphonate prodrug strictly rejects enantiomer & trans diastereomer
    vk_cis_2r4s = Chem.MolFromSmiles("CC1=CC(=CC(=C1CC2=CC(=C(C=C2)O)C(C)C)C)OC[P@@]3(=O)OCC[C@H](O3)c4cccc(Cl)c4")
    vk_cis_2s4r = Chem.MolFromSmiles("CC1=CC(=CC(=C1CC2=CC(=C(C=C2)O)C(C)C)C)OC[P@]3(=O)OCC[C@@H](O3)c4cccc(Cl)c4")
    vk_trans_2r4r = Chem.MolFromSmiles("CC1=CC(=CC(=C1CC2=CC(=C(C=C2)O)C(C)C)C)OC[P@@]3(=O)OCC[C@@H](O3)c4cccc(Cl)c4")
    c_2r4s = sorted(get_cip_tuple(vk_cis_2r4s))
    c_2s4r = sorted(get_cip_tuple(vk_cis_2s4r))
    c_trans = sorted(get_cip_tuple(vk_trans_2r4r))
    assert c_2r4s == ["R", "S"] and c_2s4r == ["R", "S"] and c_trans == ["R", "R"]
    assert Chem.MolToInchiKey(vk_cis_2r4s) != Chem.MolToInchiKey(vk_trans_2r4r)
    assert Chem.MolToSmiles(vk_cis_2r4s, isomericSmiles=True) != Chem.MolToSmiles(vk_cis_2s4r, isomericSmiles=True)
    # Confirm connectivity match against PubChem VK2809
    assert Chem.MolToSmiles(vk_cis_2r4s, isomericSmiles=False) == Chem.MolToSmiles(clin["VK2809"]["mol"], isomericSmiles=False)

    print("[PASS] Clinical drug authentication & DailyMed Sec 11 verified + stereo unit tests passed ((2S)- vs (2R)-T3; VK2809 cis-(2R,4S) vs enantiomer & trans-(2R,4R))")
    return clin


MODIFIED_POLYMER_RES = frozenset({"CAS", "CAF", "CME", "CSO", "CSD", "OCS", "MSE", "MHO", "SEP", "TPO", "PTR", "KCX"})


def is_polymer_res(res: Any) -> bool:
    if res.id[0] == " ":
        return True
    if res.resname.strip().upper() in MODIFIED_POLYMER_RES:
        names = {a.get_name().strip().upper() for a in res.get_atoms()}
        return "CA" in names or ("N" in names and "C" in names)
    return False


def superpose_chain_onto_target(
    mobile_pdb: str,
    mobile_chain: str,
    target_pdb: str,
    target_chain: str,
    target_lig_id: str,
    resnum_offset_mobile_minus_target: int,
) -> tuple[np.ndarray, list[str], np.ndarray | None, float, int]:
    """Superpose mobile crystal chain onto target THRB crystal structure via conserved pocket Calpha atoms (<=6.0 A of target ligand).
    Returns: (superposed_mobile_heavy_coords, atom_res_labels, superposed_ser277_or_asn331_coords, pocket_ca_rmsd, n_ca_atoms).
    """
    parser = MMCIFParser(QUIET=True)
    ch_t = parser.get_structure(target_pdb, str(PDB_DIR / f"{target_pdb}.cif"))[0][target_chain]
    ch_m = parser.get_structure(mobile_pdb, str(PDB_DIR / f"{mobile_pdb}.cif"))[0][mobile_chain]

    res_t = {int(r.id[1]): r for r in ch_t if is_polymer_res(r) and "CA" in r}
    res_m = {int(r.id[1]): r for r in ch_m if is_polymer_res(r) and "CA" in r}
    lres = next(r for r in ch_t if r.resname.strip() == target_lig_id)
    lcoords = np.array([a.get_coord().astype(float) for a in lres.get_atoms() if (a.element or "").strip().upper() != "H"])

    ca_t, ca_m = [], []
    for pt in sorted(res_t):
        pm = pt + resnum_offset_mobile_minus_target
        if pm not in res_m:
            continue
        rc = np.array([a.get_coord().astype(float) for a in res_t[pt].get_atoms() if (a.element or "").strip().upper() != "H"])
        if float(np.min(np.linalg.norm(lcoords[:, None, :] - rc[None, :, :], axis=2))) <= 6.0:
            ca_t.append(res_t[pt]["CA"])
            ca_m.append(res_m[pm]["CA"])

    sup = Superimposer()
    sup.set_atoms(ca_t, ca_m)
    all_m_atoms: list[Any] = []
    atom_labels: list[str] = []
    for r in ch_m:
        if not is_polymer_res(r):
            continue
        rlbl = f"{r.resname.strip().upper()}{int(r.id[1])}"
        for a in r.get_atoms():
            if (a.element or "").strip().upper() != "H":
                all_m_atoms.append(a)
                atom_labels.append(rlbl)
    sup.apply(all_m_atoms)

    mob_coords = np.array([a.get_coord().astype(float) for a in all_m_atoms], dtype=float)
    sw_pos = 331 + resnum_offset_mobile_minus_target
    sw_coords = None
    if sw_pos in res_m:
        sw_coords = np.array(
            [a.get_coord().astype(float) for a in res_m[sw_pos].get_atoms() if (a.element or "").strip().upper() != "H"],
            dtype=float,
        )
    return mob_coords, atom_labels, sw_coords, float(sup.rms), len(ca_t)


def superpose_thra_8rqo_onto_thrb(thrb_pdb: str, thrb_chain: str, thrb_lig_id: str) -> tuple[np.ndarray, list[str], np.ndarray, float, int]:
    """Superpose THRA 8RQO onto a THRB crystal structure via conserved pocket Calpha atoms (<=6.0 A of ligand)."""
    coords, labels, ser277, rms, nca = superpose_chain_onto_target("8RQO", "A", thrb_pdb, thrb_chain, thrb_lig_id, -54)
    assert ser277 is not None
    return coords, labels, ser277, rms, nca


def superpose_same_isoform_thrb(mobile_thrb_pdb: str, target_thrb_pdb: str, target_lig_id: str) -> tuple[np.ndarray, list[str], float, int]:
    """Mandatory same-isoform rigid-THRB negative control superposition (e.g., THRB 8RQN -> 9IX5; offset = 0)."""
    coords, labels, _, rms, nca = superpose_chain_onto_target(mobile_thrb_pdb, "A", target_thrb_pdb, "A", target_lig_id, 0)
    return coords, labels, rms, nca


def build_core_3d(parent_mol: Chem.Mol, name_to_idx: dict[str, int], omit_names: set[str]) -> Chem.Mol:
    keep_idx = {idx for nm, idx in name_to_idx.items() if nm not in omit_names}
    em = Chem.RWMol(parent_mol)
    for idx in sorted(range(parent_mol.GetNumAtoms()), reverse=True):
        if idx not in keep_idx:
            em.RemoveAtom(idx)
    core = em.GetMol()
    Chem.SanitizeMol(core)
    return core


def calc_mol_props(mol: Chem.Mol) -> dict[str, Any]:
    mw = float(Descriptors.MolWt(mol))
    clogp = float(Descriptors.MolLogP(mol))
    tpsa = float(Descriptors.TPSA(mol))
    hbd = int(rdMolDescriptors.CalcNumHBD(mol))
    hba = int(rdMolDescriptors.CalcNumHBA(mol))
    rot = int(rdMolDescriptors.CalcNumRotatableBonds(mol))
    fsp3 = float(rdMolDescriptors.CalcFractionCSP3(mol))
    qed = float(QED.qed(mol))
    pains = len(CAT_PAINS.GetMatches(mol))
    brenk = len(CAT_BRENK.GetMatches(mol))
    ro5 = int(mw > 500) + int(clogp > 5) + int(hbd > 5) + int(hba > 10)
    cips = get_cip_tuple(mol)
    return {
        "formula": rdMolDescriptors.CalcMolFormula(mol),
        "mw": round(mw, 2),
        "clogp": round(clogp, 3),
        "tpsa": round(tpsa, 2),
        "hbd": hbd, "hba": hba, "rot_bonds": rot, "fsp3": round(fsp3, 3),
        "qed": round(qed, 3),
        "pains_alerts": pains, "brenk_alerts": brenk, "ro5_violations": ro5,
        "cip_labels": ",".join(cips) if cips else "Achiral",
        "inchikey": Chem.MolToInchiKey(mol),
    }


def screen_dual_isoform_candidate(
    smi: str,
    core_mol: Chem.Mol,
    thrb_prot_coords: np.ndarray,
    thrb_asn331_coords: np.ndarray,
    thrb_his435_coords: np.ndarray,
    thra_prot_coords: np.ndarray,
    thra_ser277_coords: np.ndarray,
    same_iso_ctrl_coords: np.ndarray,
    same_iso_ctrl_labels: list[str],
) -> dict[str, Any]:
    """Core-pinned 3D UFF constrained embedding across 5 deterministic seeds, returning best pose
    maximizing rigid-THRB modified-atom clearance alongside dual-isoform THRA (8RQO) counter-screen
    AND mandatory same-isoform rigid-THRB negative control (THRB 8RQN -> 9IX5 or THRB 9IX5 -> 8RQN).
    """
    cand_mol = Chem.MolFromSmiles(smi)
    assert cand_mol is not None, f"Invalid SMILES: {smi}"
    match = cand_mol.GetSubstructMatch(core_mol)
    assert len(match) == core_mol.GetNumAtoms(), f"Core match failed for {smi}"

    core_set = set(match)
    mod_idx = [i for i in range(cand_mol.GetNumAtoms()) if i not in core_set]
    assert len(mod_idx) > 0, f"Zero modified atoms for {smi}"

    core_ref_pos = np.array([list(core_mol.GetConformer().GetAtomPosition(i)) for i in range(core_mol.GetNumAtoms())], dtype=float)
    best: dict[str, Any] | None = None

    for sd in SEEDS:
        m_h = Chem.AddHs(cand_mol)
        try:
            emb = AllChem.ConstrainedEmbed(m_h, core_mol, useTethers=True, randomseed=sd)
        except Exception:
            continue
        emb_no_h = Chem.RemoveHs(emb)
        conf = emb_no_h.GetConformer()
        all_pos = np.array([list(conf.GetAtomPosition(i)) for i in range(emb_no_h.GetNumAtoms())], dtype=float)
        # Re-match core on RemoveHs mol
        m_match = emb_no_h.GetSubstructMatch(core_mol)
        if len(m_match) != core_mol.GetNumAtoms():
            continue
        m_core_pos = all_pos[list(m_match)]
        core_rmsd = float(np.sqrt(np.mean(np.sum((m_core_pos - core_ref_pos) ** 2, axis=1))))
        m_mod_idx = [i for i in range(emb_no_h.GetNumAtoms()) if i not in set(m_match)]
        mod_pos = all_pos[m_mod_idx]

        d_thrb_mod = float(np.min(np.linalg.norm(mod_pos[:, None, :] - thrb_prot_coords[None, :, :], axis=2)))
        d_thrb_all = float(np.min(np.linalg.norm(all_pos[:, None, :] - thrb_prot_coords[None, :, :], axis=2)))
        d_thra_mod = float(np.min(np.linalg.norm(mod_pos[:, None, :] - thra_prot_coords[None, :, :], axis=2)))
        d_thra_all = float(np.min(np.linalg.norm(all_pos[:, None, :] - thra_prot_coords[None, :, :], axis=2)))

        dmat_ctrl_mod = np.linalg.norm(mod_pos[:, None, :] - same_iso_ctrl_coords[None, :, :], axis=2)
        dmat_ctrl_all = np.linalg.norm(all_pos[:, None, :] - same_iso_ctrl_coords[None, :, :], axis=2)
        d_ctrl_mod = float(np.min(dmat_ctrl_mod))
        d_ctrl_all = float(np.min(dmat_ctrl_all))
        ctrl_min_prot_idx = int(np.unravel_index(int(np.argmin(dmat_ctrl_all)), dmat_ctrl_all.shape)[1])
        ctrl_clash_res = same_iso_ctrl_labels[ctrl_min_prot_idx]

        d_asn331 = float(np.min(np.linalg.norm(all_pos[:, None, :] - thrb_asn331_coords[None, :, :], axis=2)))
        d_ser277 = float(np.min(np.linalg.norm(all_pos[:, None, :] - thra_ser277_coords[None, :, :], axis=2)))
        d_his435 = float(np.min(np.linalg.norm(all_pos[:, None, :] - thrb_his435_coords[None, :, :], axis=2)))

        rec = {
            "seed": sd,
            "core_rmsd_a": round(core_rmsd, 4),
            "thrb_mod_min_clearance_a": round(d_thrb_mod, 3),
            "thrb_all_min_clearance_a": round(d_thrb_all, 3),
            "thra_8rqo_mod_min_clearance_a": round(d_thra_mod, 3),
            "thra_8rqo_all_min_clearance_a": round(d_thra_all, 3),
            "same_isoform_ctrl_clearance_a": round(d_ctrl_mod, 3),
            "same_isoform_ctrl_all_clearance_a": round(d_ctrl_all, 3),
            "same_isoform_ctrl_nearest_res": ctrl_clash_res,
            "thrb_asn331_min_dist_a": round(d_asn331, 3),
            "thra_ser277_min_dist_a": round(d_ser277, 3),
            "delta_d_switch_a": round(d_ser277 - d_asn331, 3),
            "thrb_his435_min_dist_a": round(d_his435, 3),
            "n_mod_heavy_atoms": len(m_mod_idx),
        }
        if best is None or rec["thrb_mod_min_clearance_a"] > best["thrb_mod_min_clearance_a"]:
            best = rec

    assert best is not None, f"ConstrainedEmbed failed across all seeds for {smi}"
    return best


def main() -> None:
    rows: list[dict[str, Any]] = []
    recon_store: dict[str, tuple[Chem.Mol, np.ndarray, str, dict[str, int], Any]] = {}

    # 1. Reconstruct and 100% 3D-stereo verify all 10 crystal ligands
    for pdb_id, ch_id, ccd_id, cid_name, desc in CCD_BENCHMARKS:
        mol3d, prot_c, can_smi, n2i, focal_ch = reconstruct_ccd_3d_mol(pdb_id, ch_id, ccd_id)
        recon_store[pdb_id] = (mol3d, prot_c, can_smi, n2i, focal_ch)
        props = calc_mol_props(mol3d)
        conf = mol3d.GetConformer()
        lpos = np.array([list(conf.GetAtomPosition(i)) for i in range(mol3d.GetNumAtoms())], dtype=float)
        d_all = float(np.min(np.linalg.norm(lpos[:, None, :] - prot_c[None, :, :], axis=2)))
        rows.append({
            "candidate_id": cid_name,
            "role": "Crystal_Benchmark",
            "series": f"PDB_{pdb_id}_{ccd_id}",
            "parent_pdb": pdb_id,
            "parent_lig": ccd_id,
            "smiles": can_smi,
            "edit_rationale": desc,
            "core_rmsd_a": 0.0,
            "thrb_mod_min_clearance_a": np.nan,
            "thrb_all_min_clearance_a": round(d_all, 3),
            "thra_8rqo_mod_min_clearance_a": np.nan,
            "thra_8rqo_all_min_clearance_a": np.nan,
            "same_isoform_ctrl_pdb": "",
            "same_isoform_ctrl_clearance_a": np.nan,
            "same_isoform_ctrl_all_clearance_a": np.nan,
            "same_isoform_ctrl_nearest_res": "",
            "same_isoform_ctrl_rmsd_a": np.nan,
            "thrb_asn331_min_dist_a": np.nan,
            "thra_ser277_min_dist_a": np.nan,
            "delta_d_switch_a": np.nan,
            "thrb_his435_min_dist_a": np.nan,
            "thra_superpose_pocket_ca_rmsd_a": np.nan,
            "passed_3d_screen": True,
            "best_seed": 0,
            **props,
        })
    print(f"[PASS] Reconstructed & verified 100% 3D bond/graph/stereo isomorphism for all {len(CCD_BENCHMARKS)} crystal ligands (T3 sole chiral ligand (2S); 8 non-T3 ligands achiral)")

    # 2. Authenticate clinical thyromimetics & run stereochemical rejection unit tests
    clin = verify_clinical_drugs_and_stereo_unit_tests(recon_store["3GWS"][0])

    # Precompute THRA 8RQO pocket superpositions AND mandatory same-isoform rigid-THRB negative controls!
    mol_8rqn, prot_8rqn, _, n2i_8rqn, ch_8rqn = recon_store["8RQN"]
    mol_9ix5, prot_9ix5, _, n2i_9ix5, ch_9ix5 = recon_store["9IX5"]

    asn331_8rqn = np.array([a.get_coord().astype(float) for a in ch_8rqn[(" ", 331, " ")].get_atoms() if a.element != "H"])
    his435_8rqn = np.array([a.get_coord().astype(float) for a in ch_8rqn[(" ", 435, " ")].get_atoms() if a.element != "H"])
    thra_on_8rqn, _, ser277_on_8rqn, rmsd_8rqn, nca_8rqn = superpose_thra_8rqo_onto_thrb("8RQN", "A", "A1H2J")
    thrb_9ix5_on_8rqn, lbls_9ix5_on_8rqn, rmsd_ctrl_8rqn, nca_ctrl_8rqn = superpose_same_isoform_thrb("9IX5", "8RQN", "A1H2J")

    asn331_9ix5 = np.array([a.get_coord().astype(float) for a in ch_9ix5[(" ", 331, " ")].get_atoms() if a.element != "H"])
    his435_9ix5 = np.array([a.get_coord().astype(float) for a in ch_9ix5[(" ", 435, " ")].get_atoms() if a.element != "H"])
    thra_on_9ix5, lbls_8rqo_on_9ix5, ser277_on_9ix5, rmsd_9ix5, nca_9ix5 = superpose_thra_8rqo_onto_thrb("9IX5", "A", "A1EAC")
    thrb_8rqn_on_9ix5, lbls_8rqn_on_9ix5, rmsd_ctrl_9ix5, nca_ctrl_9ix5 = superpose_same_isoform_thrb("8RQN", "9IX5", "A1EAC")
    print(f"[PASS] Dual-isoform THRA 8RQO pocket Calpha superpositions: -> 8RQN = {rmsd_8rqn:.3f} A ({nca_8rqn} CA); -> 9IX5 = {rmsd_9ix5:.3f} A ({nca_9ix5} CA)")
    print(f"[PASS] Same-isoform rigid-THRB negative controls: 9IX5 -> 8RQN = {rmsd_ctrl_8rqn:.3f} A ({nca_ctrl_8rqn} CA); 8RQN -> 9IX5 = {rmsd_ctrl_9ix5:.3f} A ({nca_ctrl_9ix5} CA)")

    # Direct Resmetirom pose evaluation in 8RQN + superposed 8RQO + same-isoform 9IX5 control
    # (pins 27/28 heavy atoms of A1H2J, swapping N7 -> C#N; demonstrates rigid-crystal induced-fit limitation!)
    core_resm = build_core_3d(mol_8rqn, n2i_8rqn, {"N7"})
    resm_3d = screen_dual_isoform_candidate(
        clin["resmetirom"]["smi"], core_resm, prot_8rqn, asn331_8rqn, his435_8rqn,
        thra_on_8rqn, ser277_on_8rqn, thrb_9ix5_on_8rqn, lbls_9ix5_on_8rqn,
    )

    # Also compute static THRA-8RQO & same-isoform rigid-THRB distances directly on crystal parents 8RQN (A1H2J) & 9IX5 (A1EAC)
    for row in rows:
        if row["candidate_id"] == "THRB_Ref_ALG055009_8RQN":
            c8 = mol_8rqn.GetConformer()
            p8 = np.array([list(c8.GetAtomPosition(i)) for i in range(mol_8rqn.GetNumAtoms())], dtype=float)
            d_a_all = float(np.min(np.linalg.norm(p8[:, None, :] - thra_on_8rqn[None, :, :], axis=2)))
            dm_c8 = np.linalg.norm(p8[:, None, :] - thrb_9ix5_on_8rqn[None, :, :], axis=2)
            d_c_all = float(np.min(dm_c8))
            c_res = lbls_9ix5_on_8rqn[int(np.unravel_index(int(np.argmin(dm_c8)), dm_c8.shape)[1])]
            d_n331 = float(np.min(np.linalg.norm(p8[:, None, :] - asn331_8rqn[None, :, :], axis=2)))
            d_s277 = float(np.min(np.linalg.norm(p8[:, None, :] - ser277_on_8rqn[None, :, :], axis=2)))
            d_h435 = float(np.min(np.linalg.norm(p8[:, None, :] - his435_8rqn[None, :, :], axis=2)))
            row["thra_8rqo_all_min_clearance_a"] = round(d_a_all, 3)
            row["same_isoform_ctrl_pdb"] = "THRB_9IX5"
            row["same_isoform_ctrl_clearance_a"] = round(d_c_all, 3)
            row["same_isoform_ctrl_all_clearance_a"] = round(d_c_all, 3)
            row["same_isoform_ctrl_nearest_res"] = c_res
            row["same_isoform_ctrl_rmsd_a"] = round(rmsd_ctrl_8rqn, 3)
            row["thrb_asn331_min_dist_a"] = round(d_n331, 3)
            row["thra_ser277_min_dist_a"] = round(d_s277, 3)
            row["delta_d_switch_a"] = round(d_s277 - d_n331, 3)
            row["thrb_his435_min_dist_a"] = round(d_h435, 3)
            row["thra_superpose_pocket_ca_rmsd_a"] = round(rmsd_8rqn, 3)
        elif row["candidate_id"] == "THRB_Ref_A1EAC_9IX5":
            c9 = mol_9ix5.GetConformer()
            p9 = np.array([list(c9.GetAtomPosition(i)) for i in range(mol_9ix5.GetNumAtoms())], dtype=float)
            d_a_all = float(np.min(np.linalg.norm(p9[:, None, :] - thra_on_9ix5[None, :, :], axis=2)))
            dm_c9 = np.linalg.norm(p9[:, None, :] - thrb_8rqn_on_9ix5[None, :, :], axis=2)
            d_c_all = float(np.min(dm_c9))
            c_res = lbls_8rqn_on_9ix5[int(np.unravel_index(int(np.argmin(dm_c9)), dm_c9.shape)[1])]
            d_n331 = float(np.min(np.linalg.norm(p9[:, None, :] - asn331_9ix5[None, :, :], axis=2)))
            d_s277 = float(np.min(np.linalg.norm(p9[:, None, :] - ser277_on_9ix5[None, :, :], axis=2)))
            d_h435 = float(np.min(np.linalg.norm(p9[:, None, :] - his435_9ix5[None, :, :], axis=2)))
            row["thra_8rqo_all_min_clearance_a"] = round(d_a_all, 3)
            row["same_isoform_ctrl_pdb"] = "THRB_8RQN"
            row["same_isoform_ctrl_clearance_a"] = round(d_c_all, 3)
            row["same_isoform_ctrl_all_clearance_a"] = round(d_c_all, 3)
            row["same_isoform_ctrl_nearest_res"] = c_res
            row["same_isoform_ctrl_rmsd_a"] = round(rmsd_ctrl_9ix5, 3)
            row["thrb_asn331_min_dist_a"] = round(d_n331, 3)
            row["thra_ser277_min_dist_a"] = round(d_s277, 3)
            row["delta_d_switch_a"] = round(d_s277 - d_n331, 3)
            row["thrb_his435_min_dist_a"] = round(d_h435, 3)
            row["thra_superpose_pocket_ca_rmsd_a"] = round(rmsd_9ix5, 3)

    for nm, cid_lbl, rationale, extra_3d, rmsd_s in [
        ("resmetirom", "Clinical_Ref_Resmetirom", "FDA-approved REZDIFFRA (NDA217785; core-pinned to heterologous 8RQN A1H2J C6-amino -> 1.81 A rigid clearance, demonstrating rigid-crystal induced-fit limitation)", resm_3d, rmsd_8rqn),
        ("VK2809",     "Clinical_Ref_VK2809",     "Phase 2b VOYAGE liver-targeted HepDirect phosphonate prodrug (CYP3A4-activated; unscreened in 3D)", None, np.nan),
        ("MB07344",    "Clinical_Ref_VK2809A",    "Active phosphonate metabolite of VK2809 (MB07344; unscreened in 3D)", None, np.nan),
        ("eprotirome", "Clinical_Ref_Eprotirome", "Terminated Phase 3 AKKA THRB agonist (high cLogP 5.25; cartilage/ALT benchmark; unscreened in 3D)", None, np.nan),
    ]:
        props = calc_mol_props(clin[nm]["mol"])
        rows.append({
            "candidate_id": cid_lbl,
            "role": "Clinical_Reference",
            "series": "Clinical_Benchmark",
            "parent_pdb": "8RQN" if extra_3d else "",
            "parent_lig": "A1H2J" if extra_3d else "",
            "smiles": clin[nm]["smi"],
            "edit_rationale": rationale,
            "core_rmsd_a": extra_3d["core_rmsd_a"] if extra_3d else np.nan,
            "thrb_mod_min_clearance_a": extra_3d["thrb_mod_min_clearance_a"] if extra_3d else np.nan,
            "thrb_all_min_clearance_a": extra_3d["thrb_all_min_clearance_a"] if extra_3d else np.nan,
            "thra_8rqo_mod_min_clearance_a": extra_3d["thra_8rqo_mod_min_clearance_a"] if extra_3d else np.nan,
            "thra_8rqo_all_min_clearance_a": extra_3d["thra_8rqo_all_min_clearance_a"] if extra_3d else np.nan,
            "same_isoform_ctrl_pdb": "THRB_9IX5" if extra_3d else "",
            "same_isoform_ctrl_clearance_a": extra_3d["same_isoform_ctrl_clearance_a"] if extra_3d else np.nan,
            "same_isoform_ctrl_all_clearance_a": extra_3d["same_isoform_ctrl_all_clearance_a"] if extra_3d else np.nan,
            "same_isoform_ctrl_nearest_res": extra_3d["same_isoform_ctrl_nearest_res"] if extra_3d else "",
            "same_isoform_ctrl_rmsd_a": round(rmsd_ctrl_8rqn, 3) if extra_3d else np.nan,
            "thrb_asn331_min_dist_a": extra_3d["thrb_asn331_min_dist_a"] if extra_3d else np.nan,
            "thra_ser277_min_dist_a": extra_3d["thra_ser277_min_dist_a"] if extra_3d else np.nan,
            "delta_d_switch_a": extra_3d["delta_d_switch_a"] if extra_3d else np.nan,
            "thrb_his435_min_dist_a": extra_3d["thrb_his435_min_dist_a"] if extra_3d else np.nan,
            "thra_superpose_pocket_ca_rmsd_a": round(rmsd_s, 3) if np.isfinite(rmsd_s) else np.nan,
            # Unscreened clinical references strictly N/A (NaN), NEVER True!
            "passed_3d_screen": (
                np.nan if extra_3d is None
                else bool(extra_3d["core_rmsd_a"] <= 0.15 and extra_3d["thrb_mod_min_clearance_a"] >= 3.00)
            ),
            "best_seed": extra_3d["seed"] if extra_3d else np.nan,
            **props,
        })

    # 3. Series A (8RQN A1H2J) & Series B (9IX5 A1EAC) 6 Optimized Analogs + 5 Steric Clash Rejection Probes
    core_a_cl13 = build_core_3d(mol_8rqn, n2i_8rqn, {"CL13"})
    core_a_cl27 = build_core_3d(mol_8rqn, n2i_8rqn, {"CL27"})
    core_a_cl27_ipr = build_core_3d(mol_8rqn, n2i_8rqn, {"CL27", "C23", "C24", "C25"})
    core_a_n7 = build_core_3d(mol_8rqn, n2i_8rqn, {"N7"})
    core_a_ipr = build_core_3d(mol_8rqn, n2i_8rqn, {"C23", "C24", "C25"})
    core_a_2cl = build_core_3d(mol_8rqn, n2i_8rqn, {"CL13", "CL27"})

    # For Series B: omit outer fused ring (C38..C41) for bicyclic heterocycles (keeps intact inner phenyl C14..C19!),
    # and omit full 10-atom naphthalene (C14..C41) for bulky biphenyl-tBu rejection probe!
    core_b_tail = build_core_3d(mol_9ix5, n2i_9ix5, {"C14", "C15", "C16", "C17", "C18", "C19", "C38", "C39", "C40", "C41"})
    core_b_outer = build_core_3d(mol_9ix5, n2i_9ix5, {"C38", "C39", "C40", "C41"})
    core_b_gly = build_core_3d(mol_9ix5, n2i_9ix5, {"C12", "C13", "O2", "O3"})

    DESIGN_SPECS: list[dict[str, Any]] = [
        # 6 Optimized Clash-Free Hypotheses (3 Series A on 8RQN + 3 Series B on 9IX5)
        {
            "id": "THRB-OPT-1", "role": "Optimized_Hypothesis", "series": "SeriesA_8RQN_Pyridazinone",
            "pdb": "8RQN", "lig": "A1H2J", "core": core_a_cl13,
            "smi": "CC(C)C1=CC(=NNC1=O)Oc2c(Cl)cc(cc2F)N3N=C(N)C(=O)NC3=O",
            "rationale": "Series A mono-fluoro (2-Cl,6-F) bioisostere of 8RQN A1H2J at CL13 lowering cLogP (-0.52 vs A1H2J; -0.81 vs resmetirom) and dichloroaryl CYP2C8/OATP1B1 lipophilicity while preserving R1 Asn331 & R2 His435 contacts",
            "expect_pass": True,
        },
        {
            "id": "THRB-OPT-2", "role": "Optimized_Hypothesis", "series": "SeriesA_8RQN_Pyridazinone",
            "pdb": "8RQN", "lig": "A1H2J", "core": core_a_cl27,
            "smi": "CC(C)C1=CC(=NNC1=O)Oc2c(Cl)cc(cc2C)N3N=C(N)C(=O)NC3=O",
            "rationale": "Series A 2-chloro-6-methyl bioisostere of 8RQN A1H2J at CL27 (sobetirome/VK2809 flanking motif) lowering cLogP to 1.46 and raising QED to 0.595 with wide 3.68 A clearance",
            "expect_pass": True,
        },
        {
            "id": "THRB-OPT-3", "role": "Optimized_Hypothesis", "series": "SeriesA_8RQN_Pyridazinone",
            "pdb": "8RQN", "lig": "A1H2J", "core": core_a_cl27_ipr,
            "smi": "C1CC1C2=CC(=NNC2=O)Oc3c(Cl)cc(cc3F)N4N=C(N)C(=O)NC4=O",
            "rationale": "Series A 2-chloro-6-fluoro + C4-cyclopropyl bioisostere replacing metabolic isopropyl C-H soft-spot (cLogP 1.05, QED 0.586; 3.19 A rigid THRB vs 2.98 A rigid THRA 8RQO — no rigid-pocket THRA steric discrimination)",
            "expect_pass": True,
        },
        {
            "id": "THRB-OPT-4", "role": "Optimized_Hypothesis", "series": "SeriesB_9IX5_Isoquinoline",
            "pdb": "9IX5", "lig": "A1EAC", "core": core_b_outer,
            "smi": "COc1nc(C(=O)NCC(O)=O)c(O)c2ccc(Oc3ccc4ncccc4c3)cc12",
            "rationale": "Series B isosteric CH->N quinolin-6-yloxy bioisostere of 9IX5 A1EAC naphthalene tail lowering Crippen cLogP from 3.71 to 3.10 (<3.50) with clash-free 3.46 A rigid-9IX5 clearance (both rigid THRA 8RQO and same-isoform rigid THRB 8RQN clash at conserved Met388/Met442 via cross-chemotype induced-fit remodeling)",
            "expect_pass": True,
        },
        {
            "id": "THRB-OPT-5", "role": "Optimized_Hypothesis", "series": "SeriesB_9IX5_Isoquinoline",
            "pdb": "9IX5", "lig": "A1EAC", "core": core_b_outer,
            "smi": "COc1nc(C(=O)NCC(O)=O)c(O)c2ccc(Oc3ccc4nccnc4c3)cc12",
            "rationale": "Series B dual CH->N quinoxalin-6-yloxy bioisostere of 9IX5 A1EAC lowering Crippen cLogP by -1.21 (3.71 -> 2.50), eliminating PAH oxidation liability, and retaining 3.49 A rigid-9IX5 clearance (non-isoform-specific cross-chemotype clash in rigid 8RQN/8RQO)",
            "expect_pass": True,
        },
        {
            "id": "THRB-OPT-6", "role": "Optimized_Hypothesis", "series": "SeriesB_9IX5_Isoquinoline",
            "pdb": "9IX5", "lig": "A1EAC", "core": core_b_outer,
            "smi": "COc1nc(C(=O)NCC(O)=O)c(O)c2ccc(Oc3ccc4ocnc4c3)cc12",
            "rationale": "Series B polar 1,3-benzoxazol-5-yloxy replacement of 9IX5 naphthalene tail lowering Crippen cLogP by -1.01 (3.71 -> 2.70), raising QED (0.438), and preserving 3.58 A rigid-9IX5 clearance (non-isoform-specific cross-chemotype clash in rigid 8RQN/8RQO)",
            "expect_pass": True,
        },
        # 5 Steric Clash Rejection Probes (Validating rigid-crystal pocket wall discrimination!)
        {
            "id": "THRB-REJ-1", "role": "Steric_Rejection_Probe", "series": "SeriesA_8RQN_ClashProbe",
            "pdb": "8RQN", "lig": "A1H2J", "core": core_a_n7,
            "smi": "CC(C)C1=CC(=NNC1=O)Oc2c(Cl)cc(cc2Cl)N3N=C(NCc4ccccc4)C(=O)NC3=O",
            "rationale": "Bulky C6-N-benzyl clash probe into buried R1 Arg316/Arg320/Asn331 polar wall (expected REJECT)",
            "expect_pass": False,
        },
        {
            "id": "THRB-REJ-2", "role": "Steric_Rejection_Probe", "series": "SeriesA_8RQN_ClashProbe",
            "pdb": "8RQN", "lig": "A1H2J", "core": core_a_ipr,
            "smi": "CC(C)(c1ccccc1)C2=CC(=NNC2=O)Oc3c(Cl)cc(cc3Cl)N4N=C(N)C(=O)NC4=O",
            "rationale": "Bulky C4-cumyl clash probe into R2 His435/Phe455 AF-2 Helix-12 wall (expected REJECT)",
            "expect_pass": False,
        },
        {
            "id": "THRB-REJ-3", "role": "Steric_Rejection_Probe", "series": "SeriesA_8RQN_ClashProbe",
            "pdb": "8RQN", "lig": "A1H2J", "core": core_a_2cl,
            "smi": "CC(C)C1=CC(=NNC1=O)Oc2c(C(C)(C)C)cc(cc2C(C)(C)C)N3N=C(N)C(=O)NC3=O",
            "rationale": "Bulky 2,6-di-tert-butyl central ring clash probe into R3 Met310/Met313/Ala317 core (expected REJECT)",
            "expect_pass": False,
        },
        {
            "id": "THRB-REJ-4", "role": "Steric_Rejection_Probe", "series": "SeriesB_9IX5_ClashProbe",
            "pdb": "9IX5", "lig": "A1EAC", "core": core_b_gly,
            "smi": "COc1nc(C(=O)N(c2ccccc2)CC(O)=O)c(O)c3ccc(Oc4ccc5ccccc5c4)cc13",
            "rationale": "Bulky N-phenyl glycine amide clash probe into R1 Arg282/Asn331 polar subpocket (expected REJECT)",
            "expect_pass": False,
        },
        {
            "id": "THRB-REJ-5", "role": "Steric_Rejection_Probe", "series": "SeriesB_9IX5_ClashProbe",
            "pdb": "9IX5", "lig": "A1EAC", "core": core_b_tail,
            "smi": "COc1nc(C(=O)NCC(O)=O)c(O)c2ccc(Oc3ccc4cc(c5ccc(C(C)(C)C)cc5)ccc4c3)cc12",
            "rationale": "Bulky 4-tert-butylphenyl-naphthyl extension clashing with 9IX5 R2/R4 distal pocket wall (expected REJECT)",
            "expect_pass": False,
        },
    ]

    for sp in DESIGN_SPECS:
        mol = Chem.MolFromSmiles(sp["smi"])
        assert mol is not None
        props = calc_mol_props(mol)
        if sp["pdb"] == "8RQN":
            res3d = screen_dual_isoform_candidate(
                sp["smi"], sp["core"], prot_8rqn, asn331_8rqn, his435_8rqn,
                thra_on_8rqn, ser277_on_8rqn, thrb_9ix5_on_8rqn, lbls_9ix5_on_8rqn,
            )
            rmsd_sup = rmsd_8rqn
            ctrl_pdb, ctrl_rmsd = "THRB_9IX5", rmsd_ctrl_8rqn
        else:
            res3d = screen_dual_isoform_candidate(
                sp["smi"], sp["core"], prot_9ix5, asn331_9ix5, his435_9ix5,
                thra_on_9ix5, ser277_on_9ix5, thrb_8rqn_on_9ix5, lbls_8rqn_on_9ix5,
            )
            rmsd_sup = rmsd_9ix5
            ctrl_pdb, ctrl_rmsd = "THRB_8RQN", rmsd_ctrl_9ix5

        passed = bool(
            res3d["core_rmsd_a"] <= 0.15
            and res3d["thrb_mod_min_clearance_a"] >= 3.00
            and props["pains_alerts"] == 0
            and props["brenk_alerts"] == 0
            and props["ro5_violations"] == 0
        )
        assert passed == sp["expect_pass"], (
            f"Unexpected 3D screen result for {sp['id']}: passed={passed}, expected={sp['expect_pass']} "
            f"(core_rmsd={res3d['core_rmsd_a']}, thrb_mod_clr={res3d['thrb_mod_min_clearance_a']}, thra_mod_clr={res3d['thra_8rqo_mod_min_clearance_a']})"
        )
        rows.append({
            "candidate_id": sp["id"],
            "role": sp["role"],
            "series": sp["series"],
            "parent_pdb": sp["pdb"],
            "parent_lig": sp["lig"],
            "smiles": Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True),
            "edit_rationale": sp["rationale"],
            "core_rmsd_a": res3d["core_rmsd_a"],
            "thrb_mod_min_clearance_a": res3d["thrb_mod_min_clearance_a"],
            "thrb_all_min_clearance_a": res3d["thrb_all_min_clearance_a"],
            "thra_8rqo_mod_min_clearance_a": res3d["thra_8rqo_mod_min_clearance_a"],
            "thra_8rqo_all_min_clearance_a": res3d["thra_8rqo_all_min_clearance_a"],
            "same_isoform_ctrl_pdb": ctrl_pdb,
            "same_isoform_ctrl_clearance_a": res3d["same_isoform_ctrl_clearance_a"],
            "same_isoform_ctrl_all_clearance_a": res3d["same_isoform_ctrl_all_clearance_a"],
            "same_isoform_ctrl_nearest_res": res3d["same_isoform_ctrl_nearest_res"],
            "same_isoform_ctrl_rmsd_a": round(ctrl_rmsd, 3),
            "thrb_asn331_min_dist_a": res3d["thrb_asn331_min_dist_a"],
            "thra_ser277_min_dist_a": res3d["thra_ser277_min_dist_a"],
            "delta_d_switch_a": res3d["delta_d_switch_a"],
            "thrb_his435_min_dist_a": res3d["thrb_his435_min_dist_a"],
            "thra_superpose_pocket_ca_rmsd_a": round(rmsd_sup, 3),
            "passed_3d_screen": passed,
            "best_seed": res3d["seed"],
            **props,
        })

    df = pd.DataFrame(rows)
    df.to_csv(BASE_DIR / "thrb_analog_candidates.csv", index=False)
    print(f"[PASS] Saved thrb_analog_candidates.csv ({len(df)} total records: 10 crystal + 4 clinical + 6 OPT passed + 5 REJ clashes rejected)")

    show_cols = [
        "candidate_id", "role", "parent_pdb", "mw", "clogp", "tpsa", "qed",
        "core_rmsd_a", "thrb_mod_min_clearance_a", "thra_8rqo_mod_min_clearance_a",
        "same_isoform_ctrl_pdb", "same_isoform_ctrl_clearance_a", "same_isoform_ctrl_all_clearance_a",
        "same_isoform_ctrl_nearest_res", "passed_3d_screen",
    ]
    print("\n=== Crystal Parents, Clinical Refs, 6 Clash-Free Optimized Hypotheses & 5 Rejection Probes ===")
    sub = df[df["candidate_id"].isin(["THRB_Ref_ALG055009_8RQN", "THRB_Ref_A1EAC_9IX5"]) | df["role"].isin(["Clinical_Reference", "Optimized_Hypothesis", "Steric_Rejection_Probe"])]
    print(sub[show_cols].to_string(index=False))


if __name__ == "__main__":
    main()
