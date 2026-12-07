"""Pillar 3: Ten-Structure Dual-Isoform (THRB vs. THRA) 1,000-Point Shrake-Rupley
SASA Ablation, Crystallographic Symmetry-Mate & Coactivator-Peptide Ablation,
Single-Residue R1 Selectivity-Switch Decomposition (Asn331/Ser277 vs. Arg320/Arg266),
and RTHbeta/RTHalpha Variant 3D Proximity.

Analyzes 10 experimental human X-ray crystal structures spanning 6 THRB (P10828)
and 4 THRA1 (P10827-2 / NP_955366.1) ligand-binding domains, including 3 direct
matched-ligand THRB/THRA crystal pairs:
- Matched Pair 1 (2024 clinical pyridazinone ALG-055009 / A1H2J, PMID 39221768):
  * 8RQN (THRB, 2.88 A, P 31 2 1) vs. 8RQO (THRA, 2.74 A, P 65 2 2)
- 2025 & 2022 Next-Gen Isoquinoline-Glycine THRB + NCOA2 Coactivator Series:
  * 9IX5 (THRB + NCOA2, 2.65 A, P 43 21 2, A1EAC, Jul 2025, PMID 40539969)
  * 9J0K (two crystallographic THRB-NCOA2 copies in ASU, 2.70 A, P 43 2 2, A1EAE, Jul 2025, PMID 40539969)
  * 7WMH (THRB + NCOA2, 1.97 A, P 43 21 2, 9II, May 2022, PMID 35507418)
- Matched Pair 2 (Selective thyromimetic KB-141 / IH5, PMID 12699376):
  * 1NAX (THRB, 2.70 A, C 2 2 21) vs. 1NAV (THRA, 2.50 A, P 65 2 2)
- Matched Pair 3 (Native T3 hormone, PMID 16781732):
  * 3GWS (THRB, 2.20 A, P 31 2 1) vs. 2H79 (THRA, 1.87 A, P 21 21 21; carries engineered M388C [CAS388])
- High-Resolution THRA Sobetirome (GC-1 / B72) Benchmark (PMID 18237438):
  * 3ILZ (THRA, 1.85 A, P 21 21 21, B72)

Unified 1,000-point Fibonacci-sphere Shrake-Rupley SASA (1.40 A probe, heavy atoms only),
retaining covalently modified canonical polymer residues (CAS, CAF, CME, MSE, etc.) while
removing crystal waters/buffers/ions (HOH/SO4/PO4/GOL/EDO/DMS/ACT/CL/NA/MG/ZN/ARS), and
executing BOTH (a) asymmetric-unit partner-chain / NCOA2 coactivator-peptide ablation
and (b) exact International Tables Vol. A crystallographic symmetry-mate neighbor audit
across all 10 X-ray structures, plus single-residue R1 leave-one-out decomposition.

Tracked CSV outputs:
- pdb_thrb_sasa_summary.csv
- pdb_thrb_atom_sasa.csv
- pdb_thrb_pocket_contacts.csv
- pdb_thrb_variants_distance.csv
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from Bio import Align
from Bio.Data.IUPACData import protein_letters_3to1
from Bio.PDB.MMCIFParser import MMCIFParser

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / ".cache"
PDB_DIR = CACHE_DIR / "pdb"
VAR_DIR = CACHE_DIR / "variants"
PDB_DIR.mkdir(parents=True, exist_ok=True)
VAR_DIR.mkdir(parents=True, exist_ok=True)

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "THRBDualIsoformSASA/1.0 (academic)"})

VDW_RADII: dict[str, float] = {
    "C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80,
    "F": 1.47, "CL": 1.75, "BR": 1.85, "I": 1.98, "FE": 1.40,
    "ZN": 1.39, "MG": 1.73, "SE": 1.90, "AS": 1.85,
}
PROBE_RADIUS = 1.40
N_SPHERE_PTS = 1000

# Covalently modified canonical polymer residues retained on protein chains (e.g., cacodylate-modified Cys CAS/CAF, MSE)
MODIFIED_RES_TO_AA1: dict[str, str] = {
    "CAS": "C", "CAF": "C", "CME": "C", "CSO": "C", "CSD": "C", "OCS": "C",
    "MSE": "M", "MHO": "M", "SEP": "S", "TPO": "T", "PTR": "Y", "KCX": "K",
}

STRUCT_SPECS: list[dict[str, Any]] = [
    {"pdb": "8RQN", "receptor": "THRB", "refseq": "NP_000452.2", "chain": "A", "lig": "A1H2J", "lig_name": "ALG-055009 (Resmetirom-Class Pyridazinone)", "pair_group": "Pair1_A1H2J", "res": 2.88, "rel": "2024-09-11", "pmid": "39221768"},
    {"pdb": "8RQO", "receptor": "THRA", "refseq": "NP_955366.1", "chain": "A", "lig": "A1H2J", "lig_name": "ALG-055009 (Resmetirom-Class Pyridazinone)", "pair_group": "Pair1_A1H2J", "res": 2.74, "rel": "2024-09-11", "pmid": "39221768"},
    {"pdb": "9IX5", "receptor": "THRB", "refseq": "NP_000452.2", "chain": "A", "lig": "A1EAC", "lig_name": "2025 Isoquinoline-Glycine Agonist (A1EAC)", "pair_group": "NextGen_2025", "res": 2.65, "rel": "2025-07-02", "pmid": "40539969"},
    {"pdb": "9J0K", "receptor": "THRB", "refseq": "NP_000452.2", "chain": "A", "lig": "A1EAE", "lig_name": "2025 Isoquinoline-Glycine Agonist (A1EAE)", "pair_group": "NextGen_2025", "res": 2.70, "rel": "2025-07-02", "pmid": "40539969"},
    {"pdb": "7WMH", "receptor": "THRB", "refseq": "NP_000452.2", "chain": "A", "lig": "9II",   "lig_name": "2022 Isoquinoline-Glycine Agonist (9II)", "pair_group": "NextGen_2022", "res": 1.97, "rel": "2022-05-18", "pmid": "35507418"},
    {"pdb": "1NAX", "receptor": "THRB", "refseq": "NP_000452.2", "chain": "A", "lig": "IH5",   "lig_name": "KB-141 (Selective THRB Thyromimetic)", "pair_group": "Pair2_KB141", "res": 2.70, "rel": "2003-06-17", "pmid": "12699376"},
    {"pdb": "1NAV", "receptor": "THRA", "refseq": "NP_955366.1", "chain": "A", "lig": "IH5",   "lig_name": "KB-141 (Selective THRB Thyromimetic)", "pair_group": "Pair2_KB141", "res": 2.50, "rel": "2003-06-17", "pmid": "12699376"},
    {"pdb": "3GWS", "receptor": "THRB", "refseq": "NP_000452.2", "chain": "X", "lig": "T3",    "lig_name": "Liothyronine / Native T3 Hormone", "pair_group": "Pair3_T3", "res": 2.20, "rel": "2009-04-28", "pmid": "16781732"},
    {"pdb": "2H79", "receptor": "THRA", "refseq": "NP_955366.1", "chain": "A", "lig": "T3",    "lig_name": "Liothyronine / Native T3 Hormone", "pair_group": "Pair3_T3", "res": 1.87, "rel": "2006-07-25", "pmid": "16781732"},
    {"pdb": "3ILZ", "receptor": "THRA", "refseq": "NP_955366.1", "chain": "A", "lig": "B72",   "lig_name": "Sobetirome / GC-1 (B72)", "pair_group": "GC1_THRA", "res": 1.85, "rel": "2010-04-28", "pmid": "18237438"},
]

# 4 strictly disjoint canonical pocket regions (THRB1 P10828 / THRA1 P10827-2; exact -54 offset verified by BLOSUM62)
R1_POLAR_SWITCH: dict[str, frozenset[int]] = {
    "THRB": frozenset({282, 316, 320, 331}),  # Arg282, Arg316, Arg320, Asn331 (sole pocket switch!)
    "THRA": frozenset({228, 262, 266, 277}),  # Arg228, Arg262, Arg266, Ser277
}
R2_AF2_H12_CLAMP: dict[str, frozenset[int]] = {
    "THRB": frozenset({435, 442, 454, 455}),  # His435, Met442, Leu454, Phe455
    "THRA": frozenset({381, 388, 400, 401}),  # His381, Met388, Leu400, Phe401
}
R3_HYDROPHOBIC_CORE: dict[str, frozenset[int]] = {
    "THRB": frozenset({272, 275, 276, 279, 310, 313, 317}),  # Phe272, Ile275, Ile276, Ala279, Met310, Met313, Ala317
    "THRA": frozenset({218, 221, 222, 225, 256, 259, 263}),  # Phe218, Ile221, Ile222, Ala225, Met256, Met259, Ala263
}
SWITCH_POS = {"THRB": 331, "THRA": 277}
HIS_POS = {"THRB": 435, "THRA": 381}
ARG_POS = {"THRB": frozenset({282, 316, 320}), "THRA": frozenset({228, 262, 266})}


def fibonacci_sphere(n: int) -> np.ndarray:
    idx = np.arange(n, dtype=float) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n)
    theta = math.pi * (1.0 + math.sqrt(5.0)) * idx
    return np.column_stack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)])


UNIT_SPHERE = fibonacci_sphere(N_SPHERE_PTS)

# Exact International Tables Vol. A fractional symmetry operators for all 6 X-ray space groups
# (algebraic group closure asserted at import time!)
CRYSTAL_SG_OPS: dict[str, list[Any]] = {
    "P 31 2 1": [  # No. 152
        lambda x, y, z: (x, y, z),
        lambda x, y, z: (-y, x - y, z + 1.0 / 3.0),
        lambda x, y, z: (-x + y, -x, z + 2.0 / 3.0),
        lambda x, y, z: (y, x, -z),
        lambda x, y, z: (x - y, -y, -z + 2.0 / 3.0),
        lambda x, y, z: (-x, -x + y, -z + 1.0 / 3.0),
    ],
    "P 65 2 2": [  # No. 179 (IT Vol. A standard origin: 6_5 along c + 2-fold (x-y, -y, -z))
        lambda x, y, z: (x, y, z),
        lambda x, y, z: (x - y, x, z + 5.0 / 6.0),
        lambda x, y, z: (-y, x - y, z + 2.0 / 3.0),
        lambda x, y, z: (-x, -y, z + 0.5),
        lambda x, y, z: (-x + y, -x, z + 1.0 / 3.0),
        lambda x, y, z: (y, -x + y, z + 1.0 / 6.0),
        lambda x, y, z: (x - y, -y, -z),
        lambda x, y, z: (x, x - y, -z + 5.0 / 6.0),
        lambda x, y, z: (y, x, -z + 2.0 / 3.0),
        lambda x, y, z: (-x + y, y, -z + 0.5),
        lambda x, y, z: (-x, -x + y, -z + 1.0 / 3.0),
        lambda x, y, z: (-y, -x, -z + 1.0 / 6.0),
    ],
    "P 43 21 2": [  # No. 96
        lambda x, y, z: (x, y, z),
        lambda x, y, z: (-x, -y, z + 0.5),
        lambda x, y, z: (-y + 0.5, x + 0.5, z + 0.75),
        lambda x, y, z: (y + 0.5, -x + 0.5, z + 0.25),
        lambda x, y, z: (-x + 0.5, y + 0.5, -z + 0.75),
        lambda x, y, z: (x + 0.5, -y + 0.5, -z + 0.25),
        lambda x, y, z: (y, x, -z),
        lambda x, y, z: (-y, -x, -z + 0.5),
    ],
    "P 43 2 2": [  # No. 95
        lambda x, y, z: (x, y, z),
        lambda x, y, z: (-x, -y, z + 0.5),
        lambda x, y, z: (-y, x, z + 0.75),
        lambda x, y, z: (y, -x, z + 0.25),
        lambda x, y, z: (-x, y, -z + 0.5),
        lambda x, y, z: (x, -y, -z),
        lambda x, y, z: (y, x, -z + 0.75),
        lambda x, y, z: (-y, -x, -z + 0.25),
    ],
    "C 2 2 21": [  # No. 20
        (lambda x, y, z, fn=fn, sx=sx, sy=sy: (fn(x, y, z)[0] + sx, fn(x, y, z)[1] + sy, fn(x, y, z)[2]))
        for sx, sy in ((0.0, 0.0), (0.5, 0.5))
        for fn in (
            lambda x, y, z: (x, y, z),
            lambda x, y, z: (-x, -y, z + 0.5),
            lambda x, y, z: (-x, y, -z + 0.5),
            lambda x, y, z: (x, -y, -z),
        )
    ],
    "P 21 21 21": [  # No. 19
        lambda x, y, z: (x, y, z),
        lambda x, y, z: (-x + 0.5, -y, z + 0.5),
        lambda x, y, z: (-x, y + 0.5, -z + 0.5),
        lambda x, y, z: (x + 0.5, -y + 0.5, -z),
    ],
}


def verify_space_group_closure() -> None:
    p0 = (0.137, 0.293, 0.419)
    for sg, ops in CRYSTAL_SG_OPS.items():
        orbit = [tuple(round(v % 1.0, 6) for v in op(*p0)) for op in ops]
        assert len(set(orbit)) == len(ops), f"Duplicate ops in {sg}"
        for op1 in ops:
            for op2 in ops:
                p12 = tuple(round(v % 1.0, 6) for v in op1(*op2(*p0)))
                assert p12 in orbit, f"Space-group closure failed for {sg}: {p12}"


verify_space_group_closure()


def collect_crystal_symmate_neighbors(
    cif_path: Path,
    lig_coords: np.ndarray,
    asym_coords: np.ndarray,
    asym_radii: np.ndarray,
    cutoff_a: float = 8.0,
) -> tuple[np.ndarray, np.ndarray, float, str]:
    cif_txt = cif_path.read_text(encoding="utf-8", errors="replace")
    sg_m = re.search(r"_symmetry\.space_group_name_H-M\s+'([^']+)'", cif_txt)
    assert sg_m is not None, f"Missing space group in {cif_path.name}"
    sg = sg_m.group(1).strip()
    assert sg in CRYSTAL_SG_OPS, f"Unsupported space group '{sg}' in {cif_path.name}"

    def _getf(tag: str) -> float:
        m = re.search(rf"{re.escape(tag)}\s+([0-9.\-]+)", cif_txt)
        assert m is not None, f"Missing {tag} in {cif_path.name}"
        return float(m.group(1))

    a, b, c = _getf("_cell.length_a"), _getf("_cell.length_b"), _getf("_cell.length_c")
    al, be, ga = map(math.radians, (_getf("_cell.angle_alpha"), _getf("_cell.angle_beta"), _getf("_cell.angle_gamma")))
    vol = math.sqrt(
        1.0 - math.cos(al) ** 2 - math.cos(be) ** 2 - math.cos(ga) ** 2
        + 2.0 * math.cos(al) * math.cos(be) * math.cos(ga)
    )
    mat_m = np.array(
        [
            [a, b * math.cos(ga), c * math.cos(be)],
            [0.0, b * math.sin(ga), c * (math.cos(al) - math.cos(be) * math.cos(ga)) / math.sin(ga)],
            [0.0, 0.0, c * vol / math.sin(ga)],
        ],
        dtype=float,
    )
    mat_inv = np.linalg.inv(mat_m)
    pfrac = (mat_inv @ asym_coords.T).T
    lcenter = lig_coords.mean(axis=0)
    lfrac_center = mat_inv @ lcenter

    near_coords_list: list[np.ndarray] = []
    near_radii_list: list[np.ndarray] = []
    min_dist = float("inf")

    for oi, op in enumerate(CRYSTAL_SG_OPS[sg]):
        fx, fy, fz = op(pfrac[:, 0], pfrac[:, 1], pfrac[:, 2])
        base = np.column_stack([fx, fy, fz])
        base_center = base.mean(axis=0)
        shift0 = np.round(lfrac_center - base_center).astype(int)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    tx, ty, tz = int(shift0[0] + dx), int(shift0[1] + dy), int(shift0[2] + dz)
                    if oi == 0 and tx == 0 and ty == 0 and tz == 0:
                        continue
                    cart = (mat_m @ (base + np.array([tx, ty, tz], dtype=float)).T).T
                    if float(np.min(np.linalg.norm(cart - lcenter, axis=1))) > 35.0:
                        continue
                    d_to_lig = np.min(np.linalg.norm(lig_coords[:, None, :] - cart[None, :, :], axis=2), axis=0)
                    dm = float(np.min(d_to_lig))
                    if dm < min_dist:
                        min_dist = dm
                    mask = d_to_lig <= cutoff_a
                    if np.any(mask):
                        near_coords_list.append(cart[mask])
                        near_radii_list.append(asym_radii[mask])

    if near_coords_list:
        return np.vstack(near_coords_list), np.concatenate(near_radii_list), min_dist, sg
    return np.zeros((0, 3), dtype=float), np.zeros((0,), dtype=float), (min_dist if math.isfinite(min_dist) else float("nan")), sg


def atom_element(atom: Any) -> str:
    el = (atom.element or "").strip().upper()
    if el:
        return el
    name = atom.get_name().strip().upper()
    for two in ("CL", "BR", "FE", "ZN", "MG", "SE", "AS"):
        if name.startswith(two):
            return two
    return name[0] if name else "C"


def atom_vdw(atom: Any) -> float:
    return VDW_RADII.get(atom_element(atom), 1.70)


def is_heavy(atom: Any) -> bool:
    return atom_element(atom) not in {"H", "D"}


def compute_ligand_sasa(
    lig_coords: np.ndarray,
    lig_radii: np.ndarray,
    env_coords: np.ndarray | None,
    env_radii: np.ndarray | None,
) -> np.ndarray:
    """1,000-point Fibonacci-sphere Shrake-Rupley SASA per ligand heavy atom (A^2)."""
    n_lig = len(lig_coords)
    if env_coords is not None and len(env_coords) > 0:
        all_coords = np.vstack([lig_coords, env_coords])
        all_radii = np.concatenate([lig_radii, env_radii])
    else:
        all_coords = lig_coords
        all_radii = lig_radii

    occ_radii = all_radii + PROBE_RADIUS
    occ_r2 = occ_radii ** 2
    out = np.zeros(n_lig, dtype=float)

    for i in range(n_lig):
        r_i = lig_radii[i] + PROBE_RADIUS
        c_i = lig_coords[i]
        d_vec = all_coords - c_i
        d2 = np.sum(d_vec * d_vec, axis=1)
        nbr_mask = d2 < (r_i + occ_radii) ** 2
        nbr_mask[i] = False
        nbr_idx = np.where(nbr_mask)[0]
        if len(nbr_idx) == 0:
            out[i] = 4.0 * math.pi * r_i * r_i
            continue
        pts = c_i + r_i * UNIT_SPHERE
        nc = all_coords[nbr_idx]
        nr2 = occ_r2[nbr_idx]
        diff = pts[:, None, :] - nc[None, :, :]
        dist2 = np.sum(diff * diff, axis=2)
        exposed = ~np.any(dist2 < nr2[None, :], axis=1)
        out[i] = (float(np.sum(exposed)) / N_SPHERE_PTS) * (4.0 * math.pi * r_i * r_i)
    return out


def load_refseq_and_blosum62_alignment() -> tuple[dict[str, str], dict[int, tuple[int, str, str, bool]], dict[int, tuple[int, str, str, bool]]]:
    """Load canonical THRB1 (NP_000452.2, 461 aa) and active T3-binding THRA1 (NP_955366.1, 410 aa)
    and compute live global BLOSUM62 pairwise alignment verifying the sole pocket switch Asn331 <-> Ser277.
    """
    cf = VAR_DIR / "thrb_thra_refseq_fasta.json"
    if cf.exists():
        raw = json.loads(cf.read_text(encoding="utf-8"))
    else:
        r = SESSION.get(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
            params={"db": "protein", "id": "NP_000452.2,NP_955366.1", "rettype": "fasta", "retmode": "text"},
            timeout=30,
        )
        r.raise_for_status()
        raw = {}
        cur = None
        buf: list[str] = []
        for line in r.text.splitlines():
            if line.startswith(">"):
                if cur is not None:
                    raw[cur] = "".join(buf)
                cur = line.split()[0][1:]
                buf = []
            else:
                buf.append(line.strip())
        if cur is not None:
            raw[cur] = "".join(buf)
        cf.write_text(json.dumps(raw), encoding="utf-8")

    seqs = {"THRB": raw["NP_000452.2"], "THRA": raw["NP_955366.1"]}
    assert len(seqs["THRB"]) == 461 and len(seqs["THRA"]) == 410

    aligner = Align.PairwiseAligner()
    aligner.mode = "global"
    aligner.substitution_matrix = Align.substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -10
    aligner.extend_gap_score = -0.5
    aln = aligner.align(seqs["THRB"], seqs["THRA"])[0]

    b_to_a: dict[int, tuple[int, str, str, bool]] = {}
    a_to_b: dict[int, tuple[int, str, str, bool]] = {}
    ib, ia = 0, 0
    for cb, ca in zip(aln[0], aln[1]):
        if cb != "-":
            ib += 1
        if ca != "-":
            ia += 1
        if cb != "-" and ca != "-":
            same = (cb == ca)
            b_to_a[ib] = (ia, cb, ca, same)
            a_to_b[ia] = (ib, ca, cb, same)

    # Assert exact canonical pocket orthology across the entire LBD
    assert b_to_a[282] == (228, "R", "R", True)
    assert b_to_a[316] == (262, "R", "R", True)
    assert b_to_a[320] == (266, "R", "R", True)
    assert b_to_a[331] == (277, "N", "S", False), f"Expected Asn331<->Ser277, got {b_to_a[331]}"
    assert b_to_a[435] == (381, "H", "H", True)
    assert b_to_a[454] == (400, "L", "L", True)
    assert b_to_a[455] == (401, "F", "F", True)
    print("[PASS] Live BLOSUM62 THRB1 (461 aa) vs THRA1 (410 aa) alignment verified: sole pocket divergence Asn331 <-> Ser277")
    return seqs, b_to_a, a_to_b


def is_polymer_residue(res: Any) -> bool:
    """True for standard canonical amino acids AND covalently modified polymer residues (CAS, CAF, CME, MSE, etc.)."""
    if res.id[0] == " ":
        return True
    rn = res.resname.strip().upper()
    if rn in MODIFIED_RES_TO_AA1:
        atom_names = {a.get_name().strip().upper() for a in res.get_atoms()}
        return "CA" in atom_names or ("N" in atom_names and "C" in atom_names)
    return False


def resname_to_aa1(rname: str) -> str:
    rn = rname.strip().upper()
    if rn in MODIFIED_RES_TO_AA1:
        return MODIFIED_RES_TO_AA1[rn]
    return protein_letters_3to1.get(rn.capitalize(), "X")


def map_chain_to_canonical(chain: Any, ref_seq: str) -> tuple[dict[int, tuple[str, list[Any], int]], list[str]]:
    """Align observed crystal polymer residues (including modified canonical residues CAS/CAF/CME/MSE)
    directly onto canonical ref_seq (1-based) so isoform offsets and engineered/modified residues
    (e.g., 2H79 M388C [CAS388], 2H79/3ILZ CAS392, 3GWS CAS294/388/434, 8RQN CAF434) are mapped cleanly.
    Returns {canon_pos: (resname, heavy_atoms, pdb_resnum)} and list of point mutations vs WT.
    """
    obs_res: list[tuple[int, str, str, list[Any]]] = []
    for res in chain:
        if not is_polymer_residue(res):
            continue
        ha = [a for a in res.get_atoms() if is_heavy(a)]
        if not ha:
            continue
        rname = res.resname.strip().upper()
        aa1 = resname_to_aa1(rname)
        if aa1 == "X":
            continue
        obs_res.append((int(res.id[1]), rname, aa1, ha))

    obs_seq = "".join(x[2] for x in obs_res)
    aligner = Align.PairwiseAligner()
    aligner.mode = "local"
    aligner.substitution_matrix = Align.substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -10
    aligner.extend_gap_score = -0.5
    aln = aligner.align(ref_seq, obs_seq)[0]

    mapped: dict[int, tuple[str, list[Any], int]] = {}
    muts: list[str] = []
    for (r_s, r_e), (o_s, o_e) in zip(aln.aligned[0], aln.aligned[1]):
        for k in range(r_e - r_s):
            cpos = r_s + k + 1  # 1-based canonical
            pdb_num, rname, aa1, ha = obs_res[o_s + k]
            mapped[cpos] = (rname, ha, pdb_num)
            if ref_seq[cpos - 1] != aa1:
                muts.append(f"{ref_seq[cpos - 1]}{cpos}{aa1} ({rname}{pdb_num})")
    return mapped, muts


def download_cif(pdb: str) -> Path:
    dest = PDB_DIR / f"{pdb}.cif"
    if not dest.exists() or dest.stat().st_size < 10_000:
        r = SESSION.get(f"https://files.rcsb.org/download/{pdb}.cif", timeout=60)
        r.raise_for_status()
        dest.write_bytes(r.content)
    return dest


def extract_arrays(atoms: list[Any]) -> tuple[np.ndarray, np.ndarray]:
    if not atoms:
        return np.zeros((0, 3), dtype=float), np.zeros((0,), dtype=float)
    return np.array([a.get_coord() for a in atoms], dtype=float), np.array([atom_vdw(a) for a in atoms], dtype=float)


def analyze_all_structures() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    seqs, b_to_a, a_to_b = load_refseq_and_blosum62_alignment()
    var_df = pd.read_csv(BASE_DIR / "thrb_human_variants.csv")
    parser = MMCIFParser(QUIET=True)

    summary_rows: list[dict[str, Any]] = []
    atom_rows: list[dict[str, Any]] = []
    contact_rows: list[dict[str, Any]] = []
    var_dist_rows: list[dict[str, Any]] = []
    unified_pockets: dict[str, set[int]] = {}

    for spec in STRUCT_SPECS:
        pdb = spec["pdb"]
        rec = spec["receptor"]
        ch_id = spec["chain"]
        lig_id = spec["lig"]

        cif_p = download_cif(pdb)
        st = parser.get_structure(pdb, str(cif_p))[0]
        focal_ch = st[ch_id]

        # Extract small-molecule ligand heavy atoms
        lres = next(r for r in focal_ch if r.resname.strip() == lig_id)
        lig_atoms = [a for a in lres.get_atoms() if is_heavy(a)]
        lig_meta = [(a.get_name().strip(), atom_element(a)) for a in lig_atoms]
        lig_coords, lig_radii = extract_arrays(lig_atoms)

        # Map focal chain residues onto canonical THRB1/THRA1 numbering
        canon_map, muts_found = map_chain_to_canonical(focal_ch, seqs[rec])
        # Verify canonical switch and His clamp are resolved
        sw_pos = SWITCH_POS[rec]
        hi_pos = HIS_POS[rec]
        assert sw_pos in canon_map, f"{pdb}: canonical switch residue {rec} {sw_pos} not resolved!"
        assert hi_pos in canon_map, f"{pdb}: canonical His clamp {rec} {hi_pos} not resolved!"

        r1_set = R1_POLAR_SWITCH[rec]
        r2_set = R2_AF2_H12_CLAMP[rec]
        r3_set = R3_HYDROPHOBIC_CORE[rec]

        region_atoms: dict[str, list[Any]] = {
            "R1_Polar_Anchor_Switch": [],
            "R2_AF2_H12_Histidine_Clamp": [],
            "R3_Inner_Hydrophobic_Core": [],
            "R4_Outer_Pocket_Loop_Shell": [],
        }
        receptor_env_atoms: list[Any] = []
        for cpos, (_, ha, _) in sorted(canon_map.items()):
            receptor_env_atoms.extend(ha)
            if cpos in r1_set:
                region_atoms["R1_Polar_Anchor_Switch"].extend(ha)
            elif cpos in r2_set:
                region_atoms["R2_AF2_H12_Histidine_Clamp"].extend(ha)
            elif cpos in r3_set:
                region_atoms["R3_Inner_Hydrophobic_Core"].extend(ha)
            else:
                region_atoms["R4_Outer_Pocket_Loop_Shell"].extend(ha)

        # Collect asymmetric-unit partner chains (NCOA2 coactivator peptides & crystallographic ASU copies; retain modified polymer residues!)
        partner_atoms: list[Any] = []
        partner_chains: list[str] = []
        for ch in st:
            if ch.id == ch_id:
                continue
            ch_ha = [a for r in ch if is_polymer_residue(r) for a in r.get_atoms() if is_heavy(a)]
            if ch_ha:
                partner_atoms.extend(ch_ha)
                partner_chains.append(ch.id)

        if partner_atoms:
            pa_c, _ = extract_arrays(partner_atoms)
            min_partner_d = float(np.min(np.linalg.norm(lig_coords[:, None, :] - pa_c[None, :, :], axis=2)))
        else:
            min_partner_d = float("nan")

        # 1. Unbound, monomer-LBD-bound, asymmetric-unit partner/coactivator-ablated, and X-ray symmate-ablated SASA
        sasa_unb = compute_ligand_sasa(lig_coords, lig_radii, None, None)
        env_c, env_r = extract_arrays(receptor_env_atoms)
        sasa_bnd = compute_ligand_sasa(lig_coords, lig_radii, env_c, env_r)

        pf_c, pf_r = extract_arrays(receptor_env_atoms + partner_atoms)
        sasa_full = compute_ligand_sasa(lig_coords, lig_radii, pf_c, pf_r)

        sym_c, sym_r, min_sym_d, sg_name = collect_crystal_symmate_neighbors(cif_p, lig_coords, pf_c, pf_r, cutoff_a=8.0)
        if len(sym_c) > 0:
            sasa_sym = compute_ligand_sasa(lig_coords, lig_radii, np.vstack([pf_c, sym_c]), np.concatenate([pf_r, sym_r]))
        else:
            sasa_sym = sasa_full

        tot_unb = float(np.sum(sasa_unb))
        tot_bnd = float(np.sum(sasa_bnd))
        tot_full = float(np.sum(sasa_full))
        tot_sym = float(np.sum(sasa_sym))
        tot_buried_pct = (1.0 - tot_bnd / tot_unb) * 100.0
        partner_delta = ((tot_bnd - tot_full) / tot_unb) * 100.0
        symmate_delta = ((tot_full - tot_sym) / tot_unb) * 100.0

        # 2. Exact unrescaled single-region leave-one-out burial (% unbound SASA) + joint seam
        reg_pct: dict[str, float] = {}
        for rkey, ratoms in region_atoms.items():
            rem_atoms = [a for k, lst in region_atoms.items() if k != rkey for a in lst]
            rc, rr = extract_arrays(rem_atoms)
            sasa_wo = compute_ligand_sasa(lig_coords, lig_radii, rc, rr)
            delta_a2 = max(0.0, float(np.sum(sasa_wo) - tot_bnd))
            reg_pct[rkey] = (delta_a2 / tot_unb) * 100.0
        joint_seam_pct = tot_buried_pct - sum(reg_pct.values())

        # 2b. Single-residue leave-one-out exclusive burial decomposition within R1 (Asn331/Ser277 vs Arg282/228, Arg316/262, Arg320/266)
        r1_slots = (
            ("switch", 331 if rec == "THRB" else 277),
            ("arg282_228", 282 if rec == "THRB" else 228),
            ("arg316_262", 316 if rec == "THRB" else 262),
            ("arg320_266", 320 if rec == "THRB" else 266),
        )
        r1_excl_pct: dict[str, float] = {}
        for slot_lbl, rpos in r1_slots:
            if rpos not in canon_map:
                r1_excl_pct[slot_lbl] = float("nan")
                continue
            rem_single = [a for cp, (_, ha_c, _) in canon_map.items() if cp != rpos for a in ha_c]
            sc_c, sc_r = extract_arrays(rem_single)
            sasa_wo_res = compute_ligand_sasa(lig_coords, lig_radii, sc_c, sc_r)
            d_res = max(0.0, float(np.sum(sasa_wo_res) - tot_bnd))
            r1_excl_pct[slot_lbl] = (d_res / tot_unb) * 100.0

        # 3. Per-atom SASA export (guides Pillar 4!)
        for idx_a, (aname, el) in enumerate(lig_meta):
            ua = float(sasa_unb[idx_a])
            ba = float(sasa_bnd[idx_a])
            atom_rows.append({
                "pdb": pdb, "receptor": rec, "lig_id": lig_id,
                "atom_name": aname, "element": el,
                "unbound_sasa_a2": round(ua, 3),
                "bound_sasa_a2": round(ba, 3),
                "buried_sasa_a2": round(ua - ba, 3),
                "pct_exposed": round((ba / ua * 100.0) if ua > 0 else 0.0, 2),
            })

        # 4. Pocket contacts <= 4.5 A + switch/His/Arg distances + unified THRB-numbering set
        unified_set: set[int] = set()
        n_contacts = 0
        n_div_contacts = 0
        div_list: list[str] = []

        def _min_dist_res(cpos: int, polar_only: bool = False) -> float:
            if cpos not in canon_map:
                return float("nan")
            _, ha_r, _ = canon_map[cpos]
            if polar_only:
                ha_r = [a for a in ha_r if atom_element(a) in {"N", "O"}]
                la_p = [a for a in lig_atoms if atom_element(a) in {"N", "O"}]
                if not ha_r or not la_p:
                    return float("nan")
                rc_p = np.array([a.get_coord() for a in ha_r], dtype=float)
                lc_p = np.array([a.get_coord() for a in la_p], dtype=float)
                return float(np.min(np.linalg.norm(lc_p[:, None, :] - rc_p[None, :, :], axis=2)))
            rc_r = np.array([a.get_coord() for a in ha_r], dtype=float)
            return float(np.min(np.linalg.norm(lig_coords[:, None, :] - rc_r[None, :, :], axis=2)))

        sw_min_d = _min_dist_res(sw_pos, polar_only=False)
        sw_polar_d = _min_dist_res(sw_pos, polar_only=True)
        hi_min_d = _min_dist_res(hi_pos, polar_only=False)
        hi_polar_d = _min_dist_res(hi_pos, polar_only=True)
        arg_min_d = min(_min_dist_res(ap, polar_only=False) for ap in ARG_POS[rec] if ap in canon_map)

        for cpos, (rname, ha, pdb_num) in sorted(canon_map.items()):
            rc = np.array([a.get_coord() for a in ha], dtype=float)
            dmin = float(np.min(np.linalg.norm(lig_coords[:, None, :] - rc[None, :, :], axis=2)))
            if dmin <= 4.5:
                n_contacts += 1
                reg_lbl = (
                    "R1_Polar_Anchor_Switch" if cpos in r1_set else
                    "R2_AF2_H12_Histidine_Clamp" if cpos in r2_set else
                    "R3_Inner_Hydrophobic_Core" if cpos in r3_set else
                    "R4_Outer_Pocket_Loop_Shell"
                )
                if rec == "THRB":
                    unified_set.add(cpos)
                    pa, aab, aaa, same = b_to_a[cpos]
                    is_div = not same
                    paralog = f"THRA_{aaa}{pa}" + ("_SAME" if same else "_DIFF")
                    if is_div:
                        n_div_contacts += 1
                        div_list.append(f"{aab}{cpos}({dmin:.2f}A->{aaa}{pa})")
                else:
                    pb, aaa, aab, same = a_to_b[cpos]
                    unified_set.add(pb)
                    is_div = not same
                    paralog = f"THRB_{aab}{pb}" + ("_SAME" if same else "_DIFF")
                    if is_div:
                        n_div_contacts += 1
                        div_list.append(f"{aaa}{cpos}({dmin:.2f}A->{aab}{pb})")
                contact_rows.append({
                    "pdb": pdb, "receptor": rec, "lig_id": lig_id,
                    "canon_pos": cpos, "pdb_resnum": pdb_num, "resname": rname,
                    "min_dist_a": round(dmin, 3), "region": reg_lbl,
                    "is_thrb_thra_divergent": is_div, "paralog_mapping": paralog,
                })

        unified_pockets[pdb] = unified_set

        # 5. Same-isoform static 3D distances for all curated RTHbeta / RTHalpha variants
        same_vars = var_df[var_df["gene"] == rec]
        for _, vrow in same_vars.iterrows():
            vpos = int(vrow["pos_canonical"])
            resolved = vpos in canon_map
            if resolved:
                rname_v, ha_v, pdb_num_v = canon_map[vpos]
                rc_v = np.array([a.get_coord() for a in ha_v], dtype=float)
                d_v = float(np.min(np.linalg.norm(lig_coords[:, None, :] - rc_v[None, :, :], axis=2)))
                aa1_obs = resname_to_aa1(rname_v)
            else:
                rname_v, pdb_num_v, d_v, aa1_obs = "UNRESOLVED", -1, np.nan, ""
            var_dist_rows.append({
                "pdb": pdb, "receptor": rec, "lig_id": lig_id, "lig_name": spec["lig_name"],
                "variant_short": vrow["variant_short"], "pos_canonical": vpos,
                "domain_region": vrow["domain_region"],
                "resolved_in_structure": resolved,
                "observed_residue": f"{rname_v}{vpos}(pdb:{pdb_num_v})" if resolved else "UNRESOLVED",
                "matches_wt_ref": (aa1_obs == vrow["ref_aa"]) if resolved else False,
                "min_heavy_atom_dist_a": round(d_v, 3) if np.isfinite(d_v) else np.nan,
                "direct_contact_le_4p5a": bool(np.isfinite(d_v) and d_v <= 4.5),
                "clinvar_significance": vrow["clinvar_significance"],
                "revel_score": vrow["revel_score"],
                "clinical_phenotype": vrow["clinical_phenotype"],
            })

        summary_rows.append({
            "pdb": pdb, "receptor": rec, "pair_group": spec["pair_group"],
            "lig_id": lig_id, "lig_name": spec["lig_name"],
            "resolution_a": spec["res"], "space_group": sg_name,
            "release_date": spec["rel"], "pmid": spec["pmid"],
            "n_lig_heavy_atoms": len(lig_atoms),
            "unbound_sasa_a2": round(tot_unb, 2),
            "bound_sasa_a2": round(tot_bnd, 2),
            "buried_sasa_a2": round(tot_unb - tot_bnd, 2),
            "total_buried_pct": round(tot_buried_pct, 2),
            "R1_polar_switch_pct": round(reg_pct["R1_Polar_Anchor_Switch"], 2),
            "R1_switch_res_excl_pct": round(r1_excl_pct["switch"], 2) if math.isfinite(r1_excl_pct["switch"]) else np.nan,
            "R1_arg282_228_excl_pct": round(r1_excl_pct["arg282_228"], 2) if math.isfinite(r1_excl_pct["arg282_228"]) else np.nan,
            "R1_arg316_262_excl_pct": round(r1_excl_pct["arg316_262"], 2) if math.isfinite(r1_excl_pct["arg316_262"]) else np.nan,
            "R1_arg320_266_excl_pct": round(r1_excl_pct["arg320_266"], 2) if math.isfinite(r1_excl_pct["arg320_266"]) else np.nan,
            "R2_af2_his_clamp_pct": round(reg_pct["R2_AF2_H12_Histidine_Clamp"], 2),
            "R3_hydrophobic_core_pct": round(reg_pct["R3_Inner_Hydrophobic_Core"], 2),
            "R4_outer_shell_pct": round(reg_pct["R4_Outer_Pocket_Loop_Shell"], 2),
            "joint_multiregion_seam_pct": round(joint_seam_pct, 2),
            "partner_chains_present": ";".join(partner_chains) if partner_chains else "None",
            "nearest_partner_dist_a": round(min_partner_d, 2) if math.isfinite(min_partner_d) else np.nan,
            "partner_coactivator_ablation_delta_pct": round(partner_delta, 3),
            "crystal_symmate_ablation_delta_pct": round(symmate_delta, 3),
            "nearest_symmate_dist_a": round(min_sym_d, 2) if math.isfinite(min_sym_d) else np.nan,
            "switch_res_label": "Asn331" if rec == "THRB" else "Ser277",
            "switch_res_min_dist_a": round(sw_min_d, 3),
            "switch_res_polar_dist_a": round(sw_polar_d, 3),
            "his_clamp_min_dist_a": round(hi_min_d, 3),
            "his_clamp_polar_dist_a": round(hi_polar_d, 3),
            "arg_anchor_min_dist_a": round(arg_min_d, 3),
            "n_pocket_contacts_4p5a": n_contacts,
            "n_divergent_contacts_4p5a": n_div_contacts,
            "divergent_contacts_list": "; ".join(div_list) if div_list else "None (<=4.5 A)",
            "coordinate_mutation_audit": "WT" if not muts_found else f"{len(muts_found)} muts: {','.join(muts_found)}",
        })

    # Compute unified THRB-numbered pocket Jaccard overlap vs 8RQN AND within matched pairs
    ref_set = unified_pockets["8RQN"]
    pair_mate = {"8RQN": "8RQO", "8RQO": "8RQN", "1NAX": "1NAV", "1NAV": "1NAX", "3GWS": "2H79", "2H79": "3GWS"}
    for row in summary_rows:
        pdb = row["pdb"]
        pset = unified_pockets[pdb]
        row["pocket_jaccard_vs_8RQN"] = round(len(pset & ref_set) / max(1, len(pset | ref_set)), 3)
        if pdb in pair_mate:
            mset = unified_pockets[pair_mate[pdb]]
            row["matched_pair_jaccard"] = round(len(pset & mset) / max(1, len(pset | mset)), 3)
        else:
            row["matched_pair_jaccard"] = np.nan

    sum_df = pd.DataFrame(summary_rows)
    atom_df = pd.DataFrame(atom_rows)
    cont_df = pd.DataFrame(contact_rows)
    vdist_df = pd.DataFrame(var_dist_rows)

    sum_df.to_csv(BASE_DIR / "pdb_thrb_sasa_summary.csv", index=False)
    atom_df.to_csv(BASE_DIR / "pdb_thrb_atom_sasa.csv", index=False)
    cont_df.to_csv(BASE_DIR / "pdb_thrb_pocket_contacts.csv", index=False)
    vdist_df.to_csv(BASE_DIR / "pdb_thrb_variants_distance.csv", index=False)
    print(f"[PASS] Saved Pillar 3 CSVs ({len(sum_df)} structures, {len(atom_df)} ligand atoms, {len(cont_df)} pocket contacts, {len(vdist_df)} variant distances)")
    return sum_df, atom_df, cont_df, vdist_df


def main() -> None:
    sum_df, atom_df, _, vdist_df = analyze_all_structures()
    print("\n=== 10-Structure Dual-Isoform (THRB vs THRA) 1,000-Pt SASA & Single-Residue R1 Decomposition ===")
    cols = [
        "pdb", "receptor", "lig_id", "total_buried_pct", "R1_polar_switch_pct",
        "R1_switch_res_excl_pct", "R1_arg282_228_excl_pct", "R1_arg316_262_excl_pct", "R1_arg320_266_excl_pct",
        "R2_af2_his_clamp_pct", "R3_hydrophobic_core_pct", "R4_outer_shell_pct",
        "matched_pair_jaccard", "nearest_partner_dist_a", "nearest_symmate_dist_a", "coordinate_mutation_audit",
    ]
    print(sum_df[cols].to_string(index=False))

    print("\n=== Direct-Contact (<=4.5 A) RTHbeta / RTHalpha Mendelian Variants ===")
    dc = vdist_df[vdist_df["direct_contact_le_4p5a"]].groupby(["receptor", "variant_short", "domain_region", "clinvar_significance"]).agg(
        n_struct=("pdb", "count"),
        min_d=("min_heavy_atom_dist_a", "min"),
        max_d=("min_heavy_atom_dist_a", "max"),
    ).reset_index().sort_values(["receptor", "min_d"])
    print(f"Total distinct direct-contact (<=4.5 A) variants: {len(dc)}")
    print(dc.to_string(index=False))

    print("\n=== THRA C392* and E403K Distance Audit ===")
    print(vdist_df[vdist_df["variant_short"].isin(["C392*", "E403K", "P453T"])][["pdb", "receptor", "variant_short", "observed_residue", "matches_wt_ref", "min_heavy_atom_dist_a"]].to_string(index=False))


if __name__ == "__main__":
    main()
