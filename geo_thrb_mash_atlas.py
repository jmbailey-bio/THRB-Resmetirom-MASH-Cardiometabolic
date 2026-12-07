"""Pillar 1: Thyroid Hormone Receptor Beta (THRB) & MASH Target Genetics,
2026 Pivotal Clinical Trials, Allele-Specific Human Mendelian Resistance
Variants (RTHbeta / RTHalpha), and Zero-Overlap Human MASH Liver vs.
Orthogonal Human Left-Ventricle Myocardium Transcriptomics Atlas.

Live-fetches and analyzes:
1. Fully paginated Open Targets Platform v4 GraphQL API (asserting fetched == total
   disease count for every target; absent associations strictly NaN) across 12
   thyroid/metabolic/fibrosis/transporter targets: THRB, THRA, DIO1, DIO2, NR1H4 (FXR),
   PPARG, PPARA, PNPLA3, HSD17B13, FGF21, SLCO1B1 (OATP1B1 statin/resmetirom DDI
   transporter), and ABCB11 (BSEP hepatotoxicity benchmark), across 7 verified MONDO
   disease ontologies: MASH (MONDO_0007027), cirrhosis of liver (MONDO_0005155),
   autosomal dominant thyroid hormone resistance (MONDO_0008569), hypothyroidism
   (MONDO_0005420), atrial fibrillation (MONDO_0004981), cholestasis (MONDO_0001751),
   and drug-induced liver injury (MONDO_0005359), plus gnomAD pLI/LOEUF and SM tractability.
2. Live ClinicalTrials.gov API v2 audit of 18 pivotal THRB and active-comparator MASH
   trials (MAESTRO-NASH, MAESTRO-NASH-OUTCOMES, MAESTRO-NAFLD-1, MAESTRO-NAFLD-OLE,
   MGL-3196-05, VOYAGE, HERALD [ALG-055009], ASC41-201, DUET [TERN-501], AKKA [eprotirome],
   ESSENCE, REGENERATE, SYNERGY-NASH, HARMONY, SYNCHRONY-Real-World, ENLIVEN, PIVENS,
   and Semaglutide-Combo-MASH), strictly separating ACTUAL vs. ESTIMATED enrollment.
3. Allele-specific curation of 20 human Mendelian coding variants across canonical
   THRB1 (P10828 / NP_000452.2, 461 aa; 12 RTHbeta variants spanning R1 polar anchor,
   hydrophobic pocket, and R2/Helix-12 AF-2 switch) and active T3-binding THRA1
   (P10827-2 / NP_955366.1, 410 aa; 8 RTHalpha variants including exact orthologous
   residues A263V, H381Y, R384C/H, and AF-2 E403K), verified against NCBI RefSeq /
   UniProt FASTA and MyVariant.info hg38 with embedded multiallelic allele-selection
   unit tests (THRB rs121918693 R320H vs R320L; THRB rs28933408 P453T vs P453S/A).
4. Zero-overlap multi-cohort human MASH liver vs. orthogonal human heart transcriptomics
   (N = 817 unique GSMs across 7 cohorts; strict 0 GSM overlap asserted):
   - Five independent MASH liver cohorts (4 Bulk RNA-seq + 1 Affymetrix GPL11532):
     * GSE126848 (Denmark; Bulk RNA-seq CPM; 16 NASH vs 14 healthy controls; n=30)
     * GSE162694 (MGH/Harvard, USA; Bulk RNA-seq CPM; 47 F2-F4 MASH vs 31 normal; n=78)
     * GSE130970 (VCU, USA; Bulk RNA-seq Salmon TPM; 25 F2-F4 MASH vs 7 steatosis=0/F0; n=32)
     * GSE213621 (Duke Univ., USA; Bulk RNA-seq TPM [FPKM-rescaled]; 202 F2-F4 MASH vs 69 Ctrl; n=271)
     * GSE48452 (Kiel, Germany; Affymetrix GPL11532 baseline biopsies excluding post-bariatric
       follow-ups; 17 baseline NASH vs 12 baseline Controls; n=29)
   - Two orthogonal human left-ventricle myocardium comparators (NEVER pooled into liver meta!):
     * GSE116250 (Univ. of Colorado Anschutz, USA; Bulk RNA-seq RPKM; 50 HF [37 DCM + 13 ICM] vs 14 non-failing; n=64)
     * GSE57338 (UPenn, USA; Affymetrix GPL11532 matching GSE48452 with identical probes 8085797/8007008; 177 HF vs 136 non-failing; n=313)
   Computes BOTH raw log2FC AND small-sample-corrected Hedges' g under DerSimonian-Laird (DL)
   and conservative Hartung-Knapp-Sidik-Jonkman (HKSJ, q* >= 1.0 floor) random-effects estimators
   with BH FDR across the 18-gene panel, plus 4-cohort RNA-seq-only sensitivity and leave-one-
   cohort-out (LOCO) sensitivity analyses across all 18 panel genes.

Tracked CSV outputs:
- thrb_genetics_trials_summary.csv
- thrb_human_variants.csv
- geo_thrb_cohort_audit.csv
- geo_thrb_expression_results.csv
"""

from __future__ import annotations

import gzip
import io
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from scipy import stats
from statsmodels.stats.multitest import multipletests

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / ".cache"
GEO_DIR = CACHE_DIR / "geo"
VAR_DIR = CACHE_DIR / "variants"
GEO_DIR.mkdir(parents=True, exist_ok=True)
VAR_DIR.mkdir(parents=True, exist_ok=True)

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "THRBMashAtlas/1.0 (academic)"})

# 18-gene thyroid hormone receptor, deiodinase, nuclear receptor, transporter & fibrosis panel
# (Symbol, Ensembl_ID, Entrez_ID, Pathway_Group)
GENE_PANEL: list[tuple[str, str, int, str]] = [
    ("THRB", "ENSG00000151090", 7068, "Thyroid_Receptor"),
    ("THRA", "ENSG00000126351", 7067, "Thyroid_Receptor"),
    ("DIO1", "ENSG00000211452", 1733, "Thyroid_Metabolism"),
    ("DIO2", "ENSG00000211448", 1734, "Thyroid_Metabolism"),
    ("DIO3", "ENSG00000197406", 1735, "Thyroid_Metabolism"),
    ("THRSP", "ENSG00000151365", 7069, "Thyroid_Metabolism"),
    ("CPT1A", "ENSG00000110090", 1374, "Beta_Oxidation"),
    ("PPARA", "ENSG00000186951", 5465, "Nuclear_Receptor"),
    ("NR1H4", "ENSG00000012504", 9971, "Nuclear_Receptor"),
    ("PPARG", "ENSG00000132170", 5468, "Nuclear_Receptor"),
    ("SLCO1B1", "ENSG00000134538", 10599, "Hepatic_Transporter"),
    ("ABCB11", "ENSG00000073734", 8647, "Hepatic_Transporter"),
    ("FGF21", "ENSG00000105550", 26291, "Metabolic_Hormone"),
    ("COL1A1", "ENSG00000108821", 1277, "ECM_Fibrosis"),
    ("COL3A1", "ENSG00000168542", 1281, "ECM_Fibrosis"),
    ("FN1", "ENSG00000115414", 2335, "ECM_Fibrosis"),
    ("TIMP1", "ENSG00000102265", 7076, "ECM_Fibrosis"),
    ("TGFB1", "ENSG00000105329", 7040, "ECM_Fibrosis"),
]
PANEL_SYMBOLS = [g[0] for g in GENE_PANEL]
SYMBOL_TO_ENSEMBL = {g[0]: g[1] for g in GENE_PANEL}
SYMBOL_TO_ENTREZ = {g[0]: g[2] for g in GENE_PANEL}
ENTREZ_TO_SYMBOL = {g[2]: g[0] for g in GENE_PANEL}
SYMBOL_TO_GROUP = {g[0]: g[3] for g in GENE_PANEL}

# 12 Open Targets metabolic / thyroid / fibrosis / transporter targets
OT_TARGETS: list[tuple[str, str, str]] = [
    ("THRB", "ENSG00000151090", "Thyroid Hormone Receptor Beta (Hepatic MASH Target)"),
    ("THRA", "ENSG00000126351", "Thyroid Hormone Receptor Alpha (Cardiac/Bone Off-Target)"),
    ("DIO1", "ENSG00000211452", "Type 1 Iodothyronine Deiodinase (Hepatic T4-to-T3 Activation)"),
    ("DIO2", "ENSG00000211448", "Type 2 Iodothyronine Deiodinase (Extrahepatic/Cardiac T3 Activation)"),
    ("NR1H4", "ENSG00000012504", "Farnesoid X Receptor / FXR (Obeticholic Acid Comparator Target)"),
    ("PPARG", "ENSG00000132170", "Peroxisome Proliferator-Activated Receptor Gamma (Pioglitazone Target)"),
    ("PPARA", "ENSG00000186951", "Peroxisome Proliferator-Activated Receptor Alpha (Beta-Oxidation Axis)"),
    ("PNPLA3", "ENSG00000100344", "Patatin-Like Phospholipase Domain Containing 3 (MASH Genetic Driver)"),
    ("HSD17B13", "ENSG00000170509", "Hydroxysteroid 17-Beta Dehydrogenase 13 (Protective MASH Modifier)"),
    ("FGF21", "ENSG00000105550", "Fibroblast Growth Factor 21 (Efruxifermin/Pegozafermin MASH Axis)"),
    ("SLCO1B1", "ENSG00000134538", "OATP1B1 Hepatic Uptake Transporter (Resmetirom-Statin DDI Mediator)"),
    ("ABCB11", "ENSG00000073734", "Bile Salt Export Pump / BSEP (Cholestatic DILI Benchmark)"),
]

OT_DISEASES: dict[str, tuple[str, str]] = {
    "MASH": ("MONDO_0007027", "metabolic dysfunction-associated steatohepatitis"),
    "CIRR": ("MONDO_0005155", "cirrhosis of liver"),
    "RTH": ("MONDO_0008569", "thyroid hormone resistance, generalized, autosomal dominant"),
    "HYPO": ("MONDO_0005420", "hypothyroidism"),
    "AFIB": ("MONDO_0004981", "atrial fibrillation"),
    "CHOL": ("MONDO_0001751", "cholestasis"),
    "DILI": ("MONDO_0005359", "drug-induced liver injury"),
}

# 18 pivotal clinical trials across THRB agonists and MASH active comparators
TRIAL_SPEC: list[tuple[str, str, str, str, str]] = [
    ("NCT03900429", "MAESTRO-NASH", "Resmetirom", "THRB Agonist", "Pivotal Ph3 MASH F1B-F3 biopsy trial (basis of Mar 2024 FDA approval; 966 primary histologic cohort; 1,759 total actual)"),
    ("NCT05500222", "MAESTRO-NASH-OUTCOMES", "Resmetirom", "THRB Agonist", "Confirmatory Ph3 outcomes trial in well-compensated MASH cirrhosis (estimated N=845)"),
    ("NCT04197479", "MAESTRO-NAFLD-1", "Resmetirom", "THRB Agonist", "Ph3 52-wk safety and non-invasive biomarker study in MASLD/MASH (1,343 actual)"),
    ("NCT04951219", "MAESTRO-NAFLD-OLE", "Resmetirom", "THRB Agonist", "Ph3 open-label safety extension of MAESTRO-NAFLD-1 (810 actual)"),
    ("NCT02912260", "MGL-3196-05", "Resmetirom", "THRB Agonist", "Ph2 biopsy-confirmed MASH proof-of-concept trial (125 actual)"),
    ("NCT04173065", "VOYAGE", "VK2809", "THRB Agonist (Liver-Targeted Prodrug)", "Ph2b 52-wk biopsy MASH trial of HepDirect phosphonate prodrug VK2809 (248 actual)"),
    ("NCT06342947", "HERALD", "ALG-055009", "THRB Agonist (Pyridazinone)", "Ph2a MASH MRI-PDFF trial of crystal-matched A1H2J [PDB 8RQN/8RQO] (102 actual)"),
    ("NCT05462353", "ASC41-201", "ASC41", "THRB Agonist (Prodrug)", "Ph2 biopsy MASH study of CYP3A4-activated THRB agonist prodrug (183 actual)"),
    ("NCT05415722", "DUET", "TERN-501 +/- TERN-101", "THRB Agonist +/- FXR Agonist", "Ph2a 12-wk MRI-PDFF monotherapy and THRB+FXR combination study (162 actual)"),
    ("NCT01410383", "AKKA", "Eprotirome (KB2115)", "THRB Agonist (Terminated)", "Terminated Ph3 HeFH trial (236 actual; halted for dog cartilage toxicity & ALT rises)"),
    ("NCT04822181", "ESSENCE", "Semaglutide 2.4 mg", "GLP-1R Agonist", "Pivotal Ph3 MASH F2-F3 trial (basis of Aug 2025 WEGOVY MASH accelerated approval; 1,205 actual)"),
    ("NCT02548351", "REGENERATE", "Obeticholic Acid", "FXR Agonist (Withdrawn/Terminated)", "Terminated Ph3 MASH trial (2,477 actual; CRL/hepatotoxicity; US OCALIVA discontinued)"),
    ("NCT04166773", "SYNERGY-NASH", "Tirzepatide", "GIPR/GLP-1R Dual Agonist", "Ph2 52-wk biopsy MASH F2-F3 trial (190 actual)"),
    ("NCT04767529", "HARMONY", "Efruxifermin", "FGF21 Analog", "Ph2b 96-wk biopsy MASH F2-F3 trial (128 actual)"),
    ("NCT06161571", "SYNCHRONY-Real-World", "Efruxifermin", "FGF21 Analog", "Ph3 non-invasive safety and tolerability MASH trial (estimated N=700)"),
    ("NCT04929483", "ENLIVEN", "Pegozafermin", "FGF21 Analog", "Ph2b biopsy MASH F2-F3 trial (222 actual)"),
    ("NCT00063622", "PIVENS", "Pioglitazone vs Vitamin E", "PPAR-gamma Agonist", "Landmark NIDDK Ph3 non-diabetic MASH biopsy trial (247 actual)"),
    ("NCT05016882", "Semaglutide-Combo-MASH", "Semaglutide + NNC0194-0499 (FGF21) / Cagrilintide", "GLP-1R + FGF21/Amylin Combo", "Ph2 dose-ranging combination study of semaglutide + FGF21 analog NNC0194-0499 / cagrilintide in MASH (698 actual)"),
]

# 20 curated sequence-verified Mendelian coding variants:
# 12 THRB1 (P10828 / NP_000452.2, 461 aa; RTHbeta) + 8 THRA1 (P10827-2 / NP_955366.1, 410 aa; RTHalpha)
# (gene, uniprot_isoform, refseq_prot, ref_aa, pos, alt_aa, hg38_id, rsid, domain_region, clinical_phenotype)
CURATED_VARIANTS: list[tuple[str, str, str, str, int, str, str, str, str, str]] = [
    # THRB (P10828 / NP_000452.2, 461 aa) — 12 RTHbeta variants
    ("THRB", "P10828", "NP_000452.2", "M", 313, "T", "chr3:g.24127705A>G", "rs1553611083", "R3_Inner_Hydrophobic_Pocket", "Resistance to thyroid hormone beta (RTHbeta; Pathogenic)"),
    ("THRB", "P10828", "NP_000452.2", "R", 316, "H", "chr3:g.24127696C>T", "rs121918695", "R1_Polar_Arginine_Anchor", "Resistance to thyroid hormone beta (RTHbeta; Pathogenic R316 anchor)"),
    ("THRB", "P10828", "NP_000452.2", "A", 317, "T", "chr3:g.24127694C>T", "rs121918690", "R3_Inner_Hydrophobic_Pocket", "Resistance to thyroid hormone beta (RTHbeta; Pathogenic; ortholog of THRA A263)"),
    ("THRB", "P10828", "NP_000452.2", "R", 320, "H", "chr3:g.24127684C>T", "rs121918693", "R1_Polar_Arginine_Anchor", "Resistance to thyroid hormone beta (RTHbeta; Pathogenic multiallelic locus)"),
    ("THRB", "P10828", "NP_000452.2", "R", 320, "C", "chr3:g.24127685G>A", "rs121918696", "R1_Polar_Arginine_Anchor", "Resistance to thyroid hormone beta (RTHbeta; Pathogenic R320 anchor)"),
    ("THRB", "P10828", "NP_000452.2", "G", 344, "E", "chr3:g.24127612C>T", "rs1553610974", "R4_Outer_Pocket_Shell", "Resistance to thyroid hormone beta (RTHbeta; Pathogenic pocket wall)"),
    ("THRB", "P10828", "NP_000452.2", "H", 435, "Q", "chr3:g.24122965A>C", "rs1553609185", "R2_AF2_Histidine_Clamp", "Resistance to thyroid hormone beta (RTHbeta; Pathogenic His435 trigger; ortholog THRA H381)"),
    ("THRB", "P10828", "NP_000452.2", "H", 435, "R", "chr3:g.24122966T>C", "", "R2_AF2_Histidine_Clamp", "Resistance to thyroid hormone beta (RTHbeta; Pathogenic His435 mutation-sensitive pocket)"),
    ("THRB", "P10828", "NP_000452.2", "R", 438, "H", "chr3:g.24122957C>T", "rs121918698", "R4_H11_H12_Hinge", "Resistance to thyroid hormone beta (RTHbeta; Pathogenic; ortholog of THRA R384)"),
    ("THRB", "P10828", "NP_000452.2", "M", 442, "V", "chr3:g.24122946T>C", "rs121918691", "R2_AF2_Histidine_Clamp", "Resistance to thyroid hormone beta (RTHbeta; Pathogenic H11-H12 switch)"),
    ("THRB", "P10828", "NP_000452.2", "P", 453, "T", "chr3:g.24122913G>T", "rs28933408", "R4_Helix12_AF2", "Resistance to thyroid hormone beta (RTHbeta; Pathogenic multiallelic H12 hotspot)"),
    ("THRB", "P10828", "NP_000452.2", "P", 453, "S", "chr3:g.24122913G>A", "rs28933408", "R4_Helix12_AF2", "Resistance to thyroid hormone beta (RTHbeta; Pathogenic multiallelic H12 hotspot)"),
    # THRA (P10827-2 / NP_955366.1, 410 aa active T3-binding Alpha-1 isoform) — 8 RTHalpha variants
    ("THRA", "P10827-2", "NP_955366.1", "A", 263, "V", "chr17:g.40088306C>T", "rs1555545033", "R3_Inner_Hydrophobic_Pocket", "Congenital nongoitrous hypothyroidism 6 (RTHalpha; ortholog of THRB A317)"),
    ("THRA", "P10827-2", "NP_955366.1", "T", 273, "N", "chr17:g.40088336C>A", "rs2145085082", "R4_Switch_Adjacent_Loop", "RTHalpha spectrum (Likely pathogenic; 4 residues N-terminal to Ser277 switch)"),
    ("THRA", "P10827-2", "NP_955366.1", "G", 291, "S", "chr17:g.40088389G>A", "rs2145085179", "R4_Outer_Pocket_Shell", "RTHalpha spectrum (Pathogenic pocket shell; adjacent to THRB G344 ortholog)"),
    ("THRA", "P10827-2", "NP_955366.1", "H", 381, "Y", "chr17:g.40089364C>T", "", "R2_AF2_Histidine_Clamp", "RTHalpha spectrum (Likely pathogenic; exact ortholog of THRB His435)"),
    ("THRA", "P10827-2", "NP_955366.1", "R", 384, "C", "chr17:g.40089373C>T", "rs2145087272", "R4_H11_H12_Hinge", "Congenital nongoitrous hypothyroidism 6 (RTHalpha; Pathogenic; ortholog of THRB R438)"),
    ("THRA", "P10827-2", "NP_955366.1", "R", 384, "H", "chr17:g.40089374G>A", "", "R4_H11_H12_Hinge", "Congenital nongoitrous hypothyroidism 6 (RTHalpha; Pathogenic; ortholog of THRB R438H)"),
    ("THRA", "P10827-2", "NP_955366.1", "C", 392, "*", "chr17:g.40089399C>A", "rs876657394", "R4_Helix12_AF2", "Congenital nongoitrous hypothyroidism 6 (RTHalpha; Pathogenic H12 nonsense truncation)"),
    ("THRA", "P10827-2", "NP_955366.1", "E", 403, "K", "chr17:g.40089430G>A", "rs876657395", "R4_Helix12_AF2", "Congenital nongoitrous hypothyroidism 6 (RTHalpha; Pathogenic AF-2 coactivator surface)"),
]


def download_cached(url: str, dest: Path, min_bytes: int = 200) -> Path:
    if dest.exists() and dest.stat().st_size >= min_bytes:
        return dest
    for attempt in range(4):
        try:
            r = SESSION.get(url, timeout=180, allow_redirects=True)
            r.raise_for_status()
            if len(r.content) < min_bytes:
                raise RuntimeError(f"Small response ({len(r.content)} B) from {url}")
            dest.write_bytes(r.content)
            time.sleep(0.25)
            return dest
        except Exception:
            if attempt == 3:
                raise
            time.sleep(1.5 * (attempt + 1))
    return dest


# ---------------------------------------------------------------------------
# 1. Open Targets Platform v4 (Exhaustively Paginated) + ClinicalTrials.gov v2
# ---------------------------------------------------------------------------
def fetch_opentargets_and_trials() -> pd.DataFrame:
    ot_url = "https://api.platform.opentargets.org/api/v4/graphql"
    query_meta = """
    query TargetSummary($ensemblId: String!) {
      target(ensemblId: $ensemblId) {
        id
        approvedSymbol
        approvedName
        geneticConstraint {
          constraintType
          exp
          obs
          oe
          oeUpper
          score
        }
        tractability {
          label
          modality
          value
        }
        drugAndClinicalCandidates {
          count
        }
      }
    }
    """
    query_assoc_page = """
    query TargetAssocPage($ensemblId: String!, $idx: Int!, $sz: Int!) {
      target(ensemblId: $ensemblId) {
        associatedDiseases(page: {index: $idx, size: $sz}) {
          count
          rows {
            score
            disease { id name }
            datatypeScores { id score }
          }
        }
      }
    }
    """

    rows: list[dict[str, Any]] = []
    for sym, ens, role_lbl in OT_TARGETS:
        cache_f = CACHE_DIR / f"ot_{sym}_{ens}.json"
        need_fetch = True
        if cache_f.exists():
            cached = json.loads(cache_f.read_text(encoding="utf-8"))
            t = cached["target"]
            assoc = cached["assoc"]
            total_assoc = int(cached["total_assoc"])
            fetched_ids = {r["disease"]["id"] for r in assoc}
            if len(assoc) == total_assoc and len(fetched_ids) == total_assoc:
                need_fetch = False
        if need_fetch:
            r = SESSION.post(ot_url, json={"query": query_meta, "variables": {"ensemblId": ens}}, timeout=45)
            r.raise_for_status()
            payload = r.json()
            if "errors" in payload and not payload.get("data"):
                raise RuntimeError(f"Open Targets error for {sym}: {payload['errors']}")
            t = payload["data"]["target"]

            assoc = []
            idx = 0
            page_sz = 3000
            total_assoc = 0
            while True:
                rp = SESSION.post(
                    ot_url,
                    json={"query": query_assoc_page, "variables": {"ensemblId": ens, "idx": idx, "sz": page_sz}},
                    timeout=45,
                )
                rp.raise_for_status()
                ad = rp.json()["data"]["target"]["associatedDiseases"]
                total_assoc = int(ad["count"])
                page_rows = ad["rows"]
                assoc.extend(page_rows)
                if len(page_rows) < page_sz or len(assoc) >= total_assoc:
                    break
                idx += 1
            fetched_ids = {r["disease"]["id"] for r in assoc}
            assert len(assoc) == total_assoc and len(fetched_ids) == total_assoc, (
                f"Pagination incomplete/non-unique for {sym}: rows={len(assoc)}, unique_ids={len(fetched_ids)}, count={total_assoc}"
            )
            cache_f.write_text(json.dumps({"target": t, "assoc": assoc, "total_assoc": total_assoc}), encoding="utf-8")
            time.sleep(0.15)

        fetched_ids = {r["disease"]["id"] for r in assoc}
        assert len(fetched_ids) == total_assoc, (
            f"Unique fetched disease IDs ({len(fetched_ids)}) != GraphQL associatedDiseases.count ({total_assoc}) for {sym}"
        )
        by_dis: dict[str, dict[str, Any]] = {}
        for row in assoc:
            did = row["disease"]["id"]
            if did not in by_dis or float(row["score"]) > float(by_dis[did]["score"]):
                by_dis[did] = row
        assert len(by_dis) == total_assoc, f"by_dis count {len(by_dis)} != GraphQL count {total_assoc} for {sym}"

        lof_c = next((c for c in (t.get("geneticConstraint") or []) if c.get("constraintType") == "lof"), {})
        pli = lof_c.get("score")
        loeuf = lof_c.get("oeUpper")
        sm_tract = [x["label"] for x in (t.get("tractability") or []) if x.get("modality") == "SM" and x.get("value")]
        n_drugs = (t.get("drugAndClinicalCandidates") or {}).get("count", 0)

        rec: dict[str, Any] = {
            "record_type": "OPENTARGETS_TARGET",
            "id": ens,
            "name_or_acronym": sym,
            "role_or_intervention": role_lbl,
            "drug_class_or_modality": "; ".join(sm_tract) if sm_tract else "None_SM_Flags",
            "total_associated_diseases": total_assoc,
            "gnomad_pLI": round(float(pli), 4) if pli is not None else np.nan,
            "gnomad_LOEUF": round(float(loeuf), 4) if loeuf is not None else np.nan,
            "clinical_drug_count": int(n_drugs) if n_drugs is not None else 0,
            "trial_phase": "",
            "trial_status": "",
            "enrollment_count": np.nan,
            "enrollment_type": "",
            "primary_completion_date": "",
            "enrollment_scope_note": "",
        }
        for tag, (did, _) in OT_DISEASES.items():
            row = by_dis.get(did)
            if row is not None:
                rec[f"ot_{tag}_overall"] = round(float(row["score"]), 4)
                dt_map = {d["id"]: float(d["score"]) for d in (row.get("datatypeScores") or [])}
                rec[f"ot_{tag}_genetic"] = round(dt_map["genetic_association"], 4) if "genetic_association" in dt_map else np.nan
            else:
                rec[f"ot_{tag}_overall"] = np.nan
                rec[f"ot_{tag}_genetic"] = np.nan
        rows.append(rec)

    # Fetch 18 pivotal MASH/THRB clinical trials via ClinicalTrials.gov v2
    for nct, acr, interv, dcls, scope_note in TRIAL_SPEC:
        cf = CACHE_DIR / f"ct_{nct}.json"
        if cf.exists():
            st = json.loads(cf.read_text(encoding="utf-8"))
        else:
            r = SESSION.get(f"https://clinicaltrials.gov/api/v2/studies/{nct}", timeout=30)
            r.raise_for_status()
            st = r.json()
            cf.write_text(json.dumps(st), encoding="utf-8")
            time.sleep(0.12)
        ps = st["protocolSection"]
        dm = ps.get("designModule", {})
        stm = ps.get("statusModule", {})
        enr = dm.get("enrollmentInfo", {}) or {}
        phases = "/".join(dm.get("phases") or ["NA"])
        pcd = (stm.get("primaryCompletionDateStruct") or {}).get("date", "")
        enr_type = enr.get("type", "UNSPECIFIED")
        rec = {
            "record_type": "CLINICAL_TRIAL",
            "id": nct,
            "name_or_acronym": acr,
            "role_or_intervention": interv,
            "drug_class_or_modality": dcls,
            "total_associated_diseases": np.nan,
            "gnomad_pLI": np.nan,
            "gnomad_LOEUF": np.nan,
            "clinical_drug_count": np.nan,
            "trial_phase": phases,
            "trial_status": stm.get("overallStatus", ""),
            "enrollment_count": int(enr["count"]) if enr.get("count") is not None else np.nan,
            "enrollment_type": enr_type,
            "primary_completion_date": pcd,
            "enrollment_scope_note": scope_note,
        }
        for tag in OT_DISEASES:
            rec[f"ot_{tag}_overall"] = np.nan
            rec[f"ot_{tag}_genetic"] = np.nan
        rows.append(rec)

    df = pd.DataFrame(rows)
    df.to_csv(BASE_DIR / "thrb_genetics_trials_summary.csv", index=False)
    ot_sum = int(df.loc[df["record_type"] == "OPENTARGETS_TARGET", "total_associated_diseases"].sum())
    ct_sum = int(df.loc[df["record_type"] == "CLINICAL_TRIAL", "enrollment_count"].sum())
    print(f"[PASS] Saved thrb_genetics_trials_summary.csv ({len(df)} rows: {len(OT_TARGETS)} OT targets [{ot_sum:,} pairs] + {len(TRIAL_SPEC)} CT.gov trials [{ct_sum:,} participants])")
    return df


# ---------------------------------------------------------------------------
# 2. Allele-Specific Human Mendelian Variants (RefSeq/UniProt + MyVariant hg38)
# ---------------------------------------------------------------------------
def _first_scalar(val: Any) -> float | None:
    if val is None:
        return None
    if isinstance(val, list):
        nums = [float(x) for x in val if x is not None]
        return float(np.nanmedian(nums)) if nums else None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def extract_allele_specific_myvariant(hits: list[dict[str, Any]], expected_hg38_id: str) -> dict[str, Any]:
    """Strictly select the exact allele matching expected_hg38_id from multiallelic MyVariant responses."""
    for h in hits:
        if str(h.get("_id", "")).strip() == expected_hg38_id:
            return h
    raise KeyError(f"Expected allele {expected_hg38_id} not found in MyVariant hits {[h.get('_id') for h in hits]}")


def run_multiallelic_unit_tests() -> None:
    """Embedded allele-specific unit tests on real multiallelic THRB loci (rs121918693 R320H/L; rs28933408 P453T/S/A)."""
    synth_r320 = [
        {"_id": "chr3:g.24127684C>A", "clinvar": {"variant_id": 12553}, "dbnsfp": {"revel": {"score": [0.951]}}},
        {"_id": "chr3:g.24127684C>T", "clinvar": {"variant_id": 12554}, "dbnsfp": {"revel": {"score": [0.964]}}},
    ]
    h_r320h = extract_allele_specific_myvariant(synth_r320, "chr3:g.24127684C>T")
    h_r320l = extract_allele_specific_myvariant(synth_r320, "chr3:g.24127684C>A")
    assert h_r320h["clinvar"]["variant_id"] == 12554 and _first_scalar(h_r320h["dbnsfp"]["revel"]["score"]) == 0.964
    assert h_r320l["clinvar"]["variant_id"] == 12553 and _first_scalar(h_r320l["dbnsfp"]["revel"]["score"]) == 0.951

    synth_p453 = [
        {"_id": "chr3:g.24122913G>C", "dbnsfp": {"revel": {"score": [0.903]}}},
        {"_id": "chr3:g.24122913G>A", "dbnsfp": {"revel": {"score": [0.919]}}},
        {"_id": "chr3:g.24122913G>T", "dbnsfp": {"revel": {"score": [0.926]}}},
    ]
    assert _first_scalar(extract_allele_specific_myvariant(synth_p453, "chr3:g.24122913G>T")["dbnsfp"]["revel"]["score"]) == 0.926
    assert _first_scalar(extract_allele_specific_myvariant(synth_p453, "chr3:g.24122913G>A")["dbnsfp"]["revel"]["score"]) == 0.919
    assert _first_scalar(extract_allele_specific_myvariant(synth_p453, "chr3:g.24122913G>C")["dbnsfp"]["revel"]["score"]) == 0.903
    print("[PASS] Multiallelic unit tests passed (THRB rs121918693 R320H vs R320L; THRB rs28933408 P453T vs P453S vs P453A)")


def fetch_reference_sequences() -> dict[str, str]:
    """Fetch canonical THRB1 (NP_000452.2 / P10828, 461 aa) and active T3-binding THRA1 (NP_955366.1 / P10827-2, 410 aa)."""
    cf = VAR_DIR / "thrb_thra_refseq_fasta.json"
    if cf.exists():
        return json.loads(cf.read_text(encoding="utf-8"))
    r = SESSION.get(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
        params={"db": "protein", "id": "NP_000452.2,NP_955366.1", "rettype": "fasta", "retmode": "text"},
        timeout=30,
    )
    r.raise_for_status()
    seqs: dict[str, str] = {}
    cur = None
    buf: list[str] = []
    for line in r.text.splitlines():
        if line.startswith(">"):
            if cur is not None:
                seqs[cur] = "".join(buf)
            cur = line.split()[0][1:]
            buf = []
        else:
            buf.append(line.strip())
    if cur is not None:
        seqs[cur] = "".join(buf)
    assert len(seqs["NP_000452.2"]) == 461, f"Unexpected THRB1 length: {len(seqs.get('NP_000452.2',''))}"
    assert len(seqs["NP_955366.1"]) == 410, f"Unexpected THRA1 length: {len(seqs.get('NP_955366.1',''))}"
    # Cross-verify THRB P10828 against EBI Proteins API
    rebi = SESSION.get("https://www.ebi.ac.uk/proteins/api/proteins/P10828", headers={"Accept": "application/json"}, timeout=30)
    rebi.raise_for_status()
    assert rebi.json()["sequence"]["sequence"] == seqs["NP_000452.2"], "THRB NP_000452.2 != UniProt P10828"
    cf.write_text(json.dumps(seqs), encoding="utf-8")
    return seqs


def fetch_and_verify_variants() -> pd.DataFrame:
    run_multiallelic_unit_tests()
    ref_seqs = fetch_reference_sequences()

    mv_cache = VAR_DIR / "myvariant_thrb_thra_hg38.json"
    hg38_ids = [v[6] for v in CURATED_VARIANTS]
    need_mv_fetch = True
    if mv_cache.exists():
        mv_hits = json.loads(mv_cache.read_text(encoding="utf-8"))
        # Re-fetch if cache predates dbnsfp.cadd.phred extraction
        if any(isinstance(h, dict) and ((h.get("dbnsfp") or {}).get("cadd") or {}).get("phred") is not None for h in mv_hits):
            need_mv_fetch = False
    if need_mv_fetch:
        r = SESSION.post(
            "https://myvariant.info/v1/variant",
            params={
                "assembly": "hg38",
                "fields": "dbsnp.rsid,clinvar.variant_id,clinvar.hgvs.protein,clinvar.rcv.clinical_significance,clinvar.rcv.conditions.name,dbnsfp.revel.score,dbnsfp.cadd.phred,cadd.phred,gnomad_exome.af.af,gnomad_genome.af.af",
            },
            json={"ids": hg38_ids},
            timeout=45,
        )
        r.raise_for_status()
        mv_hits = r.json()
        mv_cache.write_text(json.dumps(mv_hits), encoding="utf-8")

    # Map by _id (handle duplicate entries if MyVariant returns list)
    hit_by_id: dict[str, dict[str, Any]] = {}
    for h in mv_hits:
        if isinstance(h, dict) and "_id" in h and not h.get("notfound"):
            hit_by_id[h["_id"]] = h

    rows: list[dict[str, Any]] = []
    for gene, up_acc, ref_prot, ref_aa, pos, alt_aa, hg38_id, rsid_hint, domain, pheno in CURATED_VARIANTS:
        seq = ref_seqs[ref_prot]
        actual_ref = seq[pos - 1]
        assert actual_ref == ref_aa, f"Sequence mismatch for {gene} {ref_prot} pos {pos}: expected {ref_aa}, got {actual_ref}"

        h = extract_allele_specific_myvariant(list(hit_by_id.values()), hg38_id)
        cv = h.get("clinvar") or {}
        rcvs = cv.get("rcv", [])
        if isinstance(rcvs, dict):
            rcvs = [rcvs]
        sigs = sorted({str(rc.get("clinical_significance", "")).strip() for rc in rcvs if rc.get("clinical_significance")})
        cv_sig = "; ".join(sigs) if sigs else "Not_Reported"
        cv_id = str(cv.get("variant_id", "")) if cv.get("variant_id") is not None else ""
        rsid_live = (h.get("dbsnp") or {}).get("rsid") or rsid_hint
        revel = _first_scalar(((h.get("dbnsfp") or {}).get("revel") or {}).get("score"))
        cadd = _first_scalar(((h.get("dbnsfp") or {}).get("cadd") or {}).get("phred"))
        if cadd is None:
            cadd = _first_scalar((h.get("cadd") or {}).get("phred"))
        gn_ex = _first_scalar(((h.get("gnomad_exome") or {}).get("af") or {}).get("af"))
        gn_ge = _first_scalar(((h.get("gnomad_genome") or {}).get("af") or {}).get("af"))

        rows.append({
            "gene": gene,
            "uniprot_isoform": up_acc,
            "refseq_protein": ref_prot,
            "variant_short": f"{ref_aa}{pos}{alt_aa}",
            "ref_aa": ref_aa,
            "pos_canonical": pos,
            "alt_aa": alt_aa,
            "hg38_id": hg38_id,
            "rsid": rsid_live,
            "domain_region": domain,
            "clinvar_variation_id": cv_id,
            "clinvar_significance": cv_sig,
            "revel_score": round(revel, 4) if revel is not None else np.nan,
            "cadd_phred": round(cadd, 2) if cadd is not None else np.nan,
            "gnomad_exome_af": round(gn_ex, 7) if gn_ex is not None else np.nan,
            "gnomad_genome_af": round(gn_ge, 7) if gn_ge is not None else np.nan,
            "seq_verified": True,
            "clinical_phenotype": pheno,
        })

    df = pd.DataFrame(rows)
    df.to_csv(BASE_DIR / "thrb_human_variants.csv", index=False)
    print(f"[PASS] Saved thrb_human_variants.csv ({len(df)} verified Mendelian variants: {(df['gene']=='THRB').sum()} THRB + {(df['gene']=='THRA').sum()} THRA)")
    return df


# ---------------------------------------------------------------------------
# 3. Zero-Overlap Human MASH Liver vs. Orthogonal Human Heart Transcriptomics
# ---------------------------------------------------------------------------
def parse_series_matrix_meta_and_table(path: Path, load_table: bool = False) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    meta_rows: list[tuple[str, list[str]]] = []
    table_lines: list[str] = []
    in_table = False
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not in_table:
                if line.startswith("!Sample_"):
                    toks = [t.strip().strip('"') for t in line.rstrip("\r\n").split("\t")]
                    meta_rows.append((toks[0], toks[1:]))
                elif line.startswith("!series_matrix_table_begin"):
                    if not load_table:
                        break
                    in_table = True
            else:
                if line.startswith("!series_matrix_table_end"):
                    break
                table_lines.append(line)
    n = len(meta_rows[0][1])
    recs: list[dict[str, str]] = [{} for _ in range(n)]
    char_idx = 0
    for k, vals in meta_rows:
        if k == "!Sample_characteristics_ch1":
            for i, v in enumerate(vals):
                recs[i][f"__char_{char_idx}__"] = v
                if ":" in v:
                    ck, cv = v.split(":", 1)
                    ck_l = ck.strip().lower()
                    if ck_l not in recs[i]:
                        recs[i][ck_l] = cv.strip()
            char_idx += 1
        else:
            for i, v in enumerate(vals):
                recs[i][k] = v
    meta_df = pd.DataFrame(recs)
    expr_df = None
    if load_table and table_lines:
        expr_df = pd.read_csv(io.StringIO("".join(table_lines)), sep="\t", index_col=0, low_memory=False)
        expr_df.index = expr_df.index.astype(str).str.strip().str.strip('"')
        expr_df.columns = [str(c).strip().strip('"') for c in expr_df.columns]
    return meta_df, expr_df


def fetch_gpl11532_probe_map() -> dict[str, str]:
    """Parse official NCBI GEO GPL11532 annotation table mapping probe IDs to our 18 panel gene symbols.
    Requires the primary (first RefSeq) gene_assignment symbol to match our panel symbol and prefers
    strictly single-gene probes when available, eliminating antisense NR1D1-primary probe 8014956 so
    both GSE48452 (liver) and GSE57338 (heart) use identical probes (THRB=8085797, THRA=8007008).
    """
    dest = GEO_DIR / "GPL11532_annot.txt"
    if not dest.exists() or dest.stat().st_size < 10000:
        r = SESSION.get("https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GPL11532&targ=self&form=text&view=full", timeout=90)
        r.raise_for_status()
        dest.write_text(r.text, encoding="utf-8")
    wanted_syms = set(PANEL_SYMBOLS)
    wanted_entrez = {str(e): s for e, s in ENTREZ_TO_SYMBOL.items()}
    cands_by_sym: dict[str, list[tuple[int, str]]] = {}
    in_tbl = False
    id_col = 0
    ga_col = -1
    for line in dest.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("!platform_table_begin"):
            in_tbl = True
            continue
        if line.startswith("!platform_table_end"):
            break
        if not in_tbl:
            continue
        parts = line.split("\t")
        if ga_col < 0:
            hdr = [c.strip() for c in parts]
            id_col = hdr.index("ID")
            ga_col = hdr.index("gene_assignment")
            continue
        if len(parts) <= max(id_col, ga_col):
            continue
        pid = parts[id_col].strip()
        ga = parts[ga_col].strip()
        if not ga or ga == "---":
            continue
        # Entries separated by " /// ", subfields separated by " // ": acc // symbol // desc // cyto // entrez
        ordered_syms: list[str] = []
        primary_sym: str | None = None
        for entry in ga.split("///"):
            fields = [x.strip() for x in entry.split("//")]
            sym_hit: str | None = None
            if len(fields) >= 2 and fields[1] and fields[1] != "---":
                sym_hit = fields[1]
            elif len(fields) >= 5 and fields[4] in wanted_entrez:
                sym_hit = wanted_entrez[fields[4]]
            if sym_hit:
                if primary_sym is None:
                    primary_sym = sym_hit
                if sym_hit not in ordered_syms:
                    ordered_syms.append(sym_hit)
        if primary_sym in wanted_syms:
            # Prefer strictly single-gene probes (n_genes == 1) over sense/antisense-overlapping probes
            cands_by_sym.setdefault(primary_sym, []).append((len(ordered_syms), pid))
    probe_map: dict[str, str] = {}
    for sym, items in cands_by_sym.items():
        min_ngenes = min(x[0] for x in items)
        for ng, pid in items:
            if ng == min_ngenes:
                probe_map[pid] = sym
    assert probe_map.get("8085797") == "THRB" and [p for p, s in probe_map.items() if s == "THRB"] == ["8085797"]
    assert probe_map.get("8007008") == "THRA" and [p for p, s in probe_map.items() if s == "THRA"] == ["8007008"]
    assert "8014956" not in probe_map, "Antisense NR1D1-primary probe 8014956 must be excluded from THRA!"
    return probe_map


def ensure_log2_scale(df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    vals = df.to_numpy(dtype=float)
    q99 = float(np.nanpercentile(vals, 99))
    vmin = float(np.nanmin(vals))
    if q99 > 30.0:
        shifted = np.maximum(vals, 0.0)
        return pd.DataFrame(np.log2(shifted + 1.0), index=df.index, columns=df.columns), f"log2(x+1)_applied(raw_q99={q99:.1f})"
    return df.astype(float), f"already_log2(q99={q99:.2f},min={vmin:.2f})"


def collapse_probes_to_genes(df_log2: pd.DataFrame, probe_map: dict[str, str], cols: list[str]) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Collapse multi-probe genes by selecting the probe with highest mean expression across cohort samples.
    Returns (gene_to_array, gene_to_selected_probe_id).
    """
    by_sym: dict[str, list[str]] = {}
    idx_set = set(df_log2.index)
    for pid, sym in probe_map.items():
        if pid in idx_set:
            by_sym.setdefault(sym, []).append(pid)
    out: dict[str, np.ndarray] = {}
    chosen: dict[str, str] = {}
    sub = df_log2[cols]
    for sym in PANEL_SYMBOLS:
        pids = by_sym.get(sym, [])
        if not pids:
            continue
        if len(pids) == 1:
            chosen[sym] = pids[0]
            out[sym] = sub.loc[pids[0]].to_numpy(dtype=float)
        else:
            block = sub.loc[pids]
            best_pid = str(block.mean(axis=1).idxmax())
            chosen[sym] = best_pid
            out[sym] = block.loc[best_pid].to_numpy(dtype=float)
    return out, chosen


def compute_welch_and_hedges(x_case: np.ndarray, x_ctrl: np.ndarray) -> dict[str, float]:
    """Compute Welch mean log2FC (SE, t, p) AND small-sample-corrected Hedges' g (SE)."""
    xc = x_case[np.isfinite(x_case)]
    x0 = x_ctrl[np.isfinite(x_ctrl)]
    n1, n0 = len(xc), len(x0)
    m1, m0 = float(np.mean(xc)), float(np.mean(x0))
    v1, v0 = float(np.var(xc, ddof=1)), float(np.var(x0, ddof=1))
    diff = m1 - m0
    se_fc = math.sqrt(v1 / n1 + v0 / n0)
    if se_fc <= 1e-12:
        t_stat, p_val = 0.0, 1.0
    else:
        t_stat = diff / se_fc
        num = (v1 / n1 + v0 / n0) ** 2
        den = ((v1 / n1) ** 2) / (n1 - 1) + ((v0 / n0) ** 2) / (n0 - 1)
        df_w = num / den if den > 0 else (n1 + n0 - 2)
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df_w))

    # Small-sample-corrected Hedges' g (exact J correction)
    df_p = n1 + n0 - 2
    sp2 = ((n1 - 1) * v1 + (n0 - 1) * v0) / df_p
    sp = math.sqrt(sp2) if sp2 > 0 else 0.0
    if sp <= 1e-12:
        g, se_g = 0.0, np.nan
    else:
        d = diff / sp
        j_corr = 1.0 - 3.0 / (4.0 * df_p - 1.0)
        g = d * j_corr
        se_g = math.sqrt((n1 + n0) / (n1 * n0) + (g ** 2) / (2.0 * (n1 + n0)))
    return {
        "n_case": n1, "n_ctrl": n0, "mean_case": m1, "mean_ctrl": m0,
        "log2fc": diff, "se_log2fc": se_fc, "t_stat": t_stat, "p_val": p_val,
        "hedges_g": g, "se_hedges_g": se_g,
    }


def compute_cohort_de(
    cohort_id: str,
    expr_log2: dict[str, np.ndarray],
    case_mask: np.ndarray,
    ctrl_mask: np.ndarray,
    compartment: str,
    disease_scope: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for sym in PANEL_SYMBOLS:
        if sym not in expr_log2:
            continue
        arr = expr_log2[sym]
        st = compute_welch_and_hedges(arr[case_mask], arr[ctrl_mask])
        rows.append({
            "cohort_id": cohort_id,
            "compartment": compartment,
            "disease_scope": disease_scope,
            "gene": sym,
            "pathway_group": SYMBOL_TO_GROUP[sym],
            "n_case": int(st["n_case"]),
            "n_ctrl": int(st["n_ctrl"]),
            "mean_case": round(st["mean_case"], 5),
            "mean_ctrl": round(st["mean_ctrl"], 5),
            "log2fc": round(st["log2fc"], 5),
            "se_log2fc": round(st["se_log2fc"], 5),
            "hedges_g": round(st["hedges_g"], 5),
            "se_hedges_g": round(st["se_hedges_g"], 5) if np.isfinite(st["se_hedges_g"]) else np.nan,
            "t_stat": round(st["t_stat"], 4),
            "p_val": st["p_val"],
            "q_bh": np.nan,
            "k_cohorts": 1,
            "log2fc_dl": np.nan, "ci95_dl_lo": np.nan, "ci95_dl_hi": np.nan, "p_dl": np.nan, "q_bh_dl": np.nan,
            "ci95_hksj_lo": np.nan, "ci95_hksj_hi": np.nan, "p_hksj": np.nan, "q_bh_hksj": np.nan,
            "tau2_fc": np.nan, "i2_fc_pct": np.nan,
            "hedges_g_dl": np.nan, "g_ci95_dl_lo": np.nan, "g_ci95_dl_hi": np.nan, "p_g_dl": np.nan, "q_bh_g_dl": np.nan,
            "g_ci95_hksj_lo": np.nan, "g_ci95_hksj_hi": np.nan, "p_g_hksj": np.nan, "q_bh_g_hksj": np.nan,
            "i2_g_pct": np.nan,
        })
    if rows:
        qvals = multipletests([r["p_val"] for r in rows], method="fdr_bh")[1]
        for r, q in zip(rows, qvals):
            r["q_bh"] = float(q)
    return rows


def run_dl_hksj(effects: np.ndarray, ses: np.ndarray) -> dict[str, float]:
    """DerSimonian-Laird (DL) + Hartung-Knapp-Sidik-Jonkman (HKSJ with q* >= 1.0 truncation floor)."""
    k = len(effects)
    assert k >= 2
    vi = ses ** 2
    wi_fe = 1.0 / vi
    mu_fe = float(np.sum(wi_fe * effects) / np.sum(wi_fe))
    Q = float(np.sum(wi_fe * (effects - mu_fe) ** 2))
    df = k - 1
    C = float(np.sum(wi_fe) - np.sum(wi_fe ** 2) / np.sum(wi_fe))
    tau2 = max(0.0, (Q - df) / C) if C > 0 else 0.0
    i2 = max(0.0, (Q - df) / Q) * 100.0 if Q > 0 else 0.0

    wi = 1.0 / (vi + tau2)
    sum_w = float(np.sum(wi))
    mu_dl = float(np.sum(wi * effects) / sum_w)
    se_dl = math.sqrt(1.0 / sum_w)
    z_dl = mu_dl / se_dl if se_dl > 0 else 0.0
    p_dl = float(2.0 * stats.norm.sf(abs(z_dl)))
    ci_dl_lo = mu_dl - 1.95996398454 * se_dl
    ci_dl_hi = mu_dl + 1.95996398454 * se_dl

    q_star = float(np.sum(wi * (effects - mu_dl) ** 2) / df)
    q_star_floor = max(1.0, q_star)
    se_hksj = math.sqrt(q_star_floor / sum_w)
    t_crit = float(stats.t.ppf(0.975, df))
    t_hksj = mu_dl / se_hksj if se_hksj > 0 else 0.0
    p_hksj = float(2.0 * stats.t.sf(abs(t_hksj), df))
    ci_hksj_lo = mu_dl - t_crit * se_hksj
    ci_hksj_hi = mu_dl + t_crit * se_hksj

    return {
        "mu": mu_dl, "se_dl": se_dl, "ci_dl_lo": ci_dl_lo, "ci_dl_hi": ci_dl_hi, "p_dl": p_dl,
        "se_hksj": se_hksj, "ci_hksj_lo": ci_hksj_lo, "ci_hksj_hi": ci_hksj_hi, "p_hksj": p_hksj,
        "tau2": tau2, "i2": i2,
    }


def compute_meta_rows(
    meta_id: str,
    compartment: str,
    disease_scope: str,
    single_df: pd.DataFrame,
    cohort_ids: list[str],
    genes_subset: list[str] | None = None,
) -> list[dict[str, Any]]:
    sub = single_df[single_df["cohort_id"].isin(cohort_ids)].copy()
    rows: list[dict[str, Any]] = []
    for sym in (genes_subset or PANEL_SYMBOLS):
        g = sub[sub["gene"] == sym].dropna(subset=["log2fc", "se_log2fc", "hedges_g", "se_hedges_g"])
        g = g[(g["se_log2fc"] > 1e-6) & (g["se_hedges_g"] > 1e-6)]
        if len(g) < 2:
            continue
        fc_res = run_dl_hksj(g["log2fc"].to_numpy(dtype=float), g["se_log2fc"].to_numpy(dtype=float))
        hg_res = run_dl_hksj(g["hedges_g"].to_numpy(dtype=float), g["se_hedges_g"].to_numpy(dtype=float))
        rows.append({
            "cohort_id": meta_id,
            "compartment": compartment,
            "disease_scope": disease_scope,
            "gene": sym,
            "pathway_group": SYMBOL_TO_GROUP[sym],
            "n_case": int(g["n_case"].sum()),
            "n_ctrl": int(g["n_ctrl"].sum()),
            "mean_case": np.nan, "mean_ctrl": np.nan,
            "log2fc": round(fc_res["mu"], 5),
            "se_log2fc": round(fc_res["se_dl"], 5),
            "hedges_g": round(hg_res["mu"], 5),
            "se_hedges_g": round(hg_res["se_dl"], 5),
            "t_stat": np.nan,
            "p_val": fc_res["p_dl"],
            "q_bh": np.nan,
            "k_cohorts": int(len(g)),
            "log2fc_dl": round(fc_res["mu"], 5),
            "ci95_dl_lo": round(fc_res["ci_dl_lo"], 5),
            "ci95_dl_hi": round(fc_res["ci_dl_hi"], 5),
            "p_dl": fc_res["p_dl"],
            "q_bh_dl": np.nan,
            "ci95_hksj_lo": round(fc_res["ci_hksj_lo"], 5),
            "ci95_hksj_hi": round(fc_res["ci_hksj_hi"], 5),
            "p_hksj": fc_res["p_hksj"],
            "q_bh_hksj": np.nan,
            "tau2_fc": round(fc_res["tau2"], 5),
            "i2_fc_pct": round(fc_res["i2"], 2),
            "hedges_g_dl": round(hg_res["mu"], 5),
            "g_ci95_dl_lo": round(hg_res["ci_dl_lo"], 5),
            "g_ci95_dl_hi": round(hg_res["ci_dl_hi"], 5),
            "p_g_dl": hg_res["p_dl"],
            "q_bh_g_dl": np.nan,
            "g_ci95_hksj_lo": round(hg_res["ci_hksj_lo"], 5),
            "g_ci95_hksj_hi": round(hg_res["ci_hksj_hi"], 5),
            "p_g_hksj": hg_res["p_hksj"],
            "q_bh_g_hksj": np.nan,
            "i2_g_pct": round(hg_res["i2"], 2),
        })
    if rows:
        for pcol, qcol in [("p_dl", "q_bh_dl"), ("p_hksj", "q_bh_hksj"), ("p_g_dl", "q_bh_g_dl"), ("p_g_hksj", "q_bh_g_hksj")]:
            qv = multipletests([r[pcol] for r in rows], method="fdr_bh")[1]
            for r, q in zip(rows, qv):
                r[qcol] = float(q)
        for r in rows:
            r["q_bh"] = r["q_bh_dl"]
    return rows


def run_geo_transcriptomics() -> tuple[pd.DataFrame, pd.DataFrame]:
    urls = {
        "GSE126848_series_matrix.txt.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE126nnn/GSE126848/matrix/GSE126848_series_matrix.txt.gz",
        "GSE126848_Gene_counts_raw.txt.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE126nnn/GSE126848/suppl/GSE126848_Gene_counts_raw.txt.gz",
        "GSE162694_series_matrix.txt.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE162nnn/GSE162694/matrix/GSE162694_series_matrix.txt.gz",
        "GSE162694_raw_counts.csv.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE162nnn/GSE162694/suppl/GSE162694_raw_counts.csv.gz",
        "GSE130970_series_matrix.txt.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE130nnn/GSE130970/matrix/GSE130970_series_matrix.txt.gz",
        "GSE130970_tpm.csv.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE130nnn/GSE130970/suppl/GSE130970_all_sample_salmon_tximport_TPM_entrez_gene_ID.csv.gz",
        "GSE213621_series_matrix.txt.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE213nnn/GSE213621/matrix/GSE213621_series_matrix.txt.gz",
        "GSE213621_FPKMs_allsamples.txt.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE213nnn/GSE213621/suppl/GSE213621_FPKMs_allsamples.txt.gz",
        "GSE48452_series_matrix.txt.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE48nnn/GSE48452/matrix/GSE48452_series_matrix.txt.gz",
        "GSE116250_series_matrix.txt.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE116nnn/GSE116250/matrix/GSE116250_series_matrix.txt.gz",
        "GSE116250_rpkm.txt.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE116nnn/GSE116250/suppl/GSE116250_rpkm.txt.gz",
        "GSE57338_series_matrix.txt.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE57nnn/GSE57338/matrix/GSE57338_series_matrix.txt.gz",
    }
    for fname, url in urls.items():
        download_cached(url, GEO_DIR / fname, min_bytes=1000)

    audit_rows: list[dict[str, Any]] = []
    de_rows: list[dict[str, Any]] = []
    used_gsms: dict[str, set[str]] = {}

    def _isoform_stats(expr_lin: dict[str, np.ndarray] | None, expr_log2: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, Any]:
        """Quantify THRB vs THRA baseline abundance and isoform ratio on linear (RNA-seq) and log2 scales."""
        out: dict[str, Any] = {}
        if expr_lin is not None and "THRB" in expr_lin and "THRA" in expr_lin:
            tb = expr_lin["THRB"][mask]
            ta = expr_lin["THRA"][mask]
            out["thrb_median_linear"] = round(float(np.median(tb)), 3)
            out["thra_median_linear"] = round(float(np.median(ta)), 3)
            out["thrb_to_thra_linear_ratio"] = round(float(np.median(tb) / np.median(ta)), 3) if np.median(ta) > 0 else np.nan
            out["dio1_median_linear"] = round(float(np.median(expr_lin["DIO1"][mask])), 3) if "DIO1" in expr_lin else np.nan
            out["dio2_median_linear"] = round(float(np.median(expr_lin["DIO2"][mask])), 3) if "DIO2" in expr_lin else np.nan
        else:
            out["thrb_median_linear"] = np.nan
            out["thra_median_linear"] = np.nan
            out["thrb_to_thra_linear_ratio"] = np.nan
            out["dio1_median_linear"] = np.nan
            out["dio2_median_linear"] = np.nan
        if "THRB" in expr_log2 and "THRA" in expr_log2:
            tb_l = expr_log2["THRB"][mask]
            ta_l = expr_log2["THRA"][mask]
            out["thrb_mean_log2"] = round(float(np.mean(tb_l)), 3)
            out["thra_mean_log2"] = round(float(np.mean(ta_l)), 3)
            out["thrb_minus_thra_log2"] = round(float(np.mean(tb_l - ta_l)), 3)
        else:
            out["thrb_mean_log2"] = np.nan
            out["thra_mean_log2"] = np.nan
            out["thrb_minus_thra_log2"] = np.nan
        return out

    # --- Cohort 1: GSE126848 (Denmark; Bulk RNA-seq CPM; 16 NASH vs 14 healthy) ---
    m12, _ = parse_series_matrix_meta_and_table(GEO_DIR / "GSE126848_series_matrix.txt.gz", load_table=False)
    m12["sample_col"] = m12["!Sample_description"].astype(str).str.strip().str.zfill(4)
    df12_raw = pd.read_csv(GEO_DIR / "GSE126848_Gene_counts_raw.txt.gz", sep="\t", index_col=0)
    df12_raw.columns = [str(c).strip().zfill(4) for c in df12_raw.columns]
    m12 = m12[m12["sample_col"].isin(df12_raw.columns)].reset_index(drop=True)
    assert len(m12) == 57
    cpm12 = df12_raw[m12["sample_col"].tolist()].div(df12_raw[m12["sample_col"].tolist()].sum(axis=0), axis=1) * 1e6
    lin12 = {sym: cpm12.loc[ens].to_numpy(dtype=float) for sym, ens, _, _ in GENE_PANEL if ens in cpm12.index}
    log12 = {k: np.log2(v + 1.0) for k, v in lin12.items()}
    case12 = (m12["disease"] == "NASH").to_numpy()
    ctrl12 = (m12["disease"] == "healthy").to_numpy()
    assert int(case12.sum()) == 16 and int(ctrl12.sum()) == 14
    used12 = case12 | ctrl12
    used_gsms["GSE126848_Liver_RNAseq"] = set(m12.loc[used12, "!Sample_geo_accession"])
    de_rows.extend(compute_cohort_de("GSE126848_Liver_RNAseq", log12, case12, ctrl12, "Liver_MASH", "NASH_vs_Healthy"))
    audit_rows.append({
        "cohort_id": "GSE126848_Liver_RNAseq", "gse": "GSE126848", "platform": "Bulk RNA-seq (CPM from raw counts; length-dependent)",
        "linear_unit": "CPM_raw_counts", "country_biobank": "Denmark (Gubra / Gentofte Hospital; PMID 30653341)", "tissue": "Human Liver",
        "disease_scope": "Histologic NASH without F2-F4 restriction (n=16) vs healthy normal-weight control (n=14)", "role": "Primary_5Cohort_Liver_Meta",
        "n_case": int(case12.sum()), "n_ctrl": int(ctrl12.sum()), "n_total_used": int(used12.sum()),
        "genes_mapped_of_18": len(log12), "scale_audit": "log2(CPM+1)", "thrb_probe_id": "", "thra_probe_id": "",
        **_isoform_stats(lin12, log12, used12),
    })

    # --- Cohort 2: GSE162694 (MGH/Harvard; Bulk RNA-seq CPM; 47 F2-F4 MASH vs 31 normal) ---
    m16, _ = parse_series_matrix_meta_and_table(GEO_DIR / "GSE162694_series_matrix.txt.gz", load_table=False)
    m16["sample_col"] = m16["!Sample_title"].astype(str).apply(lambda s: s.split()[-1].strip())
    df16_raw = pd.read_csv(GEO_DIR / "GSE162694_raw_counts.csv.gz", index_col=0)
    df16_raw.columns = [str(c).strip() for c in df16_raw.columns]
    m16 = m16[m16["sample_col"].isin(df16_raw.columns)].reset_index(drop=True)
    cpm16 = df16_raw[m16["sample_col"].tolist()].div(df16_raw[m16["sample_col"].tolist()].sum(axis=0), axis=1) * 1e6
    lin16 = {sym: cpm16.loc[ens].to_numpy(dtype=float) for sym, ens, _, _ in GENE_PANEL if ens in cpm16.index}
    log16 = {k: np.log2(v + 1.0) for k, v in lin16.items()}
    f16 = m16["fibrosis stage"].astype(str).str.strip()
    case16 = f16.isin(["2", "3", "4"]).to_numpy()
    ctrl16 = (f16 == "normal liver histology").to_numpy()
    assert int(case16.sum()) == 47 and int(ctrl16.sum()) == 31
    used16 = case16 | ctrl16
    used_gsms["GSE162694_Liver_RNAseq"] = set(m16.loc[used16, "!Sample_geo_accession"])
    de_rows.extend(compute_cohort_de("GSE162694_Liver_RNAseq", log16, case16, ctrl16, "Liver_MASH", "Fibrotic_MASH_F2F4_vs_Normal"))
    audit_rows.append({
        "cohort_id": "GSE162694_Liver_RNAseq", "gse": "GSE162694", "platform": "Bulk RNA-seq (CPM from raw counts; length-dependent)",
        "linear_unit": "CPM_raw_counts", "country_biobank": "USA (MGH / Harvard, Boston; PMID 34508113)", "tissue": "Human Liver",
        "disease_scope": "Fibrotic MASH F2-F4 (n=47) vs normal liver histology (n=31)", "role": "Primary_5Cohort_Liver_Meta",
        "n_case": int(case16.sum()), "n_ctrl": int(ctrl16.sum()), "n_total_used": int(used16.sum()),
        "genes_mapped_of_18": len(log16), "scale_audit": "log2(CPM+1)", "thrb_probe_id": "", "thra_probe_id": "",
        **_isoform_stats(lin16, log16, used16),
    })

    # --- Cohort 3: GSE130970 (VCU; Bulk RNA-seq Salmon TPM; 25 F2-F4 MASH vs 7 steatosis=0/F0) ---
    m13, _ = parse_series_matrix_meta_and_table(GEO_DIR / "GSE130970_series_matrix.txt.gz", load_table=False)
    m13["sample_col"] = m13["!Sample_title"].astype(str).str.strip()
    df13_tpm = pd.read_csv(GEO_DIR / "GSE130970_tpm.csv.gz", index_col=0)
    df13_tpm.columns = [str(c).strip() for c in df13_tpm.columns]
    m13 = m13[m13["sample_col"].isin(df13_tpm.columns)].reset_index(drop=True)
    tpm13 = df13_tpm[m13["sample_col"].tolist()]
    lin13 = {sym: tpm13.loc[ent].to_numpy(dtype=float) for sym, _, ent, _ in GENE_PANEL if ent in tpm13.index}
    log13 = {k: np.log2(v + 1.0) for k, v in lin13.items()}
    f13 = m13["fibrosis stage"].astype(str).str.strip()
    steat13 = pd.to_numeric(m13["steatosis grade"], errors="coerce")
    case13 = f13.isin(["2", "3", "4"]).to_numpy()
    ctrl13 = ((steat13 == 0) & (f13 == "0")).to_numpy()
    assert int(case13.sum()) == 25 and int(ctrl13.sum()) == 7
    used13 = case13 | ctrl13
    used_gsms["GSE130970_Liver_RNAseq"] = set(m13.loc[used13, "!Sample_geo_accession"])
    de_rows.extend(compute_cohort_de("GSE130970_Liver_RNAseq", log13, case13, ctrl13, "Liver_MASH", "Fibrotic_MASH_F2F4_vs_Steat0F0"))
    audit_rows.append({
        "cohort_id": "GSE130970_Liver_RNAseq", "gse": "GSE130970", "platform": "Bulk RNA-seq (Salmon tximport TPM; length-normalized)",
        "linear_unit": "TPM_Salmon", "country_biobank": "USA (VCU / HemoShear, Richmond; PMID 31467298)", "tissue": "Human Liver",
        "disease_scope": "Fibrotic MASH F2-F4 (n=25) vs steatosis=0/F0 (n=7)", "role": "Primary_5Cohort_Liver_Meta",
        "n_case": int(case13.sum()), "n_ctrl": int(ctrl13.sum()), "n_total_used": int(used13.sum()),
        "genes_mapped_of_18": len(log13), "scale_audit": "log2(TPM+1)", "thrb_probe_id": "", "thra_probe_id": "",
        **_isoform_stats(lin13, log13, used13),
    })

    # --- Cohort 4: GSE213621 (Duke Univ.; Bulk RNA-seq TPM [FPKM-rescaled]; 202 F2-F4 MASH vs 69 Ctrl) ---
    m21, _ = parse_series_matrix_meta_and_table(GEO_DIR / "GSE213621_series_matrix.txt.gz", load_table=False)
    m21["sample_col"] = m21["!Sample_title"].astype(str).apply(lambda s: "Sample_" + s.split()[-1].strip())
    df21_raw = pd.read_csv(GEO_DIR / "GSE213621_FPKMs_allsamples.txt.gz", sep="\t", index_col=0)
    df21_raw.columns = [str(c).strip() for c in df21_raw.columns]
    m21 = m21[m21["sample_col"].isin(df21_raw.columns)].reset_index(drop=True)
    sub21 = df21_raw[m21["sample_col"].tolist()]
    # Exact algebraic conversion from FPKM to TPM: TPM_i = FPKM_i / sum(FPKM) * 1e6
    tpm21 = sub21.div(sub21.sum(axis=0), axis=1) * 1e6
    lin21 = {}
    for sym, _, _, _ in GENE_PANEL:
        if sym in tpm21.index:
            val = tpm21.loc[sym]
            if isinstance(val, pd.DataFrame):
                val = val.iloc[0]
            lin21[sym] = val.to_numpy(dtype=float)
    log21 = {k: np.log2(v + 1.0) for k, v in lin21.items()}
    f21 = m21["fibrotic stage"].astype(str).str.strip()
    case21 = f21.isin(["F2", "F3F4"]).to_numpy()
    ctrl21 = (f21 == "Control").to_numpy()
    assert int(case21.sum()) == 202 and int(ctrl21.sum()) == 69
    used21 = case21 | ctrl21
    used_gsms["GSE213621_Liver_RNAseq"] = set(m21.loc[used21, "!Sample_geo_accession"])
    de_rows.extend(compute_cohort_de("GSE213621_Liver_RNAseq", log21, case21, ctrl21, "Liver_MASH", "Fibrotic_MASH_F2F4_vs_Control"))
    audit_rows.append({
        "cohort_id": "GSE213621_Liver_RNAseq", "gse": "GSE213621", "platform": "Bulk RNA-seq (TPM; FPKM-rescaled; length-normalized)",
        "linear_unit": "TPM_FPKM_rescaled", "country_biobank": "USA (Duke University, Durham; PMID 36535507)", "tissue": "Human Liver",
        "disease_scope": "Fibrotic MASH F2-F4 (n=202) vs Control (n=69)", "role": "Primary_5Cohort_Liver_Meta",
        "n_case": int(case21.sum()), "n_ctrl": int(ctrl21.sum()), "n_total_used": int(used21.sum()),
        "genes_mapped_of_18": len(log21), "scale_audit": "log2(TPM_FPKM_rescaled+1)", "thrb_probe_id": "", "thra_probe_id": "",
        **_isoform_stats(lin21, log21, used21),
    })

    # --- Cohort 5: GSE48452 (Kiel, Germany; Affymetrix GPL11532; baseline NASH n=17 vs baseline Control n=12, excluding post-bariatric!) ---
    gpl11532_map = fetch_gpl11532_probe_map()
    m48, df48 = parse_series_matrix_meta_and_table(GEO_DIR / "GSE48452_series_matrix.txt.gz", load_table=True)
    assert df48 is not None
    not_after = m48["bariatric surgery"].astype(str).str.lower() != "after surgery"
    case48_mask = (m48["group"].astype(str).str.lower() == "nash") & not_after
    ctrl48_mask = (m48["group"].astype(str).str.lower() == "control") & not_after
    case48_gsms = m48.loc[case48_mask, "!Sample_geo_accession"].tolist()
    ctrl48_gsms = m48.loc[ctrl48_mask, "!Sample_geo_accession"].tolist()
    assert len(case48_gsms) == 17 and len(ctrl48_gsms) == 12
    cols48 = case48_gsms + ctrl48_gsms
    df48_log, sc48 = ensure_log2_scale(df48[cols48])
    log48, probes48 = collapse_probes_to_genes(df48_log, gpl11532_map, cols48)
    c48_m = np.array([True] * len(case48_gsms) + [False] * len(ctrl48_gsms))
    t48_m = ~c48_m
    used_gsms["GSE48452_Liver_GPL11532"] = set(cols48)
    de_rows.extend(compute_cohort_de("GSE48452_Liver_GPL11532", log48, c48_m, t48_m, "Liver_MASH", "Baseline_NASH_vs_Control"))
    audit_rows.append({
        "cohort_id": "GSE48452_Liver_GPL11532", "gse": "GSE48452", "platform": "GPL11532 (Affymetrix HuGene-1_1-st)",
        "linear_unit": "Microarray_log2_GPL11532", "country_biobank": "Germany (Kiel Univ. Hospital; PMID 23931760)", "tissue": "Human Liver",
        "disease_scope": "Baseline histologic NASH without F2-F4 restriction (n=17) vs baseline Control (n=12; post-bariatric excluded)", "role": "Primary_5Cohort_Liver_Meta",
        "n_case": len(case48_gsms), "n_ctrl": len(ctrl48_gsms), "n_total_used": len(cols48),
        "genes_mapped_of_18": len(log48), "scale_audit": sc48,
        "thrb_probe_id": probes48["THRB"], "thra_probe_id": probes48["THRA"],
        **_isoform_stats(None, log48, np.ones(len(cols48), dtype=bool)),
    })

    # --- Orthogonal Cardiac Comparator 1: GSE116250 (Univ. of Colorado Anschutz; Human LV Bulk RNA-seq RPKM; 50 HF vs 14 NF) ---
    m116, _ = parse_series_matrix_meta_and_table(GEO_DIR / "GSE116250_series_matrix.txt.gz", load_table=False)
    m116["sample_col"] = m116["!Sample_title"].astype(str).str.strip()
    df116 = pd.read_csv(GEO_DIR / "GSE116250_rpkm.txt.gz", sep="\t")
    df116["Gene"] = df116["Gene"].astype(str).str.split(".").str[0].str.strip()
    df116["Common_name"] = df116["Common_name"].astype(str).str.strip()
    m116 = m116[m116["sample_col"].isin(df116.columns)].reset_index(drop=True)
    assert len(m116) == 64
    scols116 = m116["sample_col"].tolist()
    lin116 = {}
    for sym, ens, _, _ in GENE_PANEL:
        sub_g = df116[df116["Gene"] == ens]
        if sub_g.empty:
            sub_g = df116[df116["Common_name"] == sym]
        if not sub_g.empty:
            lin116[sym] = sub_g.iloc[0][scols116].to_numpy(dtype=float)
    log116 = {k: np.log2(v + 1.0) for k, v in lin116.items()}
    dis116 = m116["disease"].astype(str).str.lower()
    case116 = dis116.isin(["dilated cardiomyopathy", "ischemic cardiomyopathy"]).to_numpy()
    ctrl116 = (dis116 == "non-failing").to_numpy()
    assert int(case116.sum()) == 50 and int(ctrl116.sum()) == 14
    used116 = case116 | ctrl116
    used_gsms["GSE116250_Heart_LV_RNAseq"] = set(m116.loc[used116, "!Sample_geo_accession"])
    de_rows.extend(compute_cohort_de("GSE116250_Heart_LV_RNAseq", log116, case116, ctrl116, "Heart_LV_Myocardium", "HeartFailure_DCM_ICM_vs_NonFailing"))
    audit_rows.append({
        "cohort_id": "GSE116250_Heart_LV_RNAseq", "gse": "GSE116250", "platform": "Bulk RNA-seq (RPKM; length-normalized)",
        "linear_unit": "RPKM", "country_biobank": "USA (Univ. of Colorado Anschutz Human Cardiac Tissue Bank; PMID 30419824 — NOT pooled)", "tissue": "Human Heart Left Ventricle",
        "disease_scope": "End-stage heart failure (37 DCM + 13 ICM = 50) vs non-failing donor LV (n=14)", "role": "Orthogonal_Cardiac_Comparator",
        "n_case": int(case116.sum()), "n_ctrl": int(ctrl116.sum()), "n_total_used": int(used116.sum()),
        "genes_mapped_of_18": len(log116), "scale_audit": "log2(RPKM+1)", "thrb_probe_id": "", "thra_probe_id": "",
        **_isoform_stats(lin116, log116, used116),
    })

    # --- Orthogonal Cardiac Comparator 2: GSE57338 (UPenn; Human LV Affymetrix GPL11532 matching GSE48452!; 177 HF vs 136 NF) ---
    m57, df57 = parse_series_matrix_meta_and_table(GEO_DIR / "GSE57338_series_matrix.txt.gz", load_table=True)
    assert df57 is not None
    hf57 = m57["heart failure"].astype(str).str.lower()
    case57_gsms = m57.loc[hf57 == "yes", "!Sample_geo_accession"].tolist()
    ctrl57_gsms = m57.loc[hf57 == "no", "!Sample_geo_accession"].tolist()
    assert len(case57_gsms) == 177 and len(ctrl57_gsms) == 136
    cols57 = case57_gsms + ctrl57_gsms
    df57_log, sc57 = ensure_log2_scale(df57[cols57])
    log57, probes57 = collapse_probes_to_genes(df57_log, gpl11532_map, cols57)
    # Strictly assert identical GPL11532 probe IDs across liver GSE48452 and heart GSE57338!
    assert probes48["THRB"] == probes57["THRB"] == "8085797", f"THRB probe mismatch: {probes48['THRB']} vs {probes57['THRB']}"
    assert probes48["THRA"] == probes57["THRA"] == "8007008", f"THRA probe mismatch: {probes48['THRA']} vs {probes57['THRA']}"
    print(f"[PASS] Verified identical GPL11532 probes across GSE48452 & GSE57338: THRB={probes48['THRB']}, THRA={probes48['THRA']} (antisense NR1D1 8014956 excluded)")
    c57_m = np.array([True] * len(case57_gsms) + [False] * len(ctrl57_gsms))
    t57_m = ~c57_m
    used_gsms["GSE57338_Heart_LV_GPL11532"] = set(cols57)
    de_rows.extend(compute_cohort_de("GSE57338_Heart_LV_GPL11532", log57, c57_m, t57_m, "Heart_LV_Myocardium", "HeartFailure_vs_NonFailing"))
    audit_rows.append({
        "cohort_id": "GSE57338_Heart_LV_GPL11532", "gse": "GSE57338", "platform": "GPL11532 (Affymetrix HuGene-1_1-st; matches GSE48452)",
        "linear_unit": "Microarray_log2_GPL11532", "country_biobank": "USA (Univ. of Pennsylvania; PMID 25528681 — NOT pooled)", "tissue": "Human Heart Left Ventricle",
        "disease_scope": "End-stage heart failure (95 ICM + 82 DCM = 177) vs non-failing donor LV (n=136)", "role": "Orthogonal_Cardiac_Comparator",
        "n_case": len(case57_gsms), "n_ctrl": len(ctrl57_gsms), "n_total_used": len(cols57),
        "genes_mapped_of_18": len(log57), "scale_audit": sc57,
        "thrb_probe_id": probes57["THRB"], "thra_probe_id": probes57["THRA"],
        **_isoform_stats(None, log57, np.ones(len(cols57), dtype=bool)),
    })

    # STRICT ALL-COHORT ZERO-GSM-OVERLAP ASSERTION
    all_gsms: set[str] = set()
    tot_n = 0
    for cid, gset in used_gsms.items():
        ov = all_gsms & gset
        assert not ov, f"GSM overlap detected in {cid}: {ov}"
        all_gsms |= gset
        tot_n += len(gset)
    assert len(all_gsms) == tot_n
    print(f"[PASS] All-cohort GSM zero-overlap asserted across {len(used_gsms)} cohorts ({tot_n} unique GSMs, 0 overlap)")

    single_df = pd.DataFrame(de_rows)
    primary_5 = [
        "GSE126848_Liver_RNAseq",
        "GSE162694_Liver_RNAseq",
        "GSE130970_Liver_RNAseq",
        "GSE213621_Liver_RNAseq",
        "GSE48452_Liver_GPL11532",
    ]
    rnaseq_4 = primary_5[:4]

    meta_5_rows = compute_meta_rows("META_5COHORT_MASH_ALL", "Liver_MASH_Primary_5Cohort", "MASH_vs_Control_AllPlatforms", single_df, primary_5)
    meta_4_rows = compute_meta_rows("META_4COHORT_MASH_RNASEQ", "Liver_MASH_RNAseq_4Cohort", "MASH_vs_Control_RNAseqOnly", single_df, rnaseq_4)

    # Leave-one-cohort-out (LOCO) sensitivity across the 5 liver cohorts for ALL 18 panel genes
    loco_rows: list[dict[str, Any]] = []
    for dropped in primary_5:
        kept = [c for c in primary_5 if c != dropped]
        tag = dropped.split("_")[0]
        loco_rows.extend(compute_meta_rows(f"LOCO_DROP_{tag}", "Liver_MASH_LOCO_Sens", f"Drop_{tag}", single_df, kept, genes_subset=PANEL_SYMBOLS))

    full_expr_df = pd.concat([single_df, pd.DataFrame(meta_5_rows), pd.DataFrame(meta_4_rows), pd.DataFrame(loco_rows)], ignore_index=True)
    audit_df = pd.DataFrame(audit_rows)

    audit_df.to_csv(BASE_DIR / "geo_thrb_cohort_audit.csv", index=False)
    full_expr_df.to_csv(BASE_DIR / "geo_thrb_expression_results.csv", index=False)
    print(f"[PASS] Saved geo_thrb_cohort_audit.csv ({len(audit_df)} cohorts) & geo_thrb_expression_results.csv ({len(full_expr_df)} rows)")
    return audit_df, full_expr_df


def main() -> None:
    fetch_opentargets_and_trials()
    fetch_and_verify_variants()
    audit_df, expr_df = run_geo_transcriptomics()

    print("\n=== Cohort Isoform Ratio Audit (Separated Strictly by Unit: Length-Normalized TPM/RPKM, Raw-Count CPM, Matched GPL11532) ===")
    print(audit_df[["cohort_id", "linear_unit", "n_total_used", "thrb_probe_id", "thra_probe_id", "thrb_median_linear", "thra_median_linear", "thrb_to_thra_linear_ratio", "thrb_mean_log2", "thra_mean_log2", "thrb_minus_thra_log2"]].to_string(index=False))

    print("\n=== 5-Cohort MASH Liver Meta-Analysis (All Platforms) ===")
    m5 = expr_df[expr_df["cohort_id"] == "META_5COHORT_MASH_ALL"][
        ["gene", "k_cohorts", "n_case", "n_ctrl", "log2fc_dl", "q_bh_dl", "q_bh_hksj", "hedges_g_dl", "q_bh_g_dl", "q_bh_g_hksj", "i2_g_pct"]
    ]
    print(m5.to_string(index=False))

    print("\n=== Full 18-Gene LOCO Directionality & Range Check ===")
    loco = expr_df[expr_df["cohort_id"].str.startswith("LOCO_DROP_")]
    loco_sum = loco.groupby("gene").agg(
        n_loco=("cohort_id", "count"),
        min_g=("hedges_g_dl", "min"),
        max_g=("hedges_g_dl", "max"),
        max_q_dl=("q_bh_g_dl", "max"),
        max_q_hksj=("q_bh_g_hksj", "max"),
    ).reindex(PANEL_SYMBOLS)
    print(loco_sum.to_string())

    print("\n=== Orthogonal Human Heart LV Comparators (GSE116250 RNA-seq & GSE57338 GPL11532) ===")
    hrt = expr_df[(expr_df["cohort_id"].isin(["GSE116250_Heart_LV_RNAseq", "GSE57338_Heart_LV_GPL11532"])) & (expr_df["gene"].isin(["THRB", "THRA", "DIO1", "DIO2", "DIO3", "COL1A1", "TIMP1"]))][
        ["cohort_id", "gene", "mean_case", "mean_ctrl", "log2fc", "hedges_g", "p_val", "q_bh"]
    ]
    print(hrt.to_string(index=False))


if __name__ == "__main__":
    main()
