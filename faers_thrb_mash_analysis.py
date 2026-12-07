"""Pillar 2: Official FDA FAERS Quarterly ASCII (2025Q3-2026Q3) Thyroid Hormone
Receptor Beta Agonist (Resmetirom) vs. MASH & Non-Selective Thyroid Hormone
Comparators, plus Section-Scoped 2026 DailyMed SPL XML & Official Drugs@FDA Audit.

Executes:
1. Embedded production unit-test suite exercising the exact streaming ZIP reader on
   synthetic multi-quarter FAERS archives ($-delimited DEMO/DRUG/INDI/REAC/OUTC/THER/DELETE):
   - 3-tier DELETE case accounting (unique DELETE IDs, matched DEMO IDs, removed DEMO rows)
   - Latest-(CASEVERSION, PRIMARYID) deduplication per CASEID across quarters
   - Whole-token single-agent drug matching isolating Resmetirom, Obeticholic acid,
     Pioglitazone, Semaglutide, and Levothyroxine from fixed-dose combinations
     (e.g., ACTOPLUS MET pioglitazone/metformin, DUETACT, OSENI, levothyroxine/liothyronine)
     and topical formulations (\bGEL\b/\bSOLUTION\b with "GELATIN CAPSULE" negative test),
     while preserving oral tablets even when FAERS ASCII miscodes route as 'Topical'
   - 5-category ISO 3166-1 alpha-2 country classification preserving 'NA' (Namibia) as
     Known_NonUS, separating supranational 'EU', and flagging unassigned codes (ZZ/XK/XE/XG/XW)
   - Strict Primary-Suspect (ROLE_COD == 'PS') DRUG_SEQ linkage for BOTH INDI and THER
     (strictly omitting FDA_DT fallbacks by design; never labeling therapy duration as 'onset')
   - OpenFDA HTTP/JSON error handling (NOT_FOUND -> 0 vs RuntimeError on real API/schema errors)
2. Section-scoped 2026 DailyMed SPL XML & official FDA Drugs@FDA audit across five drugs:
   - REZDIFFRA (resmetirom, NDA217785; ORIG-1 Mar 14, 2024; SUPPL-6 Jul 24, 2026;
     Aug 5, 2026 SPL e67ea09f-a840-439c-86c8-f98585f978b2; Sec 5.1 Hepatotoxicity,
     Sec 5.2 Gallbladder, Sec 5.3/7.2/12.3 OATP1B1/OATP1B3/BCRP statin DDI caps:
     rosuvastatin/simvastatin <=20 mg, pravastatin/atorvastatin <=40 mg; Sec 7.1 CYP2C8
     clearance rules with gemfibrozil/clopidogrel; Sec 12.3 in vitro BSEP [ABCB11] inhibition)
   - WEGOVY (semaglutide, NDA215256; ORIG-1 Jun 4, 2021; SUPPL-24 Aug 15, 2025 MASH F2-F3
     accelerated approval; Jun 30, 2026 SPL ee06186f-2aa3-4990-a760-757579d8f77b)
   - ACTOS (pioglitazone, NDA021073; ORIG-1 Jul 15, 1999; Apr 9, 2025 SPL
     d2ddc491-88a9-4063-9150-443b4fa4330c; Boxed Warning: Congestive Heart Failure)
   - SYNTHROID (levothyroxine, NDA021402; ORIG-1 Jul 24, 2002; Feb 29, 2024 SPL
     1e11ad30-1041-4520-10b0-8f9d30d30fcc; cardiac arrhythmia/AFib & osteoporosis THRA benchmark)
   - OCALIVA (obeticholic acid, NDA207999; ORIG-1 May 27, 2016 strictly for PBC; FDA CRLs for
     MASH / REGENERATE terminated 2023; US PBC market withdrawn late 2025 post-COBALT;
     Drugs@FDA MarketingStatusID = 3 [Discontinued] and 0 active DailyMed SPLs)
3. Official 5-quarter FDA FAERS Quarterly ASCII (2025Q3-2026Q3; auto-downloads from
   https://fis.fda.gov/content/Exports/faers_ascii_{q}.zip whenever absent):
   - Five mutually exclusive single-agent PS arms (Resmetirom, Obeticholic acid,
     Pioglitazone, Semaglutide, Levothyroxine) across 18 explicit (Pure PT) & [Composite]
     endpoints and 6 strata (Global_PS, HCP_Only, Liver_MASH_Restricted, US_REPORTER,
     Known_NonUS_REPORTER, Age_Ge60)
   - Tightly converged separation-pruned multivariable binomial IRLS GLMs (statsmodels.GLM,
     tol=1e-10, max |grad| < 1e-6, max |beta| < 15.0, max SE < 10.0, post-outcome
     hospitalization excluded, >85% missing-sex collinearity/positivity guard omitting sex
     from primary models when either arm exceeds 85% missing sex, per contrast x stratum BH FDR)
   - Within-arm Resmetirom co-medication & negative-control calibration (adjusting negative
     controls for has_statin + has_glp1ra) PLUS explicit multiplicative DDI interaction GLMs
     (exposure + statin + exposure:statin + covariates) contrasting Resmetirom vs Semaglutide
     and Levothyroxine in Global_PS to isolate the Resmetirom x Statin interaction signal
   - Strictly PS DRUG_SEQ-linked THER duration forensics (start-to-stop & start-to-INIT_FDA_DT).

Tracked CSV outputs:
- fda_thrb_label_comparison.csv
- faers_thrb_cohort_audit.csv
- faers_thrb_results.csv
- faers_thrb_combo_benchmark.csv
- faers_thrb_multivariable_audit.csv
- faers_thrb_durations.csv
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import json
import math
import re
import tempfile
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / ".cache"
FAERS_DIR = CACHE_DIR / "faers_ascii"
DM_DIR = CACHE_DIR / "dailymed"
FAERS_DIR.mkdir(parents=True, exist_ok=True)
DM_DIR.mkdir(parents=True, exist_ok=True)

QUARTERS = ["2025q3", "2025q4", "2026q1", "2026q2", "2026q3"]

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "THRBMashFAERS/1.0 (academic)"})

DAILYMED_SPLS: list[dict[str, str]] = [
    {
        "brand": "REZDIFFRA", "generic": "Resmetirom", "nda": "NDA217785",
        "setid": "e67ea09f-a840-439c-86c8-f98585f978b2",
        "drug_class": "Selective THRB Agonist (MASH F2-F3 Accelerated Approval)",
    },
    {
        "brand": "WEGOVY", "generic": "Semaglutide", "nda": "NDA215256",
        "setid": "ee06186f-2aa3-4990-a760-757579d8f77b",
        "drug_class": "GLP-1R Agonist (Obesity, CV Risk, & Aug 2025 MASH F2-F3)",
    },
    {
        "brand": "ACTOS", "generic": "Pioglitazone", "nda": "NDA021073",
        "setid": "d2ddc491-88a9-4063-9150-443b4fa4330c",
        "drug_class": "PPAR-gamma Thiazolidinedione (T2D; Off-Label MASH Comparator)",
    },
    {
        "brand": "SYNTHROID", "generic": "Levothyroxine", "nda": "NDA021402",
        "setid": "1e11ad30-1041-4520-10b0-8f9d30d30fcc",
        "drug_class": "Non-Selective Thyroid Hormone T4 (Cardiac/Bone THRA Benchmark)",
    },
    {
        "brand": "OCALIVA", "generic": "Obeticholic Acid", "nda": "NDA207999",
        "setid": "",
        "drug_class": "FXR Agonist (PBC-Approved 2016; MASH CRLs/REGENERATE Terminated 2023; US PBC Market Withdrawn Late 2025 Post-COBALT)",
    },
]

# Whole-token single-agent and co-medication dictionaries
DRUG_TOKENS: dict[str, frozenset[str]] = {
    "RESMETIROM": frozenset({"RESMETIROM", "REZDIFFRA", "MGL3196"}),
    "OBETICHOLIC_ACID": frozenset({"OBETICHOLIC", "OCALIVA", "INT747"}),
    "PIOGLITAZONE": frozenset({"PIOGLITAZONE", "ACTOS"}),
    "PIOGLITAZONE_FDC_BRAND": frozenset({"ACTOPLUS", "DUETACT", "OSENI", "COMPETACT", "TANDEMACT"}),
    "SEMAGLUTIDE": frozenset({"SEMAGLUTIDE", "WEGOVY", "OZEMPIC", "RYBELSUS"}),
    "LEVOTHYROXINE": frozenset({"LEVOTHYROXINE", "SYNTHROID", "EUTHYROX", "LEVOXYL", "TIROSINT", "UNITHROID", "ELTROXIN", "LEVOTHROID"}),
    "THYROID_COMBO_EXCL": frozenset({"LIOTHYRONINE", "NOVOTHYRAL", "ARMOUR", "NPTHYROID", "THYROLAR"}),
    "COMED_STATIN": frozenset({
        "ATORVASTATIN", "LIPITOR", "ROSUVASTATIN", "CRESTOR", "SIMVASTATIN", "ZOCOR",
        "PRAVASTATIN", "PRAVACHOL", "LOVASTATIN", "MEVACOR", "FLUVASTATIN", "PITAVASTATIN", "LIVALO",
    }),
    "COMED_CAPPED_STATIN": frozenset({
        "ATORVASTATIN", "LIPITOR", "ROSUVASTATIN", "CRESTOR",
        "SIMVASTATIN", "ZOCOR", "PRAVASTATIN", "PRAVACHOL",
    }),
    "COMED_GLP1RA": frozenset({
        "SEMAGLUTIDE", "WEGOVY", "OZEMPIC", "RYBELSUS",
        "TIRZEPATIDE", "MOUNJARO", "ZEPBOUND",
        "LIRAGLUTIDE", "VICTOZA", "SAXENDA", "DULAGLUTIDE", "TRULICITY",
    }),
    "COMED_SGLT2I": frozenset({
        "EMPAGLIFLOZIN", "JARDIANCE", "DAPAGLIFLOZIN", "FARXIGA", "FORXIGA",
        "CANAGLIFLOZIN", "INVOKANA", "ERTUGLIFLOZIN", "STEGLATRO", "SOTAGLIFLOZIN",
    }),
    "NEGCTRL_PANTOPRAZOLE": frozenset({"PANTOPRAZOLE", "PROTONIX"}),
    "NEGCTRL_AMLODIPINE": frozenset({"AMLODIPINE", "NORVASC"}),
    "NEGCTRL_LOSARTAN": frozenset({"LOSARTAN", "COZAAR"}),
}

MGL3196_RE = re.compile(r"\bMGL[-\s]?3196\b")
INT747_RE = re.compile(r"\bINT[-\s]?747\b")
TOKEN_RE = re.compile(r"[A-Z0-9]+")
TOPICAL_FORM_RE = re.compile(r"\b(?:CREAM|FOAM|OINTMENT|LOTION|SHAMPOO|CUTANEOUS|GEL|SOLUTION)\b")

# Official 249 ISO 3166-1 alpha-2 codes (preserving 'NA' = Namibia; separating 'EU'; flagging ZZ/XK/XE/XG/XW)
ISO3166_ALPHA2: frozenset[str] = frozenset({
    "AD", "AE", "AF", "AG", "AI", "AL", "AM", "AO", "AQ", "AR", "AS", "AT", "AU", "AW", "AX", "AZ",
    "BA", "BB", "BD", "BE", "BF", "BG", "BH", "BI", "BJ", "BL", "BM", "BN", "BO", "BQ", "BR", "BS",
    "BT", "BV", "BW", "BY", "BZ", "CA", "CC", "CD", "CF", "CG", "CH", "CI", "CK", "CL", "CM", "CN",
    "CO", "CR", "CU", "CV", "CW", "CX", "CY", "CZ", "DE", "DJ", "DK", "DM", "DO", "DZ", "EC", "EE",
    "EG", "EH", "ER", "ES", "ET", "FI", "FJ", "FK", "FM", "FO", "FR", "GA", "GB", "GD", "GE", "GF",
    "GG", "GH", "GI", "GL", "GM", "GN", "GP", "GQ", "GR", "GS", "GT", "GU", "GW", "GY", "HK", "HM",
    "HN", "HR", "HT", "HU", "ID", "IE", "IL", "IM", "IN", "IO", "IQ", "IR", "IS", "IT", "JE", "JM",
    "JO", "JP", "KE", "KG", "KH", "KI", "KM", "KN", "KP", "KR", "KW", "KY", "KZ", "LA", "LB", "LC",
    "LI", "LK", "LR", "LS", "LT", "LU", "LV", "LY", "MA", "MC", "MD", "ME", "MF", "MG", "MH", "MK",
    "ML", "MM", "MN", "MO", "MP", "MQ", "MR", "MS", "MT", "MU", "MV", "MW", "MX", "MY", "MZ", "NA",
    "NC", "NE", "NF", "NG", "NI", "NL", "NO", "NP", "NR", "NU", "NZ", "OM", "PA", "PE", "PF", "PG",
    "PH", "PK", "PL", "PM", "PN", "PR", "PS", "PT", "PW", "PY", "QA", "RE", "RO", "RS", "RU", "RW",
    "SA", "SB", "SC", "SD", "SE", "SG", "SH", "SI", "SJ", "SK", "SL", "SM", "SN", "SO", "SR", "SS",
    "ST", "SV", "SX", "SY", "SZ", "TC", "TD", "TF", "TG", "TH", "TJ", "TK", "TL", "TM", "TN", "TO",
    "TR", "TT", "TV", "TW", "TZ", "UA", "UG", "UM", "US", "UY", "UZ", "VA", "VC", "VE", "VG", "VI",
    "VN", "VU", "WF", "WS", "YE", "YT", "ZA", "ZM", "ZW",
})
HCP_OCCP_CODES: frozenset[str] = frozenset({"MD", "PH", "HP", "OT", "RN"})

# Strict PS DRUG_SEQ-linked Indication Dictionaries (MedDRA Uppercase)
MASH_LIVER_INDI_PTS: frozenset[str] = frozenset({
    "NON-ALCOHOLIC STEATOHEPATITIS",
    "METABOLIC DYSFUNCTION-ASSOCIATED STEATOHEPATITIS",
    "METABOLIC DYSFUNCTION-ASSOCIATED STEATOTIC LIVER DISEASE",
    "NON-ALCOHOLIC FATTY LIVER DISEASE",
    "STEATOHEPATITIS",
    "HEPATIC STEATOSIS",
    "FATTY LIVER",
    "HEPATIC FIBROSIS",
    "LIVER FIBROSIS",
    "HEPATIC CIRRHOSIS",
    "CIRRHOSIS",
    "LIVER DISORDER",
    "CHRONIC HEPATITIS",
    "PRIMARY BILIARY CHOLANGITIS",
    "PRIMARY BILIARY CIRRHOSIS",
    "CHOLESTATIC LIVER DISEASE",
})
PURE_MASH_MASLD_PTS: frozenset[str] = frozenset({
    "NON-ALCOHOLIC STEATOHEPATITIS",
    "METABOLIC DYSFUNCTION-ASSOCIATED STEATOHEPATITIS",
    "METABOLIC DYSFUNCTION-ASSOCIATED STEATOTIC LIVER DISEASE",
    "NON-ALCOHOLIC FATTY LIVER DISEASE",
    "STEATOHEPATITIS",
    "HEPATIC STEATOSIS",
    "FATTY LIVER",
    "HEPATIC FIBROSIS",
    "LIVER FIBROSIS",
    "HEPATIC CIRRHOSIS",
})
THYROID_INDI_PTS: frozenset[str] = frozenset({
    "HYPOTHYROIDISM", "PRIMARY HYPOTHYROIDISM", "AUTOIMMUNE THYROIDITIS",
    "HASHIMOTO'S THYROIDITIS", "THYROID HORMONES DECREASED", "SUBCLINICAL HYPOTHYROIDISM",
    "CONGENITAL HYPOTHYROIDISM", "THYROIDECTOMY", "THYROID CANCER", "GOITRE", "MYXOEDEMA",
})
T2D_OBESITY_INDI_PTS: frozenset[str] = frozenset({
    "TYPE 2 DIABETES MELLITUS", "DIABETES MELLITUS", "WEIGHT CONTROL", "OBESITY",
    "OVERWEIGHT", "WEIGHT DECREASED", "GLYCATED HAEMOGLOBIN INCREASED", "INSULIN RESISTANCE",
})

# 16 Explicit (Pure PT) & [Composite] Safety Endpoints
ENDPOINTS: list[tuple[str, str, frozenset[str]]] = [
    ("Hepatobiliary / DILI [Composite]", "Composite", frozenset({
        "DRUG-INDUCED LIVER INJURY", "HEPATOTOXICITY", "HEPATIC FUNCTION ABNORMAL",
        "LIVER FUNCTION TEST ABNORMAL", "LIVER FUNCTION TEST INCREASED", "HEPATIC ENZYME INCREASED",
        "HEPATIC FAILURE", "ACUTE HEPATIC FAILURE", "HEPATITIS", "HEPATITIS ACUTE",
        "CHOLESTATIC LIVER INJURY", "CHOLESTASIS", "JAUNDICE", "HYPERBILIRUBINAEMIA",
        "BLOOD BILIRUBIN INCREASED", "TRANSAMINASES INCREASED", "ALANINE AMINOTRANSFERASE INCREASED",
        "ASPARTATE AMINOTRANSFERASE INCREASED", "GAMMA-GLUTAMYLTRANSFERASE INCREASED",
        "BLOOD ALKALINE PHOSPHATASE INCREASED", "LIVER INJURY", "HEPATOCELLULAR INJURY",
        "HEPATIC CIRRHOSIS", "AUTOIMMUNE HEPATITIS",
    })),
    ("Transaminases Increased [Composite]", "Composite", frozenset({
        "TRANSAMINASES INCREASED", "ALANINE AMINOTRANSFERASE INCREASED",
        "ASPARTATE AMINOTRANSFERASE INCREASED", "HEPATIC ENZYME INCREASED",
        "LIVER FUNCTION TEST INCREASED", "LIVER FUNCTION TEST ABNORMAL",
    })),
    ("Gallbladder / Cholelithiasis [Composite]", "Composite", frozenset({
        "CHOLELITHIASIS", "CHOLECYSTITIS", "CHOLECYSTITIS ACUTE", "CHOLECYSTITIS CHRONIC",
        "BILIARY COLIC", "CHOLEDOCHOLITHIASIS", "GALLBLADDER DISORDER", "GALLBLADDER PAIN",
        "GALLBLADDER OBSTRUCTION", "CHOLANGITIS", "CHOLANGITIS ACUTE", "CHOLECYSTECTOMY",
    })),
    ("Pruritus (Pure PT)", "Pure_PT", frozenset({"PRURITUS"})),
    ("Diarrhoea (Pure PT)", "Pure_PT", frozenset({"DIARRHOEA"})),
    ("Nausea / Vomiting [Composite]", "Composite", frozenset({
        "NAUSEA", "VOMITING", "RETCHING",
    })),
    ("Pancreatitis [Composite]", "Composite", frozenset({
        "PANCREATITIS", "PANCREATITIS ACUTE", "PANCREATITIS CHRONIC",
        "PANCREATITIS NECROTISING", "OBSTRUCTIVE PANCREATITIS", "LIPASE INCREASED", "AMYLASE INCREASED",
    })),
    ("Atrial Fibrillation / Flutter [Composite]", "Composite", frozenset({
        "ATRIAL FIBRILLATION", "ATRIAL FLUTTER", "SUPRAVENTRICULAR TACHYCARDIA",
        "ARRHYTHMIA SUPRAVENTRICULAR",
    })),
    ("Palpitations / Tachycardia [Composite]", "Composite", frozenset({
        "PALPITATIONS", "TACHYCARDIA", "HEART RATE INCREASED", "SINUS TACHYCARDIA",
        "HEART RATE IRREGULAR", "ARRHYTHMIA",
    })),
    ("Hyperthyroidism / Thyrotoxicosis [Composite]", "Composite", frozenset({
        "HYPERTHYROIDISM", "THYROTOXICOSIS", "THYROID STIMULATING HORMONE DECREASED",
        "BLOOD THYROID STIMULATING HORMONE DECREASED", "THYROXINE FREE INCREASED",
        "TRIIODOTHYRONINE FREE INCREASED", "THYROID STORM", "THYROTOXIC CRISIS",
    })),
    ("Bone Fracture / Osteoporosis [Composite]", "Composite", frozenset({
        "OSTEOPOROSIS", "OSTEOPENIA", "BONE DENSITY DECREASED", "FRACTURE", "HIP FRACTURE",
        "SPINAL COMPRESSION FRACTURE", "WRIST FRACTURE", "FEMUR FRACTURE", "ANKLE FRACTURE",
        "RIB FRACTURE", "HUMERUS FRACTURE", "PATHOLOGICAL FRACTURE", "STRESS FRACTURE",
        "VERTEBRAL FRACTURE", "FOOT FRACTURE", "LOWER LIMB FRACTURE", "UPPER LIMB FRACTURE",
    })),
    ("Myopathy / Rhabdomyolysis / CPK [Composite]", "Composite", frozenset({
        "MYOPATHY", "RHABDOMYOLYSIS", "BLOOD CREATINE PHOSPHOKINASE INCREASED",
        "MYOSITIS", "NECROTISING MYOSITIS", "MUSCLE INJURY", "MYOGLOBINURIA",
        "MYOGLOBIN BLOOD INCREASED", "MUSCULAR WEAKNESS", "MYALGIA",
    })),
    ("Myalgia (Pure PT)", "Pure_PT", frozenset({"MYALGIA"})),
    ("Rhabdomyolysis (Pure PT)", "Pure_PT", frozenset({"RHABDOMYOLYSIS"})),
    ("Blood Creatine Phosphokinase Increased (Pure PT)", "Pure_PT", frozenset({"BLOOD CREATINE PHOSPHOKINASE INCREASED"})),
    ("Acute Kidney Injury / eGFR Decreased [Composite]", "Composite", frozenset({
        "ACUTE KIDNEY INJURY", "RENAL IMPAIRMENT", "RENAL FAILURE",
        "GLOMERULAR FILTRATION RATE DECREASED", "BLOOD CREATININE INCREASED",
        "CHRONIC KIDNEY DISEASE", "END STAGE RENAL DISEASE", "AZOTAEMIA", "OLIGURIA", "ANURIA",
    })),
    ("Fluid Retention / Heart Failure [Composite]", "Composite", frozenset({
        "FLUID RETENTION", "FLUID OVERLOAD", "HYPERVOLAEMIA", "OEDEMA", "OEDEMA PERIPHERAL",
        "PERIPHERAL SWELLING", "GENERALISED OEDEMA", "PULMONARY OEDEMA",
        "CARDIAC FAILURE", "CARDIAC FAILURE CONGESTIVE", "HEART FAILURE", "ASCITES",
    })),
    ("Fatal Outcome (OUTC=DE)", "Outcome_Flag", frozenset({"__OUTC_DE__"})),
]


# ---------------------------------------------------------------------------
# Strict OpenFDA JSON Error-Handling Helper
# ---------------------------------------------------------------------------
def parse_openfda_count_response(status_code: int, payload: dict[str, Any], url: str) -> int:
    """Distinguish true OpenFDA zero-match NOT_FOUND from real API/endpoint failures."""
    if status_code == 200:
        total = payload.get("meta", {}).get("results", {}).get("total")
        if total is None:
            raise RuntimeError(f"Malformed OpenFDA 200 payload missing meta.results.total for {url}")
        return int(total)
    err = payload.get("error") or {}
    code = str(err.get("code", "")).upper()
    msg = str(err.get("message", ""))
    if status_code == 404 and code == "NOT_FOUND" and "no matches found" in msg.lower():
        return 0
    raise RuntimeError(f"OpenFDA error HTTP {status_code} ({code}: {msg}) for {url}")


# ---------------------------------------------------------------------------
# Normalization & Classification Helpers
# ---------------------------------------------------------------------------
def classify_country(raw_val: str) -> str:
    """5-category ISO 3166-1 alpha-2 country classification preserving 'NA' (Namibia) as Known_NonUS."""
    val = (raw_val or "").strip().upper()
    if not val or val in {"COUNTRY NOT SPECIFIED", "UNK", "UNKNOWN", "NS", "NONE"}:
        return "Unknown_Missing"
    if val == "US":
        return "US"
    if val == "EU":
        return "Supranational_EU"
    if val in ISO3166_ALPHA2:
        return "Known_NonUS"
    return "Unassigned_or_Invalid"


def match_drug_class(drugname: str, prod_ai: str, route: str = "", dose_form: str = "") -> set[str]:
    """Whole-token matcher isolating five single-agent systemic drugs from FDCs & topical formulations.
    Explicitly preserves oral tablets/capsules even when FAERS ASCII miscodes route as 'Topical',
    and guards 'GELATIN CAPSULE' via strict word boundaries on topical form tokens.
    """
    dn_up = (drugname or "").upper()
    pa_up = (prod_ai or "").upper()
    df_up = (dose_form or "").upper()
    txt = f"{dn_up} {pa_up}"
    toks = set(TOKEN_RE.findall(txt))
    # For injectable semaglutide pens, "SOLUTION" is a parenteral injection, NOT topical!
    form_txt = f"{dn_up} {df_up}"
    is_topical_oral_excl = bool(TOPICAL_FORM_RE.search(form_txt)) and ("INJECT" not in form_txt) and ("SUBCUT" not in (route or "").upper())
    matched: set[str] = set()

    if (toks & DRUG_TOKENS["RESMETIROM"]) or MGL3196_RE.search(txt):
        matched.add("TOPICAL_EXCL" if is_topical_oral_excl else "RESMETIROM")

    if (toks & DRUG_TOKENS["OBETICHOLIC_ACID"]) or INT747_RE.search(txt):
        matched.add("TOPICAL_EXCL" if is_topical_oral_excl else "OBETICHOLIC_ACID")

    if (toks & DRUG_TOKENS["PIOGLITAZONE"]) or (toks & DRUG_TOKENS["PIOGLITAZONE_FDC_BRAND"]):
        if (toks & DRUG_TOKENS["PIOGLITAZONE_FDC_BRAND"]) or ("METFORMIN" in toks) or ("GLIMEPIRIDE" in toks) or ("ALOGLIPTIN" in toks) or ("\\" in pa_up and "PIOGLITAZONE" in pa_up):
            matched.add("PIOGLITAZONE_FDC_EXCL")
        elif is_topical_oral_excl:
            matched.add("TOPICAL_EXCL")
        else:
            matched.add("PIOGLITAZONE")

    if toks & DRUG_TOKENS["SEMAGLUTIDE"]:
        if "\\" in pa_up and "SEMAGLUTIDE" in pa_up:
            matched.add("SEMAGLUTIDE_FDC_EXCL")
        else:
            matched.add("SEMAGLUTIDE")

    if toks & DRUG_TOKENS["LEVOTHYROXINE"]:
        if (toks & DRUG_TOKENS["THYROID_COMBO_EXCL"]) or ("\\" in pa_up and "LEVOTHYROXINE" in pa_up):
            matched.add("THYROID_FDC_EXCL")
        elif is_topical_oral_excl and ("ORAL" not in form_txt) and ("INJECT" not in form_txt):
            matched.add("TOPICAL_EXCL")
        else:
            matched.add("LEVOTHYROXINE")

    for cm in (
        "COMED_STATIN", "COMED_CAPPED_STATIN", "COMED_GLP1RA", "COMED_SGLT2I",
        "NEGCTRL_PANTOPRAZOLE", "NEGCTRL_AMLODIPINE", "NEGCTRL_LOSARTAN",
    ):
        if toks & DRUG_TOKENS[cm]:
            matched.add(cm)
    return matched


def classify_indication(pt_raw: str) -> set[str]:
    pt = (pt_raw or "").strip().upper()
    out: set[str] = set()
    if pt in MASH_LIVER_INDI_PTS:
        out.add("LIVER_MASH_PBC")
    if pt in PURE_MASH_MASLD_PTS:
        out.add("PURE_MASH_MASLD")
    if pt in THYROID_INDI_PTS:
        out.add("THYROID")
    if pt in T2D_OBESITY_INDI_PTS:
        out.add("T2D_OBESITY")
    return out


def parse_age_years(val_str: str, cod_str: str) -> float | None:
    s = (val_str or "").strip()
    if not s:
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    if v < 0:
        return None
    c = (cod_str or "").strip().upper()
    if c == "YR":
        yr = v
    elif c == "DEC":
        yr = v * 10.0
    elif c == "MON":
        yr = v / 12.0
    elif c == "WK":
        yr = v / 52.1775
    elif c == "DY":
        yr = v / 365.25
    elif c == "HR":
        yr = v / 8766.0
    else:
        return None
    return yr if 0.0 <= yr <= 115.0 else None


def parse_faers_date(raw: str) -> dt.date | None:
    s = (raw or "").strip()
    if len(s) == 8 and s.isdigit():
        try:
            d = dt.date(int(s[:4]), int(s[4:6]), int(s[6:8]))
            if dt.date(1990, 1, 1) <= d <= dt.date(2027, 1, 1):
                return d
        except ValueError:
            return None
    return None


# ---------------------------------------------------------------------------
# 1. Official FDA Drugs@FDA & Section-Scoped 2026 DailyMed SPL XML Audit
# ---------------------------------------------------------------------------
def ensure_drugsatfda_bulk_zip() -> Path:
    dest = DM_DIR / "drugsatfda.zip"
    if not dest.exists() or dest.stat().st_size < 1_000_000:
        r = SESSION.get("https://www.fda.gov/media/89850/download?attachment", timeout=90, allow_redirects=True)
        r.raise_for_status()
        dest.write_bytes(r.content)
    return dest


def fetch_drugsfda_metadata(brand: str, nda: str) -> dict[str, str]:
    """Query OpenFDA Drugs@FDA with strict NOT_FOUND/RuntimeError handling, falling back strictly on
    HTTP 429 rate-limit to official FDA Drugs@FDA bulk ZIP (Products/MarketingStatus/Submissions).
    """
    url = "https://api.fda.gov/drug/drugsfda.json"
    openfda_status = "fallback_bulk_zip"
    r = SESSION.get(url, params={"search": f'application_number:"{nda}"', "limit": 1}, timeout=15)
    if r.status_code == 200:
        payload = r.json()
        n_hits = parse_openfda_count_response(r.status_code, payload, url)
        openfda_status = f"OpenFDA_200(n={n_hits})"
    elif r.status_code != 429:
        payload = r.json() if "json" in r.headers.get("content-type", "").lower() else {}
        n_hits = parse_openfda_count_response(r.status_code, payload, url)
        if n_hits != 0:
            raise RuntimeError(f"Unexpected count {n_hits} on HTTP {r.status_code} for {url}")
        openfda_status = "OpenFDA_NOT_FOUND(0)"

    # Authoritative official FDA Drugs@FDA bulk flat-file ZIP for complete MarketingStatus & Submissions
    appl_no = re.sub(r"[^0-9]", "", nda).zfill(6)
    zpath = ensure_drugsatfda_bulk_zip()
    class_lookup: dict[str, str] = {}
    ms_lookup: dict[str, str] = {}
    ms_ids: set[str] = set()
    ap_subs: list[tuple[str, str, str, str]] = []
    with zipfile.ZipFile(zpath) as zf:
        with zf.open("SubmissionClass_Lookup.txt") as fc:
            for row in csv.DictReader(io.TextIOWrapper(fc, encoding="latin-1"), delimiter="\t"):
                class_lookup[row.get("SubmissionClassCodeID", "")] = row.get("SubmissionClassCodeDescription", "")
        with zf.open("MarketingStatus_Lookup.txt") as fm:
            for row in csv.DictReader(io.TextIOWrapper(fm, encoding="latin-1"), delimiter="\t"):
                ms_lookup[row.get("MarketingStatusID", "")] = row.get("MarketingStatusDescription", "")
        with zf.open("MarketingStatus.txt") as fms:
            for row in csv.DictReader(io.TextIOWrapper(fms, encoding="latin-1"), delimiter="\t"):
                if row.get("ApplNo", "").zfill(6) == appl_no:
                    ms_ids.add(row.get("MarketingStatusID", ""))
        with zf.open("Submissions.txt") as fs:
            for row in csv.DictReader(io.TextIOWrapper(fs, encoding="latin-1"), delimiter="\t"):
                if row.get("ApplNo", "").zfill(6) == appl_no and row.get("SubmissionStatus") == "AP":
                    dt_s = (row.get("SubmissionStatusDate") or "")[:10]
                    cid = row.get("SubmissionClassCodeID", "")
                    ap_subs.append((row.get("SubmissionType", ""), row.get("SubmissionNo", ""), dt_s, class_lookup.get(cid, "")))
    ap_subs.sort(key=lambda x: x[2])
    orig_s = [s for s in ap_subs if s[0] == "ORIG"]
    suppl_s = [s for s in ap_subs if s[0] == "SUPPL"]
    assert orig_s, f"Missing ORIG approval date in Drugs@FDA for {brand} ({nda})"
    ms_desc = "; ".join(sorted(ms_lookup.get(mid, mid) for mid in ms_ids)) if ms_ids else "Unknown"
    recent = "; ".join(f"SUPPL-{s[1]}:{s[2]} ({s[3]})" for s in suppl_s if s[2] >= "2024-01-01")
    return {
        "orig_approval_date": orig_s[0][2],
        "latest_suppl_date": suppl_s[-1][2] if suppl_s else "",
        "marketing_status": ms_desc,
        "recent_supplements": recent if recent else (f"SUPPL-{suppl_s[-1][1]}:{suppl_s[-1][2]}" if suppl_s else ""),
        "drugsfda_source": f"FDA_DrugsAtFDA_BulkZIP|{openfda_status}",
    }


def audit_dailymed_and_drugsfda() -> pd.DataFrame:
    ns = {"hl7": "urn:hl7-org:v3"}
    rows: list[dict[str, Any]] = []
    for item in DAILYMED_SPLS:
        brand, generic, nda, setid = item["brand"], item["generic"], item["nda"], item["setid"]
        dfda = fetch_drugsfda_metadata(brand, nda)

        if not setid:
            # Verify live that DailyMed returns 0 active SPLs for discontinued OCALIVA
            r_chk = SESSION.get(f"https://dailymed.nlm.nih.gov/dailymed/services/v2/spls.json?drug_name={brand}&pagesize=5", timeout=25)
            r_chk.raise_for_status()
            n_active_spl = len(r_chk.json().get("data", []))
            rows.append({
                "brand": brand, "generic": generic, "nda": nda, "drug_class": item["drug_class"],
                "marketing_status": dfda["marketing_status"],
                "orig_approval_date": dfda["orig_approval_date"],
                "latest_suppl_date": dfda["latest_suppl_date"],
                "recent_supplements": dfda["recent_supplements"],
                "dailymed_setid": f"NONE_ACTIVE (DailyMed_n={n_active_spl})",
                "spl_published_date": "Withdrawn/Discontinued",
                "boxed_warning_flag": True,
                "boxed_warning_summary": "Historical Boxed Warning: Hepatic decompensation & failure in PBC with cirrhosis (approved strictly for PBC May 2016; FDA CRLs for MASH/REGENERATE terminated 2023; voluntarily withdrawn from US PBC market late 2025 after COBALT confirmatory trial failure & serious PBC liver injury)",
                "mash_f2f3_indicated": False,
                "hepatotoxicity_warning": True,
                "gallbladder_warning": False,
                "statin_ddi_cap_flag": False,
                "statin_ddi_details": "None (FXR agonist; CYP1A2 interaction; hepatotoxicity/pruritus historical safety)",
                "cardiac_thyroid_warning": False,
                "chf_edema_warning": False,
                "drugsfda_source": dfda["drugsfda_source"],
            })
            continue

        xml_p = DM_DIR / f"{brand}_{setid}.xml"
        meta_p = DM_DIR / f"{brand}_{setid}.meta.json"
        if not xml_p.exists() or xml_p.stat().st_size < 5000:
            r = SESSION.get(f"https://dailymed.nlm.nih.gov/dailymed/services/v2/spls/{setid}.xml", timeout=60)
            r.raise_for_status()
            xml_p.write_bytes(r.content)
        if not meta_p.exists():
            rm = SESSION.get(f"https://dailymed.nlm.nih.gov/dailymed/services/v2/spls.json?drug_name={brand}&pagesize=5", timeout=30)
            rm.raise_for_status()
            meta_p.write_text(rm.text, encoding="utf-8")

        meta_js = json.loads(meta_p.read_text(encoding="utf-8")).get("data", [])
        pub_dt = next((d.get("published_date", "") for d in meta_js if d.get("setid") == setid), "")

        root = ET.fromstring(xml_p.read_bytes())
        sec_text: dict[str, str] = {}
        for sec in root.findall(".//hl7:section", ns):
            ce = sec.find("hl7:code", ns)
            code = ce.attrib.get("code", "") if ce is not None else ""
            if code in {"34066-1", "34067-9", "43685-7", "34073-7", "34089-3"}:
                txt = " ".join("".join(sec.itertext()).split())
                sec_text[code] = (sec_text.get(code, "") + " " + txt).strip()

        bw_txt = sec_text.get("34066-1", "")
        ind_txt = sec_text.get("34067-9", "")
        warn_txt = sec_text.get("43685-7", "")
        ddi_txt = sec_text.get("34073-7", "")
        all_warn_ddi = f"{bw_txt} {warn_txt} {ddi_txt}".upper()

        has_bw = bool(bw_txt.strip())
        mash_ind = ("STEATOHEPATITIS" in ind_txt.upper()) and ("F2" in ind_txt.upper() or "MODERATE TO ADVANCED" in ind_txt.upper())
        hep_warn = ("HEPATOTOXICITY" in warn_txt.upper()) or ("LIVER INJURY" in warn_txt.upper())
        gb_warn = ("GALLBLADDER" in warn_txt.upper()) or ("CHOLELITHIASIS" in warn_txt.upper())
        statin_cap = ("ROSUVASTATIN" in ddi_txt.upper()) and ("20 MG" in ddi_txt.upper()) and ("ATORVASTATIN" in ddi_txt.upper()) and ("40 MG" in ddi_txt.upper())
        card_thyr = ("ATRIAL FIBRILLATION" in all_warn_ddi) or ("CARDIAC" in warn_txt.upper() and "ARRHYTHMIA" in warn_txt.upper()) or ("OSTEOPOROSIS" in warn_txt.upper())
        chf_ed = ("CONGESTIVE HEART FAILURE" in bw_txt.upper()) or ("HEART FAILURE" in bw_txt.upper()) or ("EDEMA" in warn_txt.upper() and "HEART FAILURE" in warn_txt.upper())

        statin_details = (
            "Sec 5.3, 7.2 Table 4 & 12.3: OATP1B1/OATP1B3/BCRP inhibition -> rosuvastatin/simvastatin capped <=20 mg/day, pravastatin/atorvastatin capped <=40 mg/day; Sec 7.1 CYP2C8 clearance -> strong CYP2C8 inhibitor (gemfibrozil) not recommended, moderate CYP2C8 inhibitor (clopidogrel) reduce dose; Sec 7.2/12.3 weak CYP2C8 inhibitor (pioglitazone AUC 1.5x); Sec 12.3 in vitro BSEP (ABCB11) inhibition (clinical significance unknown)"
            if statin_cap else ("Delayed gastric emptying (Sec 7)" if brand == "WEGOVY" else ("CYP2C8 substrate (gemfibrozil/rifampin, Sec 7)" if brand == "ACTOS" else "Absorption/CYP/warfarin interactions (Sec 7)"))
        )
        rows.append({
            "brand": brand, "generic": generic, "nda": nda, "drug_class": item["drug_class"],
            "marketing_status": dfda["marketing_status"],
            "orig_approval_date": dfda["orig_approval_date"],
            "latest_suppl_date": dfda["latest_suppl_date"],
            "recent_supplements": dfda["recent_supplements"],
            "dailymed_setid": setid,
            "spl_published_date": pub_dt,
            "boxed_warning_flag": has_bw,
            "boxed_warning_summary": bw_txt[:220] if has_bw else "None",
            "mash_f2f3_indicated": mash_ind,
            "hepatotoxicity_warning": hep_warn,
            "gallbladder_warning": gb_warn,
            "statin_ddi_cap_flag": statin_cap,
            "statin_ddi_details": statin_details,
            "cardiac_thyroid_warning": card_thyr,
            "chf_edema_warning": chf_ed,
            "drugsfda_source": dfda["drugsfda_source"],
        })

    df = pd.DataFrame(rows)
    df.to_csv(BASE_DIR / "fda_thrb_label_comparison.csv", index=False)
    print(f"[PASS] Saved fda_thrb_label_comparison.csv ({len(df)} labels audited; REZDIFFRA statin cap={bool(df.loc[df['brand']=='REZDIFFRA','statin_ddi_cap_flag'].iloc[0])}; WEGOVY MASH={bool(df.loc[df['brand']=='WEGOVY','mash_f2f3_indicated'].iloc[0])}; OCALIVA status={df.loc[df['brand']=='OCALIVA','marketing_status'].iloc[0]})")
    return df


# ---------------------------------------------------------------------------
# 2. Official FAERS Quarterly ASCII Streaming Parser (Auto-Downloads If Absent)
# ---------------------------------------------------------------------------
def ensure_faers_zips(faers_dir: Path, quarters: list[str]) -> list[Path]:
    paths: list[Path] = []
    for q in quarters:
        zp = faers_dir / f"faers_ascii_{q}.zip"
        if not zp.exists() or zp.stat().st_size < 1_000_000:
            url = f"https://fis.fda.gov/content/Exports/faers_ascii_{q}.zip"
            print(f"Downloading {url} ...")
            with SESSION.get(url, stream=True, timeout=300) as r:
                r.raise_for_status()
                with open(zp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        if chunk:
                            f.write(chunk)
            time.sleep(0.5)
        paths.append(zp)
    return paths


def _find_member(zf: zipfile.ZipFile, prefix: str) -> str | None:
    p_up = prefix.upper()
    for n in zf.namelist():
        base = Path(n).name.upper()
        if base.startswith(p_up) and base.endswith(".TXT"):
            return n
    return None


PRIMARY_ARMS = ("RESMETIROM", "OBETICHOLIC_ACID", "PIOGLITAZONE", "SEMAGLUTIDE", "LEVOTHYROXINE")


def stream_faers_archives(zip_paths: list[Path]) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    # Pass 1: DELETE files
    deleted_caseids: set[str] = set()
    for zp in zip_paths:
        with zipfile.ZipFile(zp) as zf:
            del_m = _find_member(zf, "DELETE")
            if del_m:
                with zf.open(del_m) as f:
                    for line in f:
                        s = line.decode("latin-1", errors="replace").strip()
                        if s and s[0].isdigit():
                            deleted_caseids.add(s)

    # Pass 2: DEMO files (3-tier DELETE + latest-(CASEVERSION, PRIMARYID) dedup)
    total_demo_rows = 0
    matched_deleted_caseids: set[str] = set()
    removed_demo_rows = 0
    best_by_caseid: dict[str, tuple[int, int, dict[str, Any]]] = {}

    for zp in zip_paths:
        q_lbl = zp.stem.replace("faers_ascii_", "").upper()
        with zipfile.ZipFile(zp) as zf:
            demo_m = _find_member(zf, "DEMO")
            assert demo_m is not None, f"Missing DEMO in {zp.name}"
            with zf.open(demo_m) as f:
                hdr = [h.strip().lower() for h in f.readline().decode("latin-1").rstrip("\r\n").split("$")]
                col = {n: i for i, n in enumerate(hdr)}
                i_pid, i_cid, i_ver = col["primaryid"], col["caseid"], col["caseversion"]
                i_ev = col.get("event_dt", -1)
                i_init = col.get("init_fda_dt", -1)
                i_age, i_ac = col.get("age", -1), col.get("age_cod", -1)
                i_sex, i_occp = col.get("sex", -1), col.get("occp_cod", -1)
                i_mfr = col.get("mfr_sndr", -1)
                i_occr, i_rep = col.get("occr_country", -1), col.get("reporter_country", -1)
                for line in f:
                    parts = line.decode("latin-1", errors="replace").rstrip("\r\n").split("$")
                    if len(parts) <= max(i_pid, i_cid, i_ver):
                        continue
                    total_demo_rows += 1
                    cid = parts[i_cid].strip()
                    if cid in deleted_caseids:
                        matched_deleted_caseids.add(cid)
                        removed_demo_rows += 1
                        continue
                    pid_str = parts[i_pid].strip()
                    try:
                        pid_int = int(pid_str)
                        ver_int = int(parts[i_ver].strip())
                    except ValueError:
                        continue
                    prev = best_by_caseid.get(cid)
                    if prev is None or (ver_int, pid_int) > (prev[0], prev[1]):
                        occr_raw = parts[i_occr] if 0 <= i_occr < len(parts) else ""
                        rep_raw = parts[i_rep] if 0 <= i_rep < len(parts) else ""
                        rec = {
                            "primaryid": pid_str,
                            "caseid": cid,
                            "quarter": q_lbl,
                            "event_dt_raw": parts[i_ev].strip() if 0 <= i_ev < len(parts) else "",
                            "init_fda_dt_raw": parts[i_init].strip() if 0 <= i_init < len(parts) else "",
                            "init_fda_dt": parse_faers_date(parts[i_init] if 0 <= i_init < len(parts) else ""),
                            "age_yr": parse_age_years(
                                parts[i_age] if 0 <= i_age < len(parts) else "",
                                parts[i_ac] if 0 <= i_ac < len(parts) else "",
                            ),
                            "sex": (parts[i_sex].strip().upper() if 0 <= i_sex < len(parts) else ""),
                            "occp_cod": (parts[i_occp].strip().upper() if 0 <= i_occp < len(parts) else ""),
                            "mfr_sndr": (parts[i_mfr].strip().upper() if 0 <= i_mfr < len(parts) else ""),
                            "occr_country_cat": classify_country(occr_raw),
                            "reporter_country_cat": classify_country(rep_raw),
                        }
                        best_by_caseid[cid] = (ver_int, pid_int, rec)

    kept_cases: dict[str, dict[str, Any]] = {v[2]["primaryid"]: v[2] for v in best_by_caseid.values()}
    unique_surviving_cases = len(kept_cases)

    # Pass 3: DRUG files
    target_set = {
        "RESMETIROM", "OBETICHOLIC_ACID", "PIOGLITAZONE", "SEMAGLUTIDE", "LEVOTHYROXINE",
        "PIOGLITAZONE_FDC_EXCL", "SEMAGLUTIDE_FDC_EXCL", "THYROID_FDC_EXCL", "TOPICAL_EXCL",
    }
    pid_ps_targets: dict[str, set[str]] = defaultdict(set)
    pid_any_targets: dict[str, set[str]] = defaultdict(set)
    pid_ps_target_seqs: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    # Track (comed_tag, frozenset_of_primary_arm_matches_on_that_row) so a PS arm's own SS/C titration rows NEVER count as co-medication!
    pid_comed_entries: dict[str, list[tuple[str, frozenset[str]]]] = defaultdict(list)
    route_topical_miscoded_ps: dict[str, int] = defaultdict(int)
    raw_ps_drug_rows: dict[str, int] = defaultdict(int)

    for zp in zip_paths:
        with zipfile.ZipFile(zp) as zf:
            drug_m = _find_member(zf, "DRUG")
            assert drug_m is not None
            with zf.open(drug_m) as f:
                hdr = [h.strip().lower() for h in f.readline().decode("latin-1").rstrip("\r\n").split("$")]
                col = {n: i for i, n in enumerate(hdr)}
                i_pid, i_seq, i_role, i_dn = col["primaryid"], col["drug_seq"], col["role_cod"], col["drugname"]
                i_pai = col.get("prod_ai", -1)
                i_rt = col.get("route", -1)
                i_df = col.get("dose_form", -1)
                for line in f:
                    parts = line.decode("latin-1", errors="replace").rstrip("\r\n").split("$")
                    if len(parts) <= i_dn:
                        continue
                    pid = parts[i_pid].strip()
                    if pid not in kept_cases:
                        continue
                    dn = parts[i_dn]
                    pai = parts[i_pai] if 0 <= i_pai < len(parts) else ""
                    rt = parts[i_rt] if 0 <= i_rt < len(parts) else ""
                    dfm = parts[i_df] if 0 <= i_df < len(parts) else ""
                    tags = match_drug_class(dn, pai, rt, dfm)
                    if not tags:
                        continue
                    role = parts[i_role].strip().upper()
                    dseq = parts[i_seq].strip()
                    row_arms = frozenset(tags & set(PRIMARY_ARMS))
                    for tg in tags:
                        if tg in target_set:
                            pid_any_targets[pid].add(tg)
                            if role == "PS":
                                pid_ps_targets[pid].add(tg)
                                pid_ps_target_seqs[pid][tg].add(dseq)
                                raw_ps_drug_rows[tg] += 1
                                if rt.strip().upper() == "TOPICAL":
                                    route_topical_miscoded_ps[tg] += 1
                        else:
                            # Record concomitant/secondary exposure with row's arm identity so self-titration SS rows are excluded later
                            if role != "PS":
                                pid_comed_entries[pid].append((tg, row_arms))

    focal_pids = set(pid_any_targets.keys())

    # Pass 4: REAC, INDI, OUTC, THER strictly for focal_pids
    pid_reacs: dict[str, set[str]] = defaultdict(set)
    pid_outc: dict[str, set[str]] = defaultdict(set)
    pid_indi_by_seq: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    pid_indi_all: dict[str, set[str]] = defaultdict(set)
    pid_ther: dict[str, list[tuple[str, dt.date | None, dt.date | None]]] = defaultdict(list)

    for zp in zip_paths:
        with zipfile.ZipFile(zp) as zf:
            reac_m = _find_member(zf, "REAC")
            if reac_m:
                with zf.open(reac_m) as f:
                    hdr = [h.strip().lower() for h in f.readline().decode("latin-1").rstrip("\r\n").split("$")]
                    col = {n: i for i, n in enumerate(hdr)}
                    i_pid, i_pt = col["primaryid"], col["pt"]
                    for line in f:
                        parts = line.decode("latin-1", errors="replace").rstrip("\r\n").split("$")
                        if len(parts) > i_pt:
                            pid = parts[i_pid].strip()
                            if pid in focal_pids:
                                pid_reacs[pid].add(parts[i_pt].strip().upper())

            indi_m = _find_member(zf, "INDI")
            if indi_m:
                with zf.open(indi_m) as f:
                    hdr = [h.strip().lower() for h in f.readline().decode("latin-1").rstrip("\r\n").split("$")]
                    col = {n: i for i, n in enumerate(hdr)}
                    i_pid, i_seq, i_pt = col["primaryid"], col["indi_drug_seq"], col["indi_pt"]
                    for line in f:
                        parts = line.decode("latin-1", errors="replace").rstrip("\r\n").split("$")
                        if len(parts) > i_pt:
                            pid = parts[i_pid].strip()
                            if pid in focal_pids:
                                clss = classify_indication(parts[i_pt])
                                if clss:
                                    pid_indi_by_seq[pid][parts[i_seq].strip()] |= clss
                                    pid_indi_all[pid] |= clss

            outc_m = _find_member(zf, "OUTC")
            if outc_m:
                with zf.open(outc_m) as f:
                    hdr = [h.strip().lower() for h in f.readline().decode("latin-1").rstrip("\r\n").split("$")]
                    col = {n: i for i, n in enumerate(hdr)}
                    i_pid, i_oc = col["primaryid"], col["outc_cod"]
                    for line in f:
                        parts = line.decode("latin-1", errors="replace").rstrip("\r\n").split("$")
                        if len(parts) > i_oc:
                            pid = parts[i_pid].strip()
                            if pid in focal_pids:
                                pid_outc[pid].add(parts[i_oc].strip().upper())

            ther_m = _find_member(zf, "THER")
            if ther_m:
                with zf.open(ther_m) as f:
                    hdr = [h.strip().lower() for h in f.readline().decode("latin-1").rstrip("\r\n").split("$")]
                    col = {n: i for i, n in enumerate(hdr)}
                    i_pid, i_seq = col["primaryid"], col["dsg_drug_seq"]
                    i_st, i_en = col["start_dt"], col["end_dt"]
                    for line in f:
                        parts = line.decode("latin-1", errors="replace").rstrip("\r\n").split("$")
                        if len(parts) > max(i_st, i_en):
                            pid = parts[i_pid].strip()
                            if pid in focal_pids:
                                pid_ther[pid].append(
                                    (
                                        parts[i_seq].strip(),
                                        parse_faers_date(parts[i_st]),
                                        parse_faers_date(parts[i_en]),
                                    )
                                )

    cases: dict[str, dict[str, Any]] = {}
    for pid in focal_pids:
        rec = dict(kept_cases[pid])
        rec["ps_targets"] = pid_ps_targets.get(pid, set())
        rec["any_targets"] = pid_any_targets.get(pid, set())
        rec["ps_target_seqs"] = pid_ps_target_seqs.get(pid, {})
        rec["comed_entries"] = pid_comed_entries.get(pid, [])
        rec["reacs"] = pid_reacs.get(pid, set())
        rec["outc"] = pid_outc.get(pid, set())
        rec["indi_by_seq"] = pid_indi_by_seq.get(pid, {})
        rec["indi_all"] = pid_indi_all.get(pid, set())
        rec["ther"] = pid_ther.get(pid, [])
        cases[pid] = rec

    audit = {
        "quarters": ",".join(q.upper() for q in QUARTERS),
        "raw_demo_rows": total_demo_rows,
        "delete_file_unique_caseids": len(deleted_caseids),
        "deleted_caseids_matched_in_demo": len(matched_deleted_caseids),
        "deleted_demo_rows_removed": removed_demo_rows,
        "unique_surviving_cases": unique_surviving_cases,
        "focal_any_role_cases": len(cases),
        "raw_ps_drug_rows": dict(raw_ps_drug_rows),
        "route_topical_miscoded_ps": dict(route_topical_miscoded_ps),
    }
    return cases, audit


def build_ps_cohort_frame(cases: dict[str, dict[str, Any]]) -> tuple[pd.DataFrame, dict[str, int]]:
    rows: list[dict[str, Any]] = []
    overlap_excluded = 0
    fdc_excluded = 0
    topical_excluded = 0
    for pid, rec in cases.items():
        ps_t = rec["ps_targets"]
        if not (ps_t & set(PRIMARY_ARMS)):
            if ps_t & {"PIOGLITAZONE_FDC_EXCL", "SEMAGLUTIDE_FDC_EXCL", "THYROID_FDC_EXCL"}:
                fdc_excluded += 1
            if "TOPICAL_EXCL" in ps_t:
                topical_excluded += 1
            continue
        arms_hit = sorted(ps_t & set(PRIMARY_ARMS))
        if len(arms_hit) > 1:
            overlap_excluded += 1
            continue
        arm = arms_hit[0]
        ps_seqs = rec["ps_target_seqs"].get(arm, set())

        seq_indis: set[str] = set()
        for sq in ps_seqs:
            seq_indis |= rec["indi_by_seq"].get(sq, set())

        # Exclude self-arm SS/C titration rows when counting concomitant medications (e.g., Semaglutide SS rows in Semaglutide PS arm!)
        valid_comeds: set[str] = {
            tg for tg, row_arms in rec.get("comed_entries", [])
            if arm not in row_arms
        }

        sex_raw = rec["sex"]
        mfr_raw = rec.get("mfr_sndr", "")
        row: dict[str, Any] = {
            "primaryid": pid,
            "caseid": rec["caseid"],
            "quarter": rec["quarter"],
            "drug_arm": arm,
            "mfr_sndr": mfr_raw,
            "is_madrigal_psp": int("MADRIGAL" in mfr_raw),
            "age_yr": rec["age_yr"] if rec["age_yr"] is not None else np.nan,
            "age_lt18": int(rec["age_yr"] is not None and rec["age_yr"] < 18.0),
            "age_ge60": int(rec["age_yr"] is not None and rec["age_yr"] >= 60.0),
            "age_missing": int(rec["age_yr"] is None),
            "sex_male": int(sex_raw == "M"),
            "sex_female": int(sex_raw == "F"),
            "sex_missing": int(sex_raw not in {"M", "F"}),
            "hcp_reporter": int(rec["occp_cod"] in HCP_OCCP_CODES),
            "us_reporter": int(rec["reporter_country_cat"] == "US"),
            "known_nonus_reporter": int(rec["reporter_country_cat"] in {"Known_NonUS", "Supranational_EU"}),
            "occr_country_cat": rec["occr_country_cat"],
            "reporter_country_cat": rec["reporter_country_cat"],
            "indi_seq_liver_mash": int("LIVER_MASH_PBC" in seq_indis),
            "indi_seq_pure_mash": int("PURE_MASH_MASLD" in seq_indis),
            "indi_seq_thyroid": int("THYROID" in seq_indis),
            "indi_seq_t2d_obesity": int("T2D_OBESITY" in seq_indis),
            "has_statin": int("COMED_STATIN" in valid_comeds),
            "has_capped_statin": int("COMED_CAPPED_STATIN" in valid_comeds),
            "has_glp1ra": int("COMED_GLP1RA" in valid_comeds),
            "has_sglt2i": int("COMED_SGLT2I" in valid_comeds),
            "has_neg_panto": int("NEGCTRL_PANTOPRAZOLE" in valid_comeds),
            "has_neg_amlo": int("NEGCTRL_AMLODIPINE" in valid_comeds),
            "has_neg_losar": int("NEGCTRL_LOSARTAN" in valid_comeds),
            "outc_ho": int("HO" in rec["outc"]),
            "outc_de": int("DE" in rec["outc"]),
        }
        reacs = rec["reacs"]
        for ep_name, ep_kind, pts in ENDPOINTS:
            col_key = f"ep__{ep_name}"
            row[col_key] = int("DE" in rec["outc"]) if ep_kind == "Outcome_Flag" else int(bool(reacs & pts))
        rows.append(row)

    return pd.DataFrame(rows), {
        "dual_ps_overlap_excluded": overlap_excluded,
        "fdc_excluded": fdc_excluded,
        "topical_form_excluded": topical_excluded,
    }


def compute_ther_durations(cases: dict[str, dict[str, Any]], ps_df: pd.DataFrame, save_csv: bool = True) -> pd.DataFrame:
    """Strictly PS DRUG_SEQ-linked THER duration forensics (0 FDA_DT fallback; never labeled 'onset')."""
    rows = []
    for arm in PRIMARY_ARMS:
        sub_all = ps_df[ps_df["drug_arm"] == arm]
        sub_lv = sub_all[sub_all["indi_seq_liver_mash"] == 1]
        for strat_lbl, sdf in [("All_PS_Pooled", sub_all), ("Liver_MASH_PS_SeqLinked", sub_lv)]:
            if strat_lbl != "All_PS_Pooled" and len(sdf) < 5:
                continue
            stop_days: list[int] = []
            init_days: list[int] = []
            fda_dt_fallback_count = 0
            for pid in sdf["primaryid"].tolist():
                rec = cases[pid]
                ps_seqs = rec["ps_target_seqs"].get(arm, set())
                init_dt = rec["init_fda_dt"]
                c_stop: list[int] = []
                c_init: list[int] = []
                for dseq, st_dt, en_dt in rec["ther"]:
                    if dseq not in ps_seqs or st_dt is None:
                        continue
                    if en_dt is not None and 0 <= (en_dt - st_dt).days <= 3650:
                        c_stop.append((en_dt - st_dt).days)
                    if init_dt is not None and 0 <= (init_dt - st_dt).days <= 3650:
                        c_init.append((init_dt - st_dt).days)
                if c_stop:
                    stop_days.append(max(c_stop))
                if c_init:
                    init_days.append(min(c_init))

            def _qstats(arr: list[int]) -> tuple[float, float, float]:
                if not arr:
                    return np.nan, np.nan, np.nan
                a = np.asarray(arr, dtype=float)
                return round(float(np.median(a)), 1), round(float(np.percentile(a, 25)), 1), round(float(np.percentile(a, 75)), 1)

            s_med, s_q1, s_q3 = _qstats(stop_days)
            i_med, i_q1, i_q3 = _qstats(init_days)
            rows.append({
                "drug_arm": arm,
                "stratum": strat_lbl,
                "n_cases_in_stratum": len(sdf),
                "n_with_ps_start_to_stop": len(stop_days),
                "start_to_stop_median_days": s_med,
                "start_to_stop_iqr_lo": s_q1,
                "start_to_stop_iqr_hi": s_q3,
                "n_with_ps_start_to_init_fda_dt": len(init_days),
                "start_to_init_fda_dt_median_days": i_med,
                "start_to_init_fda_dt_iqr_lo": i_q1,
                "start_to_init_fda_dt_iqr_hi": i_q3,
                "fda_dt_fallback_count": fda_dt_fallback_count,
                "duration_epistemology_note": "Strictly PS DRUG_SEQ-linked therapy duration (start-to-stop or start-to-INIT_FDA_DT; strictly omitting FDA_DT fallbacks by design; never clinical time-to-onset)",
            })
    df = pd.DataFrame(rows)
    if save_csv:
        df.to_csv(BASE_DIR / "faers_thrb_durations.csv", index=False)
    return df


# ---------------------------------------------------------------------------
# 3. Embedded Production Unit-Test Suite
# ---------------------------------------------------------------------------
def run_faers_unit_tests() -> None:
    # A. OpenFDA JSON error handling
    assert parse_openfda_count_response(200, {"meta": {"results": {"total": 42}}}, "u") == 42
    assert parse_openfda_count_response(404, {"error": {"code": "NOT_FOUND", "message": "No matches found!"}}, "u") == 0
    for sc, pl in [
        (404, {"error": {"code": "ENDPOINT_NOT_FOUND", "message": "Bad path"}}),
        (200, {"meta": {"results": {}}}),
        (500, {"error": {"code": "SERVER_ERROR", "message": "Boom"}}),
        (429, {"error": {"code": "OVER_RATE_LIMIT", "message": "Rate limit"}}),
    ]:
        try:
            parse_openfda_count_response(sc, pl, "u")
            raise AssertionError("Expected RuntimeError on invalid OpenFDA response")
        except RuntimeError:
            pass

    # B. Whole-token single-agent isolation, FDC exclusion, GELATIN CAPSULE preservation
    assert "RESMETIROM" in match_drug_class("REZDIFFRA", "RESMETIROM", "Topical", "TABLET")
    assert "OBETICHOLIC_ACID" in match_drug_class("OCALIVA", "OBETICHOLIC ACID", "ORAL", "TABLET")
    assert "PIOGLITAZONE" in match_drug_class("ACTOS", "PIOGLITAZONE HYDROCHLORIDE", "ORAL", "GELATIN CAPSULE")
    assert "TOPICAL_EXCL" not in match_drug_class("ACTOS", "PIOGLITAZONE HYDROCHLORIDE", "ORAL", "GELATIN CAPSULE")
    assert "PIOGLITAZONE_FDC_EXCL" in match_drug_class("ACTOPLUS MET", "METFORMIN\\PIOGLITAZONE", "ORAL", "TABLET")
    assert "PIOGLITAZONE" not in match_drug_class("ACTOPLUS MET", "METFORMIN\\PIOGLITAZONE", "ORAL", "TABLET")
    assert "SEMAGLUTIDE" in match_drug_class("WEGOVY", "SEMAGLUTIDE", "SUBCUTANEOUS", "INJECTION, SOLUTION")
    assert "LEVOTHYROXINE" in match_drug_class("SYNTHROID", "LEVOTHYROXINE SODIUM", "ORAL", "TABLET")
    assert "THYROID_FDC_EXCL" in match_drug_class("NOVOTHYRAL", "LEVOTHYROXINE\\LIOTHYRONINE", "ORAL", "TABLET")
    assert "LEVOTHYROXINE" not in match_drug_class("NOVOTHYRAL", "LEVOTHYROXINE\\LIOTHYRONINE", "ORAL", "TABLET")
    assert "TOPICAL_EXCL" in match_drug_class("RESMETIROM 1% GEL", "RESMETIROM", "TOPICAL", "GEL")

    # C. 5-category ISO country classification preserving 'NA' (Namibia)
    assert classify_country("US") == "US"
    assert classify_country("NA") == "Known_NonUS"
    assert classify_country("EU") == "Supranational_EU"
    assert classify_country("COUNTRY NOT SPECIFIED") == "Unknown_Missing"
    for bad in ("ZZ", "XK", "XE", "XG", "XW"):
        assert classify_country(bad) == "Unassigned_or_Invalid"

    # D. Synthetic 2-quarter FAERS ZIP test
    with tempfile.TemporaryDirectory() as td:
        z1 = Path(td) / "faers_ascii_2025q3.zip"
        z2 = Path(td) / "faers_ascii_2025q4.zip"
        with zipfile.ZipFile(z1, "w") as zf:
            zf.writestr(
                "ASCII/DEMO25Q3.txt",
                "primaryid$caseid$caseversion$event_dt$init_fda_dt$fda_dt$age$age_cod$sex$occp_cod$mfr_sndr$occr_country$reporter_country\n"
                "1001$100$1$20251015$20251020$20251022$58$YR$F$MD$MADRIGAL PHARMACEUTICALS$US$US\n"
                "2001$200$1$20251016$20251025$20251026$64$YR$M$PH$ABBVIE$NA$NA\n"
                "3001$300$1$20251017$20251028$20251029$55$YR$F$CN$INTERCEPT$US$US\n"
                "4001$400$1$20251018$20251030$20251031$61$YR$M$MD$MADRIGAL PHARMACEUTICALS$EU$EU\n"
                "5001$500$1$20251019$20251101$20251102$52$YR$F$MD$TAKEDA$US$US\n"
                "6001$600$1$20251020$20251102$20251103$54$YR$F$OT$NOVO NORDISK$US$US\n",
            )
            zf.writestr(
                "ASCII/DRUG25Q3.txt",
                "primaryid$caseid$drug_seq$role_cod$drugname$prod_ai$route$dose_form\n"
                "1001$100$1$PS$REZDIFFRA$RESMETIROM$Topical$TABLET\n"
                "1001$100$2$C$ATORVASTATIN$ATORVASTATIN$ORAL$TABLET\n"
                "2001$200$1$PS$SYNTHROID$LEVOTHYROXINE SODIUM$ORAL$TABLET\n"
                "3001$300$1$PS$OCALIVA$OBETICHOLIC ACID$ORAL$TABLET\n"
                "4001$400$1$PS$REZDIFFRA$RESMETIROM$ORAL$TABLET\n"
                "4001$400$2$SS$WEGOVY$SEMAGLUTIDE$SUBCUTANEOUS$INJECTION, SOLUTION\n"
                "5001$500$1$PS$ACTOPLUS MET$METFORMIN\\PIOGLITAZONE$ORAL$TABLET\n"
                "6001$600$1$PS$WEGOVY$SEMAGLUTIDE$SUBCUTANEOUS$INJECTION, SOLUTION\n"
                "6001$600$2$SS$WEGOVY$SEMAGLUTIDE$SUBCUTANEOUS$INJECTION, SOLUTION\n",
            )
            zf.writestr("ASCII/REAC25Q3.txt", "primaryid$caseid$pt\n1001$100$DIARRHOEA\n2001$200$ATRIAL FIBRILLATION\n3001$300$PRURITUS\n4001$400$NAUSEA\n5001$500$OEDEMA PERIPHERAL\n6001$600$NAUSEA\n")
            zf.writestr(
                "ASCII/INDI25Q3.txt",
                "primaryid$caseid$indi_drug_seq$indi_pt\n"
                "1001$100$1$NON-ALCOHOLIC STEATOHEPATITIS\n"
                "2001$200$1$HYPOTHYROIDISM\n"
                "4001$400$1$NON-ALCOHOLIC STEATOHEPATITIS\n"
                "4001$400$2$OBESITY\n",
            )
            zf.writestr("ASCII/OUTC25Q3.txt", "primaryid$caseid$outc_cod\n1001$100$OT\n")
            zf.writestr(
                "ASCII/THER25Q3.txt",
                "primaryid$caseid$dsg_drug_seq$start_dt$end_dt\n"
                "1001$100$1$20250901$20251001\n"
                "4001$400$1$20250901$20251011\n"
                "4001$400$2$20251005$20251011\n",
            )
        with zipfile.ZipFile(z2, "w") as zf:
            zf.writestr(
                "ASCII/DEMO25Q4.txt",
                "primaryid$caseid$caseversion$event_dt$init_fda_dt$fda_dt$age$age_cod$sex$occp_cod$occr_country$reporter_country\n"
                "1002$100$2$20251015$20251020$20251115$58$YR$F$MD$US$US\n",
            )
            zf.writestr("ASCII/DRUG25Q4.txt", "primaryid$caseid$drug_seq$role_cod$drugname$prod_ai$route$dose_form\n1002$100$1$PS$REZDIFFRA$RESMETIROM$Topical$TABLET\n")
            zf.writestr("ASCII/REAC25Q4.txt", "primaryid$caseid$pt\n1002$100$CHOLELITHIASIS\n")
            zf.writestr("ASCII/INDI25Q4.txt", "primaryid$caseid$indi_drug_seq$indi_pt\n1002$100$1$NON-ALCOHOLIC STEATOHEPATITIS\n")
            zf.writestr("ASCII/OUTC25Q4.txt", "primaryid$caseid$outc_cod\n1002$100$HO\n")
            zf.writestr("ASCII/THER25Q4.txt", "primaryid$caseid$dsg_drug_seq$start_dt$end_dt\n1002$100$1$20250901$20251001\n")
            zf.writestr("DELETED/DELETE25Q4.txt", "300\n999999\n")

        syn_cases, syn_audit = stream_faers_archives([z1, z2])
        assert syn_audit["delete_file_unique_caseids"] == 2
        assert syn_audit["deleted_caseids_matched_in_demo"] == 1
        assert syn_audit["deleted_demo_rows_removed"] == 1
        assert syn_audit["unique_surviving_cases"] == 5
        assert "1002" in syn_cases and "1001" not in syn_cases and "3001" not in syn_cases
        assert syn_cases["2001"]["occr_country_cat"] == "Known_NonUS"
        assert syn_cases["4001"]["occr_country_cat"] == "Supranational_EU"
        syn_ps, excl = build_ps_cohort_frame(syn_cases)
        assert "5001" not in set(syn_ps["primaryid"]) and excl["fdc_excluded"] == 1
        r4001 = syn_ps[syn_ps["primaryid"] == "4001"].iloc[0]
        assert int(r4001["indi_seq_liver_mash"]) == 1 and int(r4001["indi_seq_t2d_obesity"]) == 0
        assert int(r4001["has_glp1ra"]) == 1
        # Verify Semaglutide SS self-titration row is NEVER counted as concomitant GLP-1RA, and OT counts as HCP!
        r6001 = syn_ps[syn_ps["primaryid"] == "6001"].iloc[0]
        assert int(r6001["has_glp1ra"]) == 0 and int(r6001["hcp_reporter"]) == 1
        syn_dur = compute_ther_durations(syn_cases, syn_ps[syn_ps["primaryid"] == "4001"], save_csv=False)
        s_dur = syn_dur[(syn_dur["drug_arm"] == "RESMETIROM") & (syn_dur["stratum"] == "All_PS_Pooled")].iloc[0]
        assert float(s_dur["start_to_stop_median_days"]) == 40.0

    print("[PASS] Embedded FAERS production unit tests passed (3-tier DELETE, dedup, FDC/topical isolation, ISO-2/NA/EU/ZZ, PS DRUG_SEQ INDI+THER, OpenFDA error handling)")


# ---------------------------------------------------------------------------
# 4. Statistics: Exact Two-Sided Fisher + Separation-Pruned Binomial IRLS GLM
# ---------------------------------------------------------------------------
def fisher_or_ci(a: int, b: int, c: int, d: int) -> dict[str, float]:
    _, p = stats.fisher_exact([[a, b], [c, d]], alternative="two-sided")
    if a == 0 or b == 0 or c == 0 or d == 0:
        aa, bb, cc, dd = a + 0.5, b + 0.5, c + 0.5, d + 0.5
        or_val = (aa * dd) / (bb * cc)
        se = math.sqrt(1.0 / aa + 1.0 / bb + 1.0 / cc + 1.0 / dd)
    else:
        or_val = (a * d) / (b * c)
        se = math.sqrt(1.0 / a + 1.0 / b + 1.0 / c + 1.0 / d)
    ci_lo = math.exp(math.log(or_val) - 1.95996398454 * se)
    ci_hi = math.exp(math.log(or_val) + 1.95996398454 * se)
    prop_exp = a / (a + b) if (a + b) > 0 else np.nan
    prop_ref = c / (c + d) if (c + d) > 0 else np.nan
    return {
        "or": or_val, "ci_lo": ci_lo, "ci_hi": ci_hi, "p": float(p),
        "pct_exp": prop_exp * 100.0, "pct_ref": prop_ref * 100.0,
        "prop_ratio": (prop_exp / prop_ref) if (prop_ref and prop_ref > 0) else np.nan,
    }


def fit_binomial_irls(df: pd.DataFrame, y_col: str, exposure_col: str, covariates: list[str]) -> dict[str, Any]:
    """Tightly converged binomial IRLS GLM (tol=1e-10, pre-fit 2x2 zero-cell & multivariate
    nuisance-covariate separation pruning, NEVER pruning exposure, max |grad| < 1e-6,
    max |beta| < 15.0, max SE < 10.0, post-outcome hospitalization excluded).
    """
    y = df[y_col].to_numpy(dtype=float)
    exp = df[exposure_col].to_numpy(dtype=float)
    if int(y.sum()) < 10 or int(exp.sum()) < 10 or int((1.0 - exp).sum()) < 10:
        return {
            "converged": False, "status": "insufficient_events", "adj_or": np.nan, "adj_ci_lo": np.nan, "adj_ci_hi": np.nan,
            "adj_p": np.nan, "max_abs_grad": np.nan, "max_abs_beta": np.nan, "max_se": np.nan,
            "retained_covariates": "", "pruned_separating_covariates": "", "note": "Insufficient events (<10)",
        }

    e11 = int(((y == 1.0) & (exp == 1.0)).sum())
    e01 = int(((y == 0.0) & (exp == 1.0)).sum())
    e10 = int(((y == 1.0) & (exp == 0.0)).sum())
    e00 = int(((y == 0.0) & (exp == 0.0)).sum())
    if min(e11, e01, e10, e00) == 0:
        return {
            "converged": False, "status": "separated_exposure", "adj_or": np.nan, "adj_ci_lo": np.nan, "adj_ci_hi": np.nan,
            "adj_p": np.nan, "max_abs_grad": np.nan, "max_abs_beta": np.nan, "max_se": np.nan,
            "retained_covariates": "", "pruned_separating_covariates": "", "note": "Primary exposure 2x2 zero cell",
        }

    kept_covs: list[str] = []
    pruned_sep: list[str] = []
    X_cur = np.column_stack([np.ones(len(df), dtype=float), exp])
    cur_rank = int(np.linalg.matrix_rank(X_cur))

    for cov in covariates:
        vals = df[cov].to_numpy(dtype=float)
        if np.std(vals) <= 1e-6:
            continue
        if set(np.unique(vals)).issubset({0.0, 1.0}):
            c11 = int(((y == 1.0) & (vals == 1.0)).sum())
            c01 = int(((y == 0.0) & (vals == 1.0)).sum())
            c10 = int(((y == 1.0) & (vals == 0.0)).sum())
            c00 = int(((y == 0.0) & (vals == 0.0)).sum())
            if min(c11, c01, c10, c00) == 0:
                pruned_sep.append(cov)
                continue
            if vals.sum() < 10 or (len(vals) - vals.sum()) < 10:
                continue
        cand = np.column_stack([X_cur, vals])
        if int(np.linalg.matrix_rank(cand)) <= cur_rank:
            continue
        X_cur = cand
        cur_rank += 1
        kept_covs.append(cov)

    for _ in range(len(kept_covs) + 1):
        X_cols = [exposure_col] + kept_covs
        X = sm.add_constant(df[X_cols].astype(float), has_constant="add")
        try:
            model = sm.GLM(y, X, family=sm.families.Binomial())
            res = model.fit(method="IRLS", maxiter=100, tol=1e-10)
            mu = res.mu
            grad = X.to_numpy(dtype=float).T @ (y - mu)
            max_grad = float(np.max(np.abs(grad)))
            params = res.params
            bse = res.bse
            max_beta = float(np.max(np.abs(params.values)))
            max_se = float(np.max(bse.values))
            nuisance_bad = [
                c for c in kept_covs
                if (not np.isfinite(params[c])) or (not np.isfinite(bse[c])) or abs(float(params[c])) >= 15.0 or float(bse[c]) >= 10.0
            ]
            if nuisance_bad:
                for nb in nuisance_bad:
                    kept_covs.remove(nb)
                    pruned_sep.append(f"{nb}(mv_sep)")
                continue
            exp_beta = float(params[exposure_col])
            exp_se = float(bse[exposure_col])
            exp_p = float(res.pvalues[exposure_col])
            ok = (
                bool(res.converged)
                and np.isfinite(exp_beta)
                and np.isfinite(exp_se)
                and max_grad < 1e-6
                and max_beta < 15.0
                and max_se < 10.0
            )
            if not ok:
                return {
                    "converged": False, "status": "failed_convergence", "adj_or": np.nan, "adj_ci_lo": np.nan, "adj_ci_hi": np.nan,
                    "adj_p": np.nan, "max_abs_grad": max_grad, "max_abs_beta": max_beta, "max_se": max_se,
                    "retained_covariates": ";".join(kept_covs), "pruned_separating_covariates": ";".join(pruned_sep),
                    "note": "Failed strict IRLS convergence/separation criteria",
                }
            return {
                "converged": True,
                "status": "converged",
                "adj_or": math.exp(exp_beta),
                "adj_ci_lo": math.exp(exp_beta - 1.95996398454 * exp_se),
                "adj_ci_hi": math.exp(exp_beta + 1.95996398454 * exp_se),
                "adj_p": exp_p,
                "max_abs_grad": max_grad,
                "max_abs_beta": max_beta,
                "max_se": max_se,
                "retained_covariates": ";".join(kept_covs),
                "pruned_separating_covariates": ";".join(pruned_sep),
                "note": "Converged binomial IRLS (post-outcome hospitalization excluded)",
            }
        except Exception as exc:
            if kept_covs:
                pruned_sep.append(f"{kept_covs.pop()}(fit_err)")
                continue
            return {
                "converged": False, "status": "fit_error", "adj_or": np.nan, "adj_ci_lo": np.nan, "adj_ci_hi": np.nan,
                "adj_p": np.nan, "max_abs_grad": np.nan, "max_abs_beta": np.nan, "max_se": np.nan,
                "retained_covariates": "", "pruned_separating_covariates": ";".join(pruned_sep),
                "note": f"Fit error: {exc}",
            }
    return {
        "converged": False, "status": "pruned_out", "adj_or": np.nan, "adj_ci_lo": np.nan, "adj_ci_hi": np.nan,
        "adj_p": np.nan, "max_abs_grad": np.nan, "max_abs_beta": np.nan, "max_se": np.nan,
        "retained_covariates": "", "pruned_separating_covariates": ";".join(pruned_sep),
        "note": "Exhausted covariate pruning",
    }


def fit_ddi_interaction_irls(
    df: pd.DataFrame,
    y_col: str,
    exp_col: str,
    comed_col: str,
    covariates: list[str],
) -> dict[str, Any]:
    """Fit explicit multiplicative DDI interaction binomial IRLS GLM:
    logit(P(Y=1)) = b0 + b1*exp + b2*comed + b3*(exp*comed) + covariates,
    never pruning exp, comed, or exp*comed, with strict convergence/separation bounds.
    """
    sub = df.copy()
    inter_col = "__ddi_inter__"
    sub[inter_col] = (sub[exp_col].astype(int) * sub[comed_col].astype(int)).astype(float)
    y = sub[y_col].to_numpy(dtype=float)
    e = sub[exp_col].to_numpy(dtype=float)
    m = sub[comed_col].to_numpy(dtype=float)

    # Check all 4 cells of (exp, comed) x Y have >= 1 event to prevent complete separation of interaction term
    c11 = int(((e == 1) & (m == 1) & (y == 1)).sum())
    c10 = int(((e == 1) & (m == 0) & (y == 1)).sum())
    c01 = int(((e == 0) & (m == 1) & (y == 1)).sum())
    c00 = int(((e == 0) & (m == 0) & (y == 1)).sum())
    if min(c11, c10, c01, c00) == 0 or int(y.sum()) < 10:
        return {
            "converged": False, "status": "separated_interaction",
            "inter_or": np.nan, "inter_ci_lo": np.nan, "inter_ci_hi": np.nan, "inter_p": np.nan,
            "comed_main_or": np.nan, "comed_main_p": np.nan,
            "max_abs_grad": np.nan, "max_abs_beta": np.nan, "max_se": np.nan,
            "retained_covariates": "", "pruned_separating_covariates": "",
            "note": f"Interaction 2x2x2 zero cell (R+M={c11}, R-M={c10}, C+M={c01}, C-M={c00})",
        }

    kept_covs: list[str] = []
    pruned_sep: list[str] = []
    X_base = np.column_stack([np.ones(len(sub)), e, m, sub[inter_col].to_numpy(dtype=float)])
    cur_rank = int(np.linalg.matrix_rank(X_base))
    for cov in covariates:
        vals = sub[cov].to_numpy(dtype=float)
        if np.std(vals) <= 1e-6:
            continue
        if set(np.unique(vals)).issubset({0.0, 1.0}):
            if min(
                int(((y == 1) & (vals == 1)).sum()),
                int(((y == 0) & (vals == 1)).sum()),
                int(((y == 1) & (vals == 0)).sum()),
                int(((y == 0) & (vals == 0)).sum()),
            ) == 0:
                pruned_sep.append(cov)
                continue
            if vals.sum() < 10 or (len(vals) - vals.sum()) < 10:
                continue
        cand = np.column_stack([X_base, vals])
        if int(np.linalg.matrix_rank(cand)) <= cur_rank:
            continue
        X_base = cand
        cur_rank += 1
        kept_covs.append(cov)

    for _ in range(len(kept_covs) + 1):
        X_cols = [exp_col, comed_col, inter_col] + kept_covs
        X = sm.add_constant(sub[X_cols].astype(float), has_constant="add")
        try:
            res = sm.GLM(y, X, family=sm.families.Binomial()).fit(method="IRLS", maxiter=100, tol=1e-10)
            grad = X.to_numpy(dtype=float).T @ (y - res.mu)
            max_grad = float(np.max(np.abs(grad)))
            params, bse = res.params, res.bse
            max_beta = float(np.max(np.abs(params.values)))
            max_se = float(np.max(bse.values))
            nuisance_bad = [
                c for c in kept_covs
                if (not np.isfinite(params[c])) or (not np.isfinite(bse[c])) or abs(float(params[c])) >= 15.0 or float(bse[c]) >= 10.0
            ]
            if nuisance_bad:
                for nb in nuisance_bad:
                    kept_covs.remove(nb)
                    pruned_sep.append(f"{nb}(mv_sep)")
                continue
            bi = float(params[inter_col])
            si = float(bse[inter_col])
            pi = float(res.pvalues[inter_col])
            bm = float(params[comed_col])
            pm = float(res.pvalues[comed_col])
            ok = bool(res.converged) and np.isfinite(bi) and np.isfinite(si) and max_grad < 1e-6 and max_beta < 15.0 and max_se < 10.0
            if not ok:
                return {
                    "converged": False, "status": "failed_convergence",
                    "inter_or": np.nan, "inter_ci_lo": np.nan, "inter_ci_hi": np.nan, "inter_p": np.nan,
                    "comed_main_or": np.nan, "comed_main_p": np.nan,
                    "max_abs_grad": max_grad, "max_abs_beta": max_beta, "max_se": max_se,
                    "retained_covariates": ";".join(kept_covs), "pruned_separating_covariates": ";".join(pruned_sep),
                    "note": "Interaction IRLS failed convergence/separation criteria",
                }
            return {
                "converged": True, "status": "converged",
                "inter_or": math.exp(bi),
                "inter_ci_lo": math.exp(bi - 1.95996398454 * si),
                "inter_ci_hi": math.exp(bi + 1.95996398454 * si),
                "inter_p": pi,
                "comed_main_or": math.exp(bm),
                "comed_main_p": pm,
                "max_abs_grad": max_grad, "max_abs_beta": max_beta, "max_se": max_se,
                "retained_covariates": ";".join(kept_covs), "pruned_separating_covariates": ";".join(pruned_sep),
                "note": "Converged multiplicative DDI interaction IRLS (sex omitted under >85% missingness guard)",
            }
        except Exception as exc:
            if kept_covs:
                pruned_sep.append(f"{kept_covs.pop()}(fit_err)")
                continue
            return {
                "converged": False, "status": "fit_error",
                "inter_or": np.nan, "inter_ci_lo": np.nan, "inter_ci_hi": np.nan, "inter_p": np.nan,
                "comed_main_or": np.nan, "comed_main_p": np.nan,
                "max_abs_grad": np.nan, "max_abs_beta": np.nan, "max_se": np.nan,
                "retained_covariates": "", "pruned_separating_covariates": ";".join(pruned_sep),
                "note": f"Interaction fit error: {exc}",
            }
    return {
        "converged": False, "status": "pruned_out",
        "inter_or": np.nan, "inter_ci_lo": np.nan, "inter_ci_hi": np.nan, "inter_p": np.nan,
        "comed_main_or": np.nan, "comed_main_p": np.nan,
        "max_abs_grad": np.nan, "max_abs_beta": np.nan, "max_se": np.nan,
        "retained_covariates": "", "pruned_separating_covariates": ";".join(pruned_sep),
        "note": "Exhausted interaction covariate pruning",
    }


def run_contrasts_and_combos(ps_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    contrasts = [
        ("Resmetirom_vs_Levothyroxine", "RESMETIROM", "LEVOTHYROXINE"),
        ("Resmetirom_vs_Semaglutide", "RESMETIROM", "SEMAGLUTIDE"),
        ("Resmetirom_vs_ObeticholicAcid", "RESMETIROM", "OBETICHOLIC_ACID"),
        ("Resmetirom_vs_Pioglitazone", "RESMETIROM", "PIOGLITAZONE"),
        ("ObeticholicAcid_vs_Semaglutide", "OBETICHOLIC_ACID", "SEMAGLUTIDE"),
    ]
    strata_defs = [
        ("Global_PS", lambda d: d),
        ("HCP_Only", lambda d: d[d["hcp_reporter"] == 1]),
        ("Liver_MASH_Restricted", lambda d: d[d["indi_seq_liver_mash"] == 1]),
        ("US_REPORTER", lambda d: d[d["us_reporter"] == 1]),
        ("Known_NonUS_REPORTER", lambda d: d[d["known_nonus_reporter"] == 1]),
        ("Age_Ge60", lambda d: d[d["age_ge60"] == 1]),
    ]

    res_rows: list[dict[str, Any]] = []
    mv_rows: list[dict[str, Any]] = []

    for c_name, exp_arm, ref_arm in contrasts:
        pair_df = ps_df[ps_df["drug_arm"].isin([exp_arm, ref_arm])].copy()
        pair_df["is_exp"] = (pair_df["drug_arm"] == exp_arm).astype(int)

        for s_name, s_fn in strata_defs:
            sub = s_fn(pair_df).copy()
            n_exp = int((sub["is_exp"] == 1).sum())
            n_ref = int((sub["is_exp"] == 0).sum())
            if n_exp < 5 or n_ref < 5:
                continue

            # Explicit collinearity / positivity guard: omit sex whenever either arm has >85% missing sex
            # (e.g., Resmetirom 97.3% missing sex via Madrigal PSP vs 0.0-23.9% in comparators!)
            sex_miss_exp = float(sub.loc[sub["is_exp"] == 1, "sex_missing"].mean())
            sex_miss_ref = float(sub.loc[sub["is_exp"] == 0, "sex_missing"].mean())
            sex_guard_omitted = max(sex_miss_exp, sex_miss_ref) > 0.85

            covs_base = ["age_lt18", "age_ge60", "age_missing", "hcp_reporter", "us_reporter", "has_statin", "has_glp1ra"]
            if s_name == "HCP_Only":
                covs_base = [c for c in covs_base if c != "hcp_reporter"]
            elif s_name in ("US_REPORTER", "Known_NonUS_REPORTER"):
                covs_base = [c for c in covs_base if c != "us_reporter"]
            elif s_name == "Age_Ge60":
                covs_base = [c for c in covs_base if c not in ("age_lt18", "age_ge60", "age_missing")]
            if "SEMAGLUTIDE" in (exp_arm, ref_arm):
                covs_base = [c for c in covs_base if c != "has_glp1ra"]

            covs_primary = list(covs_base) if sex_guard_omitted else (covs_base + ["sex_male", "sex_female"])
            covs_with_sex = covs_base + ["sex_male", "sex_female"]

            stratum_records = []
            for ep_name, ep_kind, _ in ENDPOINTS:
                ycol = f"ep__{ep_name}"
                a = int(((sub["is_exp"] == 1) & (sub[ycol] == 1)).sum())
                b = n_exp - a
                c = int(((sub["is_exp"] == 0) & (sub[ycol] == 1)).sum())
                d = n_ref - c
                fres = fisher_or_ci(a, b, c, d)
                glm = fit_binomial_irls(sub, ycol, "is_exp", covs_primary)
                glm_ws = fit_binomial_irls(sub, ycol, "is_exp", covs_with_sex) if sex_guard_omitted else glm

                note_str = glm["note"]
                if sex_guard_omitted and glm["converged"]:
                    note_str += f" | sex omitted by >85% missingness guard (exp={sex_miss_exp*100:.1f}%, ref={sex_miss_ref*100:.1f}%)"

                stratum_records.append({
                    "contrast": c_name, "exp_arm": exp_arm, "ref_arm": ref_arm, "stratum": s_name,
                    "endpoint": ep_name, "endpoint_kind": ep_kind,
                    "n_exp": n_exp, "events_exp": a, "pct_exp": round(fres["pct_exp"], 2),
                    "n_ref": n_ref, "events_ref": c, "pct_ref": round(fres["pct_ref"], 2),
                    "crude_or": round(fres["or"], 4), "crude_ci_lo": round(fres["ci_lo"], 4), "crude_ci_hi": round(fres["ci_hi"], 4),
                    "prop_ratio": round(fres["prop_ratio"], 4) if np.isfinite(fres["prop_ratio"]) else np.nan,
                    "fisher_p": fres["p"], "fisher_q_bh": np.nan,
                    "sex_guard_omitted": sex_guard_omitted,
                    "irls_status": glm["status"],
                    "adj_or": round(glm["adj_or"], 4) if np.isfinite(glm["adj_or"]) else np.nan,
                    "adj_ci_lo": round(glm["adj_ci_lo"], 4) if np.isfinite(glm["adj_ci_lo"]) else np.nan,
                    "adj_ci_hi": round(glm["adj_ci_hi"], 4) if np.isfinite(glm["adj_ci_hi"]) else np.nan,
                    "adj_p": glm["adj_p"], "adj_q_bh": np.nan,
                    "sens_with_sex_adj_or": round(glm_ws["adj_or"], 4) if np.isfinite(glm_ws["adj_or"]) else np.nan,
                    "sens_with_sex_adj_p": glm_ws["adj_p"],
                })
                mv_rows.append({
                    "analysis_family": "HeadToHead_Contrast",
                    "contrast_or_combo": c_name, "stratum": s_name, "endpoint": ep_name,
                    "n_total": len(sub), "events_total": a + c,
                    "irls_status": glm["status"], "converged": glm["converged"],
                    "max_abs_grad": glm["max_abs_grad"],
                    "max_abs_beta": round(glm["max_abs_beta"], 4) if np.isfinite(glm["max_abs_beta"]) else np.nan,
                    "max_se": round(glm["max_se"], 4) if np.isfinite(glm["max_se"]) else np.nan,
                    "retained_covariates": glm["retained_covariates"],
                    "pruned_separating_covariates": glm["pruned_separating_covariates"],
                    "note": note_str,
                })

            # BH FDR per contrast x stratum
            fp_arr = [r["fisher_p"] for r in stratum_records]
            fq_arr = multipletests(fp_arr, method="fdr_bh")[1]
            for r, fq in zip(stratum_records, fq_arr):
                r["fisher_q_bh"] = float(fq)
            valid_adj_idx = [i for i, r in enumerate(stratum_records) if np.isfinite(r["adj_p"])]
            if valid_adj_idx:
                aq_arr = multipletests([stratum_records[i]["adj_p"] for i in valid_adj_idx], method="fdr_bh")[1]
                for idx_i, aq in zip(valid_adj_idx, aq_arr):
                    stratum_records[idx_i]["adj_q_bh"] = float(aq)
            res_rows.extend(stratum_records)

    # Within-arm Resmetirom co-medication & negative-control calibration
    # Negative controls explicitly adjusted for has_statin + has_glp1ra; sex omitted under >85% missingness guard
    res_df = ps_df[ps_df["drug_arm"] == "RESMETIROM"].copy()
    combo_specs = [
        ("Statin_Any", "has_statin", "Clinical_DDI_Test"),
        ("Statin_FDA_Capped_4", "has_capped_statin", "Clinical_DDI_Test"),
        ("GLP1RA_Combo", "has_glp1ra", "Clinical_DualMASH_Combo"),
        ("SGLT2i_Combo", "has_sglt2i", "Clinical_Cardiometabolic_Combo"),
        ("NegCtrl_Pantoprazole", "has_neg_panto", "Negative_Control"),
        ("NegCtrl_Amlodipine", "has_neg_amlo", "Negative_Control"),
        ("NegCtrl_Losartan", "has_neg_losar", "Negative_Control"),
    ]
    combo_eps = [
        "Hepatobiliary / DILI [Composite]",
        "Transaminases Increased [Composite]",
        "Gallbladder / Cholelithiasis [Composite]",
        "Myopathy / Rhabdomyolysis / CPK [Composite]",
        "Myalgia (Pure PT)",
        "Rhabdomyolysis (Pure PT)",
        "Blood Creatine Phosphokinase Increased (Pure PT)",
        "Diarrhoea (Pure PT)",
        "Nausea / Vomiting [Composite]",
        "Pancreatitis [Composite]",
        "Atrial Fibrillation / Flutter [Composite]",
        "Acute Kidney Injury / eGFR Decreased [Composite]",
        "Pruritus (Pure PT)",
    ]
    combo_rows: list[dict[str, Any]] = []
    for s_name, s_df in [("Global_PS", res_df), ("Liver_MASH_Restricted", res_df[res_df["indi_seq_liver_mash"] == 1])]:
        if len(s_df) < 30:
            continue
        sex_miss_s = float(s_df["sex_missing"].mean())
        omit_sex_s = sex_miss_s > 0.85
        for c_lbl, col_flag, role in combo_specs:
            n_with = int((s_df[col_flag] == 1).sum())
            n_without = int((s_df[col_flag] == 0).sum())
            if n_with < 10 or n_without < 10:
                continue
            covs = ["age_ge60", "age_missing", "hcp_reporter", "us_reporter"]
            if not omit_sex_s:
                covs += ["sex_male", "sex_female"]
            # Explicitly adjust negative controls for has_statin + has_glp1ra (and combos for non-overlapping co-meds)
            if role == "Negative_Control":
                covs += ["has_statin", "has_glp1ra"]
            elif col_flag in ("has_statin", "has_capped_statin"):
                covs += ["has_glp1ra"]
            elif col_flag == "has_glp1ra":
                covs += ["has_statin"]
            else:
                covs += ["has_statin", "has_glp1ra"]

            c_recs = []
            for ep_name in combo_eps:
                ycol = f"ep__{ep_name}"
                a = int(((s_df[col_flag] == 1) & (s_df[ycol] == 1)).sum())
                b = n_with - a
                c = int(((s_df[col_flag] == 0) & (s_df[ycol] == 1)).sum())
                d = n_without - c
                fres = fisher_or_ci(a, b, c, d)
                glm = fit_binomial_irls(s_df, ycol, col_flag, covs)
                c_recs.append({
                    "base_arm": "RESMETIROM", "stratum": s_name,
                    "comed_name": c_lbl, "comed_role": role, "endpoint": ep_name,
                    "n_with_comed": n_with, "events_with": a, "pct_with": round(fres["pct_exp"], 2),
                    "n_without_comed": n_without, "events_without": c, "pct_without": round(fres["pct_ref"], 2),
                    "crude_or": round(fres["or"], 4), "crude_ci_lo": round(fres["ci_lo"], 4), "crude_ci_hi": round(fres["ci_hi"], 4),
                    "fisher_p": fres["p"], "fisher_q_bh": np.nan,
                    "irls_status": glm["status"],
                    "adj_or": round(glm["adj_or"], 4) if np.isfinite(glm["adj_or"]) else np.nan,
                    "adj_ci_lo": round(glm["adj_ci_lo"], 4) if np.isfinite(glm["adj_ci_lo"]) else np.nan,
                    "adj_ci_hi": round(glm["adj_ci_hi"], 4) if np.isfinite(glm["adj_ci_hi"]) else np.nan,
                    "adj_p": glm["adj_p"], "adj_q_bh": np.nan,
                    "comed_main_or_in_ref": np.nan,
                    "ref_events_with": np.nan, "ref_n_with": np.nan,
                    "ref_events_without": np.nan, "ref_n_without": np.nan,
                })
                mv_rows.append({
                    "analysis_family": "WithinArm_Combo_Calibration",
                    "contrast_or_combo": f"RESMETIROM+{c_lbl}", "stratum": s_name, "endpoint": ep_name,
                    "n_total": len(s_df), "events_total": a + c,
                    "irls_status": glm["status"], "converged": glm["converged"],
                    "max_abs_grad": glm["max_abs_grad"],
                    "max_abs_beta": round(glm["max_abs_beta"], 4) if np.isfinite(glm["max_abs_beta"]) else np.nan,
                    "max_se": round(glm["max_se"], 4) if np.isfinite(glm["max_se"]) else np.nan,
                    "retained_covariates": glm["retained_covariates"],
                    "pruned_separating_covariates": glm["pruned_separating_covariates"],
                    "note": glm["note"] + (" | sex omitted (>85% missing)" if omit_sex_s else ""),
                })
            fq_arr = multipletests([r["fisher_p"] for r in c_recs], method="fdr_bh")[1]
            for r, fq in zip(c_recs, fq_arr):
                r["fisher_q_bh"] = float(fq)
            v_idx = [i for i, r in enumerate(c_recs) if np.isfinite(r["adj_p"])]
            if v_idx:
                aq_arr = multipletests([c_recs[i]["adj_p"] for i in v_idx], method="fdr_bh")[1]
                for idx_i, aq in zip(v_idx, aq_arr):
                    c_recs[idx_i]["adj_q_bh"] = float(aq)
            combo_rows.extend(c_recs)

    # Explicit Multiplicative DDI Interaction GLMs (Global_PS):
    # exposure + has_capped_statin (or has_statin) + exposure:statin + covariates
    # Separates Resmetirom x Statin interaction from baseline statin myopathy main effect!
    inter_eps = [
        "Myopathy / Rhabdomyolysis / CPK [Composite]",
        "Myalgia (Pure PT)",
        "Rhabdomyolysis (Pure PT)",
        "Hepatobiliary / DILI [Composite]",
        "Transaminases Increased [Composite]",
        "Gallbladder / Cholelithiasis [Composite]",
        "Diarrhoea (Pure PT)",
    ]
    for comp_arm, comp_lbl in [("SEMAGLUTIDE", "Semaglutide"), ("LEVOTHYROXINE", "Levothyroxine")]:
        pair_df = ps_df[ps_df["drug_arm"].isin(["RESMETIROM", comp_arm])].copy()
        pair_df["is_resm"] = (pair_df["drug_arm"] == "RESMETIROM").astype(int)
        for st_lbl, st_col in [("Capped_Statin", "has_capped_statin"), ("Any_Statin", "has_statin")]:
            i_recs = []
            covs_int = ["age_lt18", "age_ge60", "age_missing", "hcp_reporter", "us_reporter"]
            for ep_name in inter_eps:
                ycol = f"ep__{ep_name}"
                r11 = int(((pair_df["is_resm"] == 1) & (pair_df[st_col] == 1) & (pair_df[ycol] == 1)).sum())
                n11 = int(((pair_df["is_resm"] == 1) & (pair_df[st_col] == 1)).sum())
                r10 = int(((pair_df["is_resm"] == 1) & (pair_df[st_col] == 0) & (pair_df[ycol] == 1)).sum())
                n10 = int(((pair_df["is_resm"] == 1) & (pair_df[st_col] == 0)).sum())
                c01 = int(((pair_df["is_resm"] == 0) & (pair_df[st_col] == 1) & (pair_df[ycol] == 1)).sum())
                n01 = int(((pair_df["is_resm"] == 0) & (pair_df[st_col] == 1)).sum())
                c00 = int(((pair_df["is_resm"] == 0) & (pair_df[st_col] == 0) & (pair_df[ycol] == 1)).sum())
                n00 = int(((pair_df["is_resm"] == 0) & (pair_df[st_col] == 0)).sum())

                # Crude Ratio-of-Odds-Ratios (ROR_inter = OR_resm / OR_comp)
                f_resm = fisher_or_ci(r11, n11 - r11, r10, n10 - r10)
                f_comp = fisher_or_ci(c01, n01 - c01, c00, n00 - c00)
                crude_ror = f_resm["or"] / f_comp["or"] if f_comp["or"] > 0 else np.nan

                iglm = fit_ddi_interaction_irls(pair_df, ycol, "is_resm", st_col, covs_int)
                i_recs.append({
                    "base_arm": f"RESMETIROM_vs_{comp_arm}",
                    "stratum": "Global_PS",
                    "comed_name": f"Interaction_Resm_x_{st_lbl}_vs_{comp_lbl}",
                    "comed_role": "Multiplicative_DDI_Interaction",
                    "endpoint": ep_name,
                    "n_with_comed": n11, "events_with": r11, "pct_with": round(r11 / n11 * 100.0, 2) if n11 else 0.0,
                    "n_without_comed": n10, "events_without": r10, "pct_without": round(r10 / n10 * 100.0, 2) if n10 else 0.0,
                    "crude_or": round(crude_ror, 4) if np.isfinite(crude_ror) else np.nan,
                    "crude_ci_lo": np.nan, "crude_ci_hi": np.nan,
                    "fisher_p": np.nan, "fisher_q_bh": np.nan,
                    "irls_status": iglm["status"],
                    "adj_or": round(iglm["inter_or"], 4) if np.isfinite(iglm["inter_or"]) else np.nan,
                    "adj_ci_lo": round(iglm["inter_ci_lo"], 4) if np.isfinite(iglm["inter_ci_lo"]) else np.nan,
                    "adj_ci_hi": round(iglm["inter_ci_hi"], 4) if np.isfinite(iglm["inter_ci_hi"]) else np.nan,
                    "adj_p": iglm["inter_p"], "adj_q_bh": np.nan,
                    "comed_main_or_in_ref": round(iglm["comed_main_or"], 4) if np.isfinite(iglm["comed_main_or"]) else np.nan,
                    "ref_events_with": c01, "ref_n_with": n01,
                    "ref_events_without": c00, "ref_n_without": n00,
                })
                mv_rows.append({
                    "analysis_family": "Multiplicative_DDI_Interaction",
                    "contrast_or_combo": f"Resm_x_{st_lbl}_vs_{comp_lbl}", "stratum": "Global_PS", "endpoint": ep_name,
                    "n_total": len(pair_df), "events_total": r11 + r10 + c01 + c00,
                    "irls_status": iglm["status"], "converged": iglm["converged"],
                    "max_abs_grad": iglm["max_abs_grad"],
                    "max_abs_beta": round(iglm["max_abs_beta"], 4) if np.isfinite(iglm["max_abs_beta"]) else np.nan,
                    "max_se": round(iglm["max_se"], 4) if np.isfinite(iglm["max_se"]) else np.nan,
                    "retained_covariates": iglm["retained_covariates"],
                    "pruned_separating_covariates": iglm["pruned_separating_covariates"],
                    "note": iglm["note"],
                })
            v_idx = [i for i, r in enumerate(i_recs) if np.isfinite(r["adj_p"])]
            if v_idx:
                aq_arr = multipletests([i_recs[i]["adj_p"] for i in v_idx], method="fdr_bh")[1]
                for idx_i, aq in zip(v_idx, aq_arr):
                    i_recs[idx_i]["adj_q_bh"] = float(aq)
            combo_rows.extend(i_recs)

    res_out = pd.DataFrame(res_rows)
    combo_out = pd.DataFrame(combo_rows)
    mv_out = pd.DataFrame(mv_rows)
    res_out.to_csv(BASE_DIR / "faers_thrb_results.csv", index=False)
    combo_out.to_csv(BASE_DIR / "faers_thrb_combo_benchmark.csv", index=False)
    mv_out.to_csv(BASE_DIR / "faers_thrb_multivariable_audit.csv", index=False)
    return res_out, combo_out, mv_out


def build_cohort_audit_table(ps_df: pd.DataFrame, stream_audit: dict[str, Any], excl: dict[str, int]) -> pd.DataFrame:
    rows = []
    for arm in PRIMARY_ARMS:
        sub = ps_df[ps_df["drug_arm"] == arm]
        n = len(sub)
        ages = sub["age_yr"].dropna()
        rows.append({
            "drug_arm": arm,
            "n_single_agent_ps_cases": n,
            "n_hcp_reporter": int(sub["hcp_reporter"].sum()),
            "pct_hcp_reporter": round(sub["hcp_reporter"].mean() * 100.0, 1) if n else 0.0,
            "pct_non_hcp_reporter": round((1.0 - sub["hcp_reporter"].mean()) * 100.0, 1) if n else 0.0,
            "n_us_reporter": int(sub["us_reporter"].sum()),
            "pct_us_reporter": round(sub["us_reporter"].mean() * 100.0, 1) if n else 0.0,
            "n_known_nonus_reporter": int(sub["known_nonus_reporter"].sum()),
            "median_age_yr": round(float(ages.median()), 1) if len(ages) else np.nan,
            "iqr_age_lo": round(float(ages.quantile(0.25)), 1) if len(ages) else np.nan,
            "iqr_age_hi": round(float(ages.quantile(0.75)), 1) if len(ages) else np.nan,
            "pct_age_missing": round(sub["age_missing"].mean() * 100.0, 1) if n else 0.0,
            "pct_female": round(sub["sex_female"].mean() * 100.0, 1) if n else 0.0,
            "pct_sex_missing": round(sub["sex_missing"].mean() * 100.0, 1) if n else 0.0,
            "n_madrigal_psp": int(sub["is_madrigal_psp"].sum()),
            "pct_madrigal_psp": round(sub["is_madrigal_psp"].mean() * 100.0, 1) if n else 0.0,
            "n_indi_seq_liver_mash": int(sub["indi_seq_liver_mash"].sum()),
            "n_indi_seq_pure_mash": int(sub["indi_seq_pure_mash"].sum()),
            "n_indi_seq_thyroid": int(sub["indi_seq_thyroid"].sum()),
            "n_indi_seq_t2d_obesity": int(sub["indi_seq_t2d_obesity"].sum()),
            "n_with_statin": int(sub["has_statin"].sum()),
            "n_with_capped_statin": int(sub["has_capped_statin"].sum()),
            "n_with_glp1ra": int(sub["has_glp1ra"].sum()),
            "n_with_sglt2i": int(sub["has_sglt2i"].sum()),
            "n_with_neg_panto": int(sub["has_neg_panto"].sum()),
            "n_with_neg_amlo": int(sub["has_neg_amlo"].sum()),
            "n_with_neg_losar": int(sub["has_neg_losar"].sum()),
            "n_fatal_de": int(sub["outc_de"].sum()),
            "pct_fatal_de": round(sub["outc_de"].mean() * 100.0, 2) if n else 0.0,
            "route_topical_miscoded_rows": stream_audit["route_topical_miscoded_ps"].get(arm, 0),
            "faers_quarters": stream_audit["quarters"],
            "faers_unique_surviving_cases": stream_audit["unique_surviving_cases"],
            "delete_unique_ids": stream_audit["delete_file_unique_caseids"],
            "delete_matched_ids": stream_audit["deleted_caseids_matched_in_demo"],
            "delete_removed_rows": stream_audit["deleted_demo_rows_removed"],
            "dual_ps_overlap_excluded": excl["dual_ps_overlap_excluded"],
            "fdc_excluded": excl["fdc_excluded"],
            "topical_form_excluded": excl["topical_form_excluded"],
        })
    df = pd.DataFrame(rows)
    df.to_csv(BASE_DIR / "faers_thrb_cohort_audit.csv", index=False)
    return df


def main() -> None:
    run_faers_unit_tests()
    audit_dailymed_and_drugsfda()
    zips = ensure_faers_zips(FAERS_DIR, QUARTERS)
    cases, stream_audit = stream_faers_archives(zips)
    ps_df, excl = build_ps_cohort_frame(cases)
    assert len(ps_df) > 0

    cohort_df = build_cohort_audit_table(ps_df, stream_audit, excl)
    dur_df = compute_ther_durations(cases, ps_df, save_csv=True)
    res_df, combo_df, mv_df = run_contrasts_and_combos(ps_df)

    # Verify strict IRLS convergence invariants across ALL converged models
    conv = mv_df[mv_df["converged"]]
    if len(conv) > 0:
        assert float(conv["max_abs_grad"].max()) < 1e-6, "IRLS gradient tolerance exceeded"
        assert float(conv["max_abs_beta"].max()) < 15.0, "IRLS separation beta exceeded"
        assert float(conv["max_se"].max()) < 10.0, "IRLS SE bound exceeded"

    print(f"\n[PASS] FAERS Cohort Audit ({stream_audit['unique_surviving_cases']:,} unique surviving cases; {len(ps_df):,} single-agent PS cases; {excl['dual_ps_overlap_excluded']} dual-PS excluded):")
    print(cohort_df[["drug_arm", "n_single_agent_ps_cases", "pct_sex_missing", "pct_age_missing", "pct_us_reporter", "pct_hcp_reporter", "pct_madrigal_psp", "n_with_statin", "n_with_glp1ra", "pct_fatal_de", "route_topical_miscoded_rows"]].to_string(index=False))

    print("\n=== Headline Resmetirom vs Levothyroxine (Global_PS — Collinearity-Guarded Cardiac/Thyroid THRA Selectivity) ===")
    h1 = res_df[(res_df["contrast"] == "Resmetirom_vs_Levothyroxine") & (res_df["stratum"] == "Global_PS")][
        ["endpoint", "events_exp", "pct_exp", "events_ref", "pct_ref", "crude_or", "adj_or", "adj_ci_lo", "adj_ci_hi", "adj_q_bh"]
    ]
    print(h1.to_string(index=False))

    print("\n=== Headline Resmetirom vs Semaglutide & vs Obeticholic Acid (Liver_MASH_Restricted — Collinearity-Guarded) ===")
    for cname in ("Resmetirom_vs_Semaglutide", "Resmetirom_vs_ObeticholicAcid"):
        print(f"--- {cname} ---")
        h2 = res_df[(res_df["contrast"] == cname) & (res_df["stratum"] == "Liver_MASH_Restricted")][
            ["endpoint", "events_exp", "pct_exp", "events_ref", "pct_ref", "crude_or", "adj_or", "adj_ci_lo", "adj_ci_hi", "adj_q_bh", "sens_with_sex_adj_or"]
        ]
        print(h2.to_string(index=False))

    print("\n=== Headline Resmetirom Within-Arm Statin, GLP-1RA & Negative Controls (Liver_MASH_Restricted + Global_PS) ===")
    hc = combo_df[(combo_df["comed_role"] != "Multiplicative_DDI_Interaction") & (combo_df["endpoint"].isin([
        "Myopathy / Rhabdomyolysis / CPK [Composite]", "Myalgia (Pure PT)", "Rhabdomyolysis (Pure PT)",
        "Hepatobiliary / DILI [Composite]", "Transaminases Increased [Composite]", "Gallbladder / Cholelithiasis [Composite]", "Diarrhoea (Pure PT)",
    ]))][["stratum", "comed_name", "endpoint", "events_with", "pct_with", "events_without", "pct_without", "crude_or", "adj_or", "adj_ci_lo", "adj_ci_hi", "adj_q_bh"]]
    print(hc.to_string(index=False))

    print("\n=== Explicit Multiplicative DDI Interaction GLMs (Global_PS: Resmetirom x Statin vs Semaglutide & Levothyroxine) ===")
    hi = combo_df[combo_df["comed_role"] == "Multiplicative_DDI_Interaction"][[
        "comed_name", "endpoint", "events_with", "n_with_comed", "ref_events_with", "ref_n_with", "comed_main_or_in_ref", "adj_or", "adj_ci_lo", "adj_ci_hi", "adj_p", "adj_q_bh"
    ]]
    print(hi.to_string(index=False))

    print(f"\n=== IRLS Convergence Audit: {int(mv_df['converged'].sum())}/{len(mv_df)} converged | max |grad|={float(conv['max_abs_grad'].max()):.2e} | max |beta|={float(conv['max_abs_beta'].max()):.2f} | max SE={float(conv['max_se'].max()):.2f} ===")

    print("\n=== Durations Summary ===")
    print(dur_df[["drug_arm", "stratum", "n_with_ps_start_to_stop", "start_to_stop_median_days", "n_with_ps_start_to_init_fda_dt", "start_to_init_fda_dt_median_days"]].to_string(index=False))


if __name__ == "__main__":
    main()
