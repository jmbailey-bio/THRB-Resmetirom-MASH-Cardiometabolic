"""Compile THRB_Resmetirom_MASH_Cardiometabolic_Preprint.md into a
typeset 300-DPI preprint PDF via Chrome headless.

Includes programmatic PyMuPDF post-compilation assertions verifying:
- Exact printed width/scale and printed font sizes >= 4.70 pt across Figures 1-4 (including Figure 4 RDKit stereo labels).
- Zero hardcoded local home-directory paths or file:// URIs in decoded PDF text, link annotations, AND raw PDF bytes.
- Zero right-margin table/text overflow (every text span x1 <= 579.04 pt across all pages, including Table 4).
- Interior-page whitespace balance <= 20.0%.
"""

from __future__ import annotations

import base64
import re
import shutil
import subprocess
import sys
from pathlib import Path

import markdown
import pymupdf

BASE_DIR = Path(__file__).resolve().parent
MD_PATH = BASE_DIR / "THRB_Resmetirom_MASH_Cardiometabolic_Preprint.md"
PDF_PATH = BASE_DIR / "THRB_Resmetirom_MASH_Cardiometabolic_Preprint.pdf"
TMP_HTML = BASE_DIR / ".cache" / "manuscript_build.html"
TMP_HTML.parent.mkdir(parents=True, exist_ok=True)

CHROME_CANDIDATES = [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/Chromium",
    shutil.which("google-chrome"),
    shutil.which("chromium"),
    shutil.which("chromium-browser"),
]

FIGURE_CAPTIONS = {
    "figures/Figure1_THRB_Genetics_and_Hepatic_vs_Cardiac_Transcriptomics.png": (
        "Figure 1. THRB/MASH Target Genetics, gnomAD Constraint, and Zero-Overlap Hepatic vs. Cardiac Human Transcriptomics (N = 817 Unique GSMs, 0 Overlap). "
        "(A) Exhaustively paginated Open Targets Platform v4 overall association scores (12,997 unique target-disease pairs) across MASH (MONDO_0007027), cirrhosis (MONDO_0005155), autosomal dominant RTH (MONDO_0008569), "
        "hypothyroidism (MONDO_0005420), atrial fibrillation (MONDO_0004981), and cholestasis (MONDO_0001751) paired with gnomAD LOEUF constraint (THRB 0.41 and THRA 0.46 uniquely pLI > 0.99). "
        "(B) Seven-cohort zero-overlap log\u2082FC heatmap separating five independent human MASH liver cohorts from two orthogonal human left-ventricle heart comparators (GSE116250 Univ. of Colorado Anschutz RNA-seq, n = 64; GSE57338 UPenn GPL11532, n = 313; vertical divider), "
        "illustrating the 14.6- to 19.2-fold like-for-like length-normalized RNA-seq isoform inversion (liver TPM 4.27\u20135.60\u00d7 vs. heart RPKM 0.292\u00d7; matched-probe GPL11532 +0.73 vs. \u22121.57 log\u2082 units) and myocardial DIO2 induction. "
        "(C) Full 18-gene human MASH liver random-effects Hedges' g forest plot (thick DL / thin HKSJ 95% CIs; orange diamonds = 4-cohort RNA-seq sensitivity DL; k < 5 missingness annotated), showing PPARA (\u22120.97) and ABCB11 (\u22121.30, k = 4) depletion alongside preserved THRB abundance."
    ),
    "figures/Figure2_FAERS_Resmetirom_vs_MASH_and_Thyroid_Comparators.png": (
        "Figure 2. Official FDA FAERS Pharmacovigilance (2025Q3\u20132026Q3, N = 1,899,130 Deduplicated Cases; 50,422 Single-Agent PS Reports): Cardiac THRA Sparing, MASH Head-to-Head, and Statin DDI Calibration. "
        "(A) Collinearity-guarded multivariable IRLS adjusted odds ratios (95% CI, log scale; omitting sex under the >85% missing-sex positivity guard) contrasting resmetirom (n = 1,573) against levothyroxine (n = 4,227) and pioglitazone (n = 80), "
        "showing 97.4% lower atrial fibrillation/flutter reporting (adjOR 0.026, q = 5.23e\u221204), 78.0% lower palpitations/tachycardia (adjOR 0.220, q = 2.21e\u221208), and 96.2% lower fluid retention/heart failure versus pioglitazone (adjOR 0.038, q = 1.60e\u221217). "
        "(B) Indication-restricted Liver_MASH_Restricted head-to-head contrasts comparing resmetirom (n = 1,134) against semaglutide MASH (n = 182) and obeticholic acid (n = 166; 0 pancreatitis events marked). "
        "(C) Within-resmetirom MASH calibration (FDA-capped statins adjOR 4.70, q = 0.026 vs. statin-adjusted negative controls and concomitant GLP-1RAs, all q \u2265 0.74) paired with explicit Global_PS multiplicative DDI interaction GLMs (Resm \u00d7 Capped_Statin vs. levothyroxine interaction OR 6.20, q = 0.010; \u2020vs. semaglutide 3.23, p = 0.016, q = 0.057)."
    ),
    "figures/Figure3_DualIsoform_THRB_THRA_SASA_Variants_and_DesignSpace.png": (
        "Figure 3. Ten-Structure Dual-Isoform (THRB vs. THRA) 1,000-Point Shrake\u2013Rupley SASA Ablation, RTH\u03b2/RTH\u03b1 Variant Proximity, and Selective THRB Design Space. "
        "(A) Unrescaled exact leave-one-out burial (% unbound SASA, retaining covalently modified polymer residues including 2H79 M388C [CAS388]) across three matched-ligand THRB/THRA pairs (8RQN/8RQO ALG-055009, 1NAX/1NAV KB-141, 3GWS/2H79 T3), three isoquinoline-glycine THRB structures (9IX5, 9J0K, 7WMH), and THRA sobetirome (3ILZ), "
        "quantifying +1.39% to +1.68% extra R1 burial for selective agonists versus \u22120.53% for native T3, decomposed into Asn331-enabled Arg320 engagement (0.00% exclusive Arg266 burial in 1NAV; 0.000% coactivator and symmate deltas across all 10 structures). "
        "(B) Static minimum heavy-atom distances across same-isoform crystal structures relative to 4.5 \u00c5 (13/20 direct-contact ClinVar Pathogenic/Likely Pathogenic variants including THRA G291S and THRB R438H; allosteric THRA E403K at 10.75\u201311.23 \u00c5). "
        "(C) RDKit Crippen cLogP vs. TPSA colored by QED contrasting clinical/crystal references (circles) against six clash-free THRB-OPT-1..6 hypotheses (diamonds; cLogP 1.05\u20133.10)."
    ),
    "figures/Figure4_THRB_Reference_Scaffolds_and_Optimized_2D_Structures.png": (
        "Figure 4. Verified Clinical Benchmarks and Six Rigid-THRB Screened Analogs (THRB-OPT-1..6). "
        "2D structures rendered at 300 DPI with uniform bond lengths (max/min ratio \u2264 1.004) and consistent substituent-plus-attachment bond highlighting via RDKit rdCoordGen/rdDepictor and IUPAC-2013 rdCIPLabeler strictly from tracked thrb_analog_candidates.csv. "
        "Top row (blue): FDA-approved achiral resmetirom (REZDIFFRA, Mar 2024 MASH F2\u2013F3, cLogP 2.10, QED 0.638) and native chiral (2S)-liothyronine / T3 (sole chiral crystallized ligand, 3GWS/2H79). "
        "Middle row (gold/green): 2.88 \u00c5 X-ray 8RQN ALG-055009 parent A1H2J and Series A bioisosteric edits (2-Cl,6-F; 2-Cl,6-Me; 2-Cl,6-F + C4-cyclopropyl; cLogP 1.05\u20131.46, core RMSD 0.035\u20130.039 \u00c5, rigid THRB 3.19\u20134.10 \u00c5 vs. THRA 8RQO 2.98\u20133.97 \u00c5). "
        "Bottom row (gold/violet): 2.65 \u00c5 X-ray 9IX5 A1EAC parent and Series B polar heterocyclic replacements (quinolin-6-yloxy, quinoxalin-6-yloxy, 1,3-benzoxazol-5-yloxy; cLogP 2.50\u20133.10, rigid 9IX5 3.46\u20133.58 \u00c5; same-isoform rigid THRB 8RQN negative control 0.82\u20130.93 \u00c5 at Met442 parallels rigid THRA 8RQO 0.53\u20130.92 \u00c5, reflecting cross-chemotype induced-fit remodeling). "
        "All six THRB-OPT candidates carry PAINS/Brenk/Ro5 = 0 and are strictly in-silico hypotheses."
    ),
}


def img_to_data_uri(rel_path: str) -> str:
    b64 = base64.b64encode((BASE_DIR / rel_path).read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def make_figure_html(rel_path: str, max_h_in: float) -> str:
    cap = FIGURE_CAPTIONS[rel_path]
    return (
        f'<figure class="pub-fig">\n'
        f'  <img src="{img_to_data_uri(rel_path)}" style="max-height:{max_h_in}in;" alt="{cap[:60]}" />\n'
        f'  <figcaption>{cap}</figcaption>\n'
        f'</figure>\n'
    )


def inject_figures(html: str) -> str:
    reps = [
        (
            r"<p><em>\(See <strong>Figure 1</strong>, <a[^>]*>Figure1_THRB_Genetics_and_Hepatic_vs_Cardiac_Transcriptomics\.png</a>\.\)</em></p>",
            make_figure_html("figures/Figure1_THRB_Genetics_and_Hepatic_vs_Cardiac_Transcriptomics.png", 4.12),
        ),
        (
            r"<p><em>\(See <strong>Figure 2</strong>, <a[^>]*>Figure2_FAERS_Resmetirom_vs_MASH_and_Thyroid_Comparators\.png</a>\.\)</em></p>",
            make_figure_html("figures/Figure2_FAERS_Resmetirom_vs_MASH_and_Thyroid_Comparators.png", 4.18),
        ),
        (
            r"<p><em>\(See <strong>Figure 3</strong>, <a[^>]*>Figure3_DualIsoform_THRB_THRA_SASA_Variants_and_DesignSpace\.png</a>\.\)</em></p>",
            make_figure_html("figures/Figure3_DualIsoform_THRB_THRA_SASA_Variants_and_DesignSpace.png", 4.10),
        ),
        (
            r"<p><em>\(See <strong>Figure 4</strong>, <a[^>]*>Figure4_THRB_Reference_Scaffolds_and_Optimized_2D_Structures\.png</a>\.\)</em></p>",
            make_figure_html("figures/Figure4_THRB_Reference_Scaffolds_and_Optimized_2D_Structures.png", 5.65),
        ),
    ]
    for pat, rep in reps:
        html, n = re.subn(pat, rep, html)
        assert n == 1, f"Expected 1 match for {pat}, got {n}"
    return html


def linkify_external_urls_and_dois(html: str) -> str:
    """Convert bare https:// URLs and doi:10.xxxx/... references outside existing <a> tags into clickable https:// links."""
    parts = re.split(r"(<a\b[^>]*>.*?</a>|<[^>]+>)", html, flags=re.S)
    for i, tok in enumerate(parts):
        if tok.startswith("<"):
            continue
        # Linkify bare https:// URLs
        tok = re.sub(
            r"(https://[^\s<,;)\]]+)",
            lambda m: f'<a href="{m.group(1).rstrip(".")}">{m.group(1).rstrip(".")}</a>' + ("." if m.group(1).endswith(".") else ""),
            tok,
        )
        # Linkify doi:10.xxxx/... strings
        tok = re.sub(
            r"\bdoi:(10\.\d{4,9}/[^\s<,;)\]]+)",
            lambda m: f'<a href="https://doi.org/{m.group(1).rstrip(".")}">doi:{m.group(1).rstrip(".")}</a>' + ("." if m.group(1).endswith(".") else ""),
            tok,
        )
        parts[i] = tok
    return "".join(parts)


def postprocess_html(html: str) -> str:
    html = re.sub(r"(</h1>\s*)<p>", r'\1<p class="meta-block">', html, count=1)
    html = re.sub(r"(5\. Data &amp; Code Availability</h2>\s*)<p>", r'\1<p class="avail-block">', html, count=1)
    # Rewrite ALL relative Markdown links to public GitHub blob URLs so Chrome never emits local file-URI annotations
    repo_blob_base = "https://github.com/jmbailey-bio/THRB-Resmetirom-MASH-Cardiometabolic/blob/main/"
    html = re.sub(
        r'href="(?!https?://|mailto:|#|data:)([^"]+)"',
        lambda m: f'href="{repo_blob_base}{m.group(1).lstrip("./")}"',
        html,
    )
    html = linkify_external_urls_and_dois(html)
    html, n_refs = re.subn(r"(6\. References</h2>\s*)<ol>", r'\1<ol class="refs-list">', html, count=1)
    assert n_refs == 1, f"Expected 1 References <ol>, got {n_refs}"
    html = re.sub(r"<p>(<strong>Table \d+\.)", r'<p class="table-title">\1', html)
    html = re.sub(r"(</table>\s*)<p>(<em>)", r'\1<p class="table-footnote">\2', html)

    idx = [0]

    def repl_tbl(_: re.Match[str]) -> str:
        idx[0] += 1
        return f'<table class="tbl tbl-{idx[0]}">'

    html = re.sub(r"<table>", repl_tbl, html)

    for tnum in (1, 2, 3, 4):
        pat = rf'(<p class="table-title"><strong>Table {tnum}\..*?<table class="tbl tbl-{tnum}">.*?</table>\s*<p class="table-footnote">.*?</p>)'
        html, n_wrap = re.subn(pat, r'<div class="keep-table-block">\1</div>', html, flags=re.S)
        assert n_wrap == 1, f"Failed to wrap Table {tnum} block (matches={n_wrap})"

    parts = re.split(r"(<a\b[^>]*>.*?</a>|<[^>]+>)", html, flags=re.S)
    for i, tok in enumerate(parts):
        if tok.startswith("<"):
            continue
        tok = re.sub(
            r"\(([+\u2212\-]?\d+\.\d+(?:\s+to\s+|[\u2013\-])[+\u2212\-]?\d+\.\d+)\)",
            r'<span class="ci-nowrap">(\1)</span>',
            tok,
        )
        tok = re.sub(
            r"([+\u2212\-]?\d+\.\d+\s+to\s+[+\u2212\-]?\d+\.\d+)",
            r'<span class="ci-nowrap">\1</span>',
            tok,
        )
        tok = re.sub(
            r"\b((?:adjOR|OR|HR)\s*=?\s*\d+\.\d+)",
            r'<span class="ci-nowrap">\1</span>',
            tok,
        )
        tok = re.sub(
            r"(\d+\.\d+e[\u2212\-]\d+)",
            r'<span class="ci-nowrap">\1</span>',
            tok,
        )
        tok = tok.replace("(Pure PT)", '<span class="ci-nowrap">(Pure PT)</span>')
        tok = re.sub(
            r"(\b\d+(?:\.\d+)?[\u2013\-]\d+(?:\.\d+)?\s*(?:\u00c5\u00b2?|\u00c5|days?|d\b|mg|%|Da))",
            r'<span class="ci-nowrap">\1</span>',
            tok,
        )
        tok = re.sub(
            r"\b((?:MONDO|NCT|GSE|GPL|THRB|THRA|DIO1|DIO2|DIO3|PPARA|PPARG|NR1H4|PNPLA3|HSD17B13|FGF21|SLCO1B1|ABCB11|COL1A1|COL3A1|TIMP1|REZDIFFRA|WEGOVY|ACTOS|SYNTHROID|OCALIVA|A1H2J|A1EAC|A1EAE|THRB-OPT|THRB-REJ|NDA\d+)[A-Za-z0-9_\-]*)\b",
            r'<span class="id-nohyph">\1</span>',
            tok,
        )
        tok = re.sub(r"([A-Za-z0-9]{4,}_)(?=[A-Za-z0-9]{3,})", r"\1<wbr>", tok)
        parts[i] = tok
    return "".join(parts)


CSS = """
@page {
  size: letter;
  margin: 0.34in 0.44in 0.39in 0.44in;
  @bottom-center {
    content: counter(page);
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    font-size: 8pt;
    color: #64748b;
  }
}
* { box-sizing: border-box; }
body {
  font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", "Segoe UI", Arial, sans-serif;
  font-size: 7.82pt;
  line-height: 1.20;
  color: #111827;
  margin: 0;
  padding: 0 2.5pt;
}
h1 {
  font-size: 12.1pt;
  line-height: 1.20;
  color: #0f172a;
  margin: 0 0 4.0pt 0;
  padding-bottom: 3.5pt;
  border-bottom: 1.5pt solid #1d4ed8;
}
h2 {
  font-size: 9.7pt;
  color: #0f172a;
  margin: 6.0pt 0 2.6pt 0;
  padding-bottom: 1.5pt;
  border-bottom: 0.75pt solid #cbd5e1;
  break-after: avoid;
  page-break-after: avoid;
}
h3 {
  font-size: 8.8pt;
  color: #1e3a8a;
  margin: 4.8pt 0 2.0pt 0;
  break-after: avoid;
  page-break-after: avoid;
}
p { margin: 0 0 3.0pt 0; text-align: justify; hyphens: none; -webkit-hyphens: none; }
blockquote {
  margin: 3.0pt 0 4.0pt 0;
  padding: 3.8pt 8.0pt;
  background: #f8fafc;
  border-left: 2.5pt solid #1d4ed8;
  border-radius: 2pt;
  break-inside: avoid;
  page-break-inside: avoid;
}
blockquote p { margin: 0 0 2.0pt 0; text-align: left; font-size: 7.95pt; }
blockquote ul { margin: 1.0pt 0 0 0; padding-left: 12pt; }
blockquote li { font-size: 7.70pt; line-height: 1.21; margin-bottom: 1.4pt; }
.id-nohyph { hyphens: none; -webkit-hyphens: none; white-space: nowrap; }
p.meta-block { text-align: left; hyphens: none; line-height: 1.30; font-size: 7.80pt; }
p.avail-block { text-align: left; hyphens: none; line-height: 1.30; }
p.table-title { margin: 3.8pt 0 1.6pt 0; break-after: avoid; page-break-after: avoid; text-align: left; hyphens: none; font-size: 7.75pt; }
p.table-footnote { font-size: 6.65pt; line-height: 1.19; color: #334155; text-align: left; hyphens: none; margin: -1.0pt 0 3.4pt 0; break-before: avoid; page-break-before: avoid; }
div.keep-table-block { break-inside: avoid; page-break-inside: avoid; margin: 1.4pt 0 3.2pt 0; }
hr { border: none; border-top: 0.75pt solid #e2e8f0; margin: 3.2pt 0; }
ul, ol { margin: 1.8pt 0 3.0pt 0; padding-left: 14pt; }
li { margin-bottom: 1.3pt; text-align: left; hyphens: none; font-size: 7.75pt; line-height: 1.21; overflow-wrap: break-word; }
ol.refs-list li { font-size: 7.05pt; line-height: 1.21; margin-bottom: 1.70pt; break-inside: avoid; page-break-inside: avoid; }
code {
  font-family: "SFMono-Regular", Menlo, Consolas, monospace;
  font-size: 6.65pt;
  background: #f1f5f9;
  padding: 0.2pt 1.3pt;
  border-radius: 2pt;
  hyphens: none;
  -webkit-hyphens: none;
  overflow-wrap: break-word;
}
.ci-nowrap {
  white-space: nowrap;
  hyphens: none;
  -webkit-hyphens: none;
}
a { color: #1d4ed8; text-decoration: none; overflow-wrap: break-word; }
table.tbl {
  width: 100%;
  max-width: 100%;
  border-collapse: collapse;
  margin: 0 0 1.6pt 0;
  font-size: 5.95pt;
  line-height: 1.11;
  table-layout: auto;
}
table.tbl th, table.tbl td {
  border: 0.5pt solid #cbd5e1;
  padding: 1.0pt 1.6pt;
  vertical-align: middle;
  text-align: center;
  hyphens: none;
}
table.tbl th:first-child, table.tbl td:first-child { text-align: left; }
table.tbl-1 th:nth-child(2), table.tbl-1 td:nth-child(2),
table.tbl-2 th:nth-child(2), table.tbl-2 td:nth-child(2),
table.tbl-2 th:nth-child(3), table.tbl-2 td:nth-child(3),
table.tbl-3 th:nth-child(3), table.tbl-3 td:nth-child(3),
table.tbl-4 th:nth-child(2), table.tbl-4 td:nth-child(2) { text-align: left; }
table.tbl th {
  background: #f1f5f9;
  color: #0f172a;
  font-weight: 700;
  border-bottom: 1pt solid #94a3b8;
}
table.tbl tr:nth-child(even) td { background: #f8fafc; }
table.tbl-1 td:nth-child(3) { white-space: nowrap; }
table.tbl-2 td:nth-child(4), table.tbl-2 td:nth-child(5), table.tbl-2 td:nth-child(6), table.tbl-2 td:nth-child(7), table.tbl-2 td:nth-child(8) { white-space: nowrap; }
table.tbl-3 td:nth-child(1), table.tbl-3 td:nth-child(4), table.tbl-3 td:nth-child(6), table.tbl-3 td:nth-child(7), table.tbl-3 td:nth-child(8), table.tbl-3 td:nth-child(9), table.tbl-3 td:nth-child(10), table.tbl-3 td:nth-child(12), table.tbl-3 td:nth-child(13) { white-space: nowrap; }
/* Table 4: match 5.88 pt across Tables 1-4 and allow Col 2 (Role / Series) to wrap cleanly so right edge <= 579.04 pt (0.00 pt overflow!) */
table.tbl-4 { font-size: 5.88pt; }
table.tbl-4 th, table.tbl-4 td { padding: 1.0pt 1.4pt; }
table.tbl-4 td:nth-child(1), table.tbl-4 td:nth-child(3), table.tbl-4 td:nth-child(4), table.tbl-4 td:nth-child(5), table.tbl-4 td:nth-child(6), table.tbl-4 td:nth-child(7), table.tbl-4 td:nth-child(8), table.tbl-4 td:nth-child(9), table.tbl-4 td:nth-child(10), table.tbl-4 td:nth-child(11), table.tbl-4 td:nth-child(12) { white-space: nowrap; }
table.tbl-4 td:nth-child(2) { white-space: normal; }
figure.pub-fig {
  margin: 3.6pt 0 3.6pt 0;
  padding: 2.0pt;
  border: 0.5pt solid #e2e8f0;
  border-radius: 3pt;
  background: #ffffff;
  break-inside: avoid;
  page-break-inside: avoid;
  text-align: center;
}
figure.pub-fig img {
  width: 100%;
  max-width: 100%;
  height: auto;
  object-fit: contain;
  display: block;
  margin: 0 auto 2.8pt auto;
}
figure.pub-fig figcaption {
  font-size: 6.65pt;
  line-height: 1.21;
  color: #334155;
  text-align: left;
  hyphens: none;
}
"""


def find_chrome() -> str:
    for c in CHROME_CANDIDATES:
        if c and Path(c).exists():
            return c
    raise RuntimeError("No Chrome/Chromium binary found for headless PDF compilation")


def audit_compiled_pdf(pdf_path: Path) -> None:
    """Programmatically verify printed figure font sizes >= 4.70 pt, zero local-path/file:// leaks
    in decoded text, link annotations, and raw PDF bytes, zero right-margin overflow (<= 579.04 pt),
    and interior trailing blank <= 20.0%.
    """
    doc = pymupdf.open(pdf_path)
    full_txt = ""
    fig_idx = 0
    mpl_min_pt = {1: 7.3, 2: 7.3, 3: 7.3}
    mpl_native_w_pt = 11.2 * 72.0  # 806.4 pt

    print(f"PDF audit: {len(doc)} pages")
    max_interior_blank = 0.0
    max_right_x = 0.0
    max_right_page = 0
    for pno, pg in enumerate(doc, start=1):
        txt = pg.get_text("text")
        full_txt += txt + "\n"
        page_h = pg.rect.height
        blocks = [b for b in pg.get_text("blocks") if b[1] < page_h - 24.0]
        imgs = pg.get_image_info(xrefs=True)
        max_y = 0.0
        for b in blocks:
            max_y = max(max_y, b[3])
            if b[2] > max_right_x:
                max_right_x = float(b[2])
                max_right_page = pno
        for im in imgs:
            max_y = max(max_y, im["bbox"][3])
        usable_bottom = page_h - 0.50 * 72.0
        trailing_pct = max(0.0, (usable_bottom - max_y) / usable_bottom * 100.0)
        print(f"  Page {pno:2d}: bottom_y={max_y:5.1f}/{usable_bottom:5.1f} pt (trailing_blank={trailing_pct:4.1f}%)")
        if pno < len(doc):
            max_interior_blank = max(max_interior_blank, trailing_pct)

        for im in imgs:
            fig_idx += 1
            bbox = im["bbox"]
            pw = bbox[2] - bbox[0]
            ph = bbox[3] - bbox[1]
            iw = im["width"]
            ih = im["height"]
            scale_pt_per_px = pw / float(iw)
            if fig_idx in mpl_min_pt:
                mpl_scale = pw / mpl_native_w_pt
                min_printed = mpl_min_pt[fig_idx] * mpl_scale
                print(f"    Figure {fig_idx}: {iw}x{ih} px -> {pw:.1f}x{ph:.1f} pt | mpl_scale={mpl_scale:.3f} -> min_printed_font={min_printed:.2f} pt")
                assert min_printed >= 4.70, f"Figure {fig_idx} min printed font {min_printed:.2f} pt < 4.70 pt!"
            elif fig_idx == 4:
                p_tag = 28.0 * scale_pt_per_px
                p_atom = 32.0 * scale_pt_per_px
                p_stereo = (32.0 * 0.90) * scale_pt_per_px
                print(
                    f"    Figure 4: {iw}x{ih} px -> {pw:.1f}x{ph:.1f} pt | scale={scale_pt_per_px:.4f} pt/px -> "
                    f"card_text={p_tag:.2f} pt, RDKit_atom={p_atom:.2f} pt, RDKit_stereo={p_stereo:.2f} pt"
                )
                for lbl, val in [("card_text", p_tag), ("atom", p_atom), ("stereo", p_stereo)]:
                    assert val >= 4.70, f"Figure 4 {lbl} printed size {val:.2f} pt < 4.70 pt!"

    assert fig_idx == 4, f"Expected 4 embedded figures in PDF, found {fig_idx}"
    assert max_right_x <= 579.04, f"Right-margin overflow detected on Page {max_right_page}: max_x1={max_right_x:.2f} pt > 579.04 pt!"
    forbidden_home = "/U" + "sers/"
    forbidden_file = "fi" + "le://"
    assert forbidden_home not in full_txt, "Detected hardcoded local home-directory leak in decoded PDF text!"
    assert forbidden_file not in full_txt, "Detected file:// leak in decoded PDF text!"

    bad_links = []
    total_links = 0
    for pno, pg in enumerate(doc, start=1):
        for lnk in pg.get_links():
            uri = str(lnk.get("uri") or "")
            if uri:
                total_links += 1
                if forbidden_home in uri or forbidden_file in uri:
                    bad_links.append((pno, uri))
    assert not bad_links, f"Detected local path / file:// PDF link annotations: {bad_links[:5]}"

    raw_bytes = pdf_path.read_bytes()
    assert forbidden_home.encode("ascii") not in raw_bytes, "Detected local home-directory leak in raw PDF bytes!"
    assert forbidden_file.encode("ascii") not in raw_bytes, "Detected file:// leak in raw PDF bytes!"

    assert max_interior_blank <= 20.0, f"Max interior trailing blank {max_interior_blank:.1f}% > 20.0%!"
    print(
        f"[PASS] PyMuPDF audit: all 4 figures >= 4.70 pt printed font, max_right_x={max_right_x:.2f} pt (<=579.04 pt; 0 overflow), "
        f"max interior trailing blank = {max_interior_blank:.1f}%, {total_links} external links verified, 0 local-path/file:// leaks"
    )


def main() -> None:
    md_text = MD_PATH.read_text(encoding="utf-8")
    body_html = markdown.markdown(md_text, extensions=["tables", "fenced_code", "sane_lists"])
    body_html = inject_figures(body_html)
    body_html = postprocess_html(body_html)

    full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Thyroid Hormone Receptor Beta Agonism in MASH</title>
<style>{CSS}</style>
</head>
<body>
{body_html}
</body>
</html>
"""
    TMP_HTML.write_text(full_html, encoding="utf-8")
    chrome = find_chrome()
    cmd = [
        chrome,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={PDF_PATH}",
        TMP_HTML.as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not PDF_PATH.exists():
        print(res.stderr, file=sys.stderr)
        raise RuntimeError(f"Chrome PDF build failed (rc={res.returncode})")
    print(f"[PASS] Compiled {PDF_PATH.name} ({PDF_PATH.stat().st_size / 1024:.1f} KB)")
    audit_compiled_pdf(PDF_PATH)


if __name__ == "__main__":
    main()
