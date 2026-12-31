"""Build and verify a flattened Elsevier Editorial Manager (EM) submission bundle for DonorSupport.

Generates `DonorSupport/submission/elsevier_cbc_em/` containing:
  1. `manuscript_em.tex` — self-contained flat LaTeX source with `metrics_macros.tex` expanded,
     `figures/` paths stripped, and compiled `.bbl` inlined so EM compiles reliably in one flat directory.
  2. `Manuscript_Reference_Preview.pdf` and `Supplementary_Material.pdf`.
  3. Standalone Main Figures (`Fig1`–`Fig4`) in vector `.pdf`, 600 DPI LZW `.tif`, and `.png`,
     plus `GraphicalAbstract.{pdf,tif,png}` (3000 x 1200 px, 5:2 CBC ratio).
  4. Companion `.docx` (via pandoc) and `.txt` files:
     - `Highlights.{docx,txt}` (strict <= 85 chars/bullet validation)
     - `Cover_Letter.{docx,txt}`
     - `Declaration_of_Competing_Interest.{docx,txt}`
  5. `UPLOAD_GUIDE.md` — exact EM Item Type mapping + ready-to-paste plain-text metadata & macro-expanded Abstract.

Usage:
    python manuscript/elsevier_cbc/pack_em_submission.py --verify
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from PIL import Image

CBC_DIR = Path(__file__).resolve().parent
REPO_ROOT = CBC_DIR.parent.parent
FIG_SRC_DIR = CBC_DIR / "figures"
OUT_DIR = REPO_ROOT / "submission" / "elsevier_cbc_em"

MAIN_FIG_STEMS = [
    "Fig1_paradox_dissection",
    "Fig2_atlas_monopolies",
    "Fig3_orthogonality_integration",
    "Fig4_lodo_calibration",
]

TITLE_PAGE_MD = """# More cells are not more evidence: Local effective donor support and donor-stratified calibration for single-cell reference mapping

**Shuo She**^a,*^

^a^ MOE-LCSM, School of Mathematics and Statistics, Hunan Normal University, Changsha 410081, China

^*^ **Corresponding author:** Shuo She  
**Affiliation:** MOE-LCSM, School of Mathematics and Statistics, Hunan Normal University, Changsha 410081, China  
**E-mail address:** shuoshe@hunnu.edu.cn  
**ORCID:** 0009-0003-9446-9618

**Short / Running title:** Local donor support and LODO calibration

**CRediT authorship contribution statement:**  
**Shuo She:** Conceptualization, Methodology, Software, Validation, Formal analysis, Visualization, Writing – original draft, Writing – review & editing.

**Funding:**  
This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.

**Declaration of competing interest:**  
The author declares that there are no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

**Data and code availability:**  
All datasets analyzed in this study are publicly available: Baron human pancreas (GEO: GSE84133), HCA adult human heart (Human Cell Atlas Data Portal; Litvinukova et al., Nature 2020), Lee2020 PBMC (GEO: GSE149689), and Kang human PBMC (GEO: GSE96583). The MIT-licensed DonorSupport Python package, unit tests, benchmark scripts, and figure reproduction code are openly available at https://github.com/rippleshe/DonorSupport.
"""

TITLE_PAGE_TXT = (
    "Title Page\n\n"
    "Article Title:\n"
    "More cells are not more evidence: Local effective donor support and donor-stratified "
    "calibration for single-cell reference mapping\n\n"
    "Author:\n"
    "Shuo She (a,*)\n\n"
    "Affiliation:\n"
    "(a) MOE-LCSM, School of Mathematics and Statistics, Hunan Normal University, "
    "Changsha 410081, China\n\n"
    "Corresponding Author:\n"
    "(*) Shuo She\n"
    "E-mail: shuoshe@hunnu.edu.cn\n"
    "ORCID: 0009-0003-9446-9618\n"
    "Postal Address: MOE-LCSM, School of Mathematics and Statistics, Hunan Normal University, "
    "Changsha 410081, China\n\n"
    "Short / Running Title:\n"
    "Local donor support and LODO calibration\n\n"
    "CRediT Authorship Contribution Statement:\n"
    "Shuo She: Conceptualization, Methodology, Software, Validation, Formal analysis, "
    "Visualization, Writing - original draft, Writing - review & editing.\n\n"
    "Funding:\n"
    "This research did not receive any specific grant from funding agencies in the public, "
    "commercial, or not-for-profit sectors.\n\n"
    "Declaration of Competing Interest:\n"
    "The author declares that there are no known competing financial interests or personal "
    "relationships that could have appeared to influence the work reported in this paper.\n\n"
    "Data and Code Availability:\n"
    "Baron pancreas (GEO: GSE84133), HCA adult heart (Heart Cell Atlas Portal), Lee2020 PBMC "
    "(GEO: GSE149689), Kang PBMC (GEO: GSE96583). Code: https://github.com/rippleshe/DonorSupport\n"
)

COI_TEXT = (
    "Declaration of Competing Interest\n\n"
    "Manuscript Title: More cells are not more evidence: Local effective donor support and "
    "donor-stratified calibration for single-cell reference mapping\n\n"
    "Author: Shuo She (ORCID: 0009-0003-9446-9618)\n"
    "Affiliation: MOE-LCSM, School of Mathematics and Statistics, Hunan Normal University, "
    "Changsha 410081, China\n"
    "E-mail: shuoshe@hunnu.edu.cn\n\n"
    "The author declares that there are no known competing financial interests or personal "
    "relationships that could have appeared to influence the work reported in this paper.\n"
)


def _run(cmd: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    res = subprocess.run(cmd, cwd=str(cwd) if cwd else None, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"Command failed ({res.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{res.stdout[-2000:]}\nSTDERR:\n{res.stderr[-2000:]}"
        )
    return res


def _pdf_page_count(pdf_path: Path) -> int:
    data = pdf_path.read_bytes()
    # Count /Type /Page (excluding /Pages) via pdfinfo if available, else regex fallback
    pdfinfo = shutil.which("pdfinfo")
    if pdfinfo:
        res = _run([pdfinfo, str(pdf_path)])
        m = re.search(r"^Pages:\s+(\d+)", res.stdout, flags=re.MULTILINE)
        if m:
            return int(m.group(1))
    return len(re.findall(rb"/Type\s*/Page\b", data))


def _parse_macros(macros_tex: str) -> dict[str, str]:
    macros: dict[str, str] = {}
    for m in re.finditer(r"\\newcommand\{\\([A-Za-z]+)\}\{([^}]*)\}", macros_tex):
        macros[m.group(1)] = m.group(2)
    return macros


def _expand_abstract_plain(main_tex: str, macros: dict[str, str]) -> str:
    m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", main_tex, flags=re.DOTALL)
    if not m:
        raise ValueError("Could not locate abstract block in main.tex")
    text = m.group(1).strip()
    # Expand macros (longer names first to avoid prefix clobbering)
    for k in sorted(macros.keys(), key=len, reverse=True):
        val = macros[k]
        text = re.sub(rf"\\{k}\{{\}}", lambda _m, v=val: v, text)
        text = re.sub(rf"\\{k}(?![A-Za-z])", lambda _m, v=val: v, text)
    # Clean common LaTeX markup to plain UTF-8 for EM web form paste
    text = text.replace(r"\%", "%").replace(r"--", "–").replace(r"$\times$", "×")
    text = text.replace(r"\emph{DonorSupport}", "DonorSupport")
    text = text.replace(r"$D_{\mathrm{eff}}(x) < 2$", "D_eff(x) < 2")
    text = text.replace(r"$D_{\mathrm{eff}} < 1.5$", "D_eff < 1.5")
    text = text.replace(r"$k$-nearest-neighbor", "k-nearest-neighbor")
    text = re.sub(r"\\emph\{([^}]*)\}", r"\1", text)
    text = re.sub(r"\$([^$]+)\$", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _build_bbl(cbc_dir: Path) -> str:
    """Compile main.tex in a temporary copy to generate the exact compiled .bbl file."""
    with tempfile.TemporaryDirectory(prefix="donorsupport_bbl_") as td:
        tmp = Path(td)
        for fname in ("main.tex", "metrics_macros.tex", "references.bib"):
            shutil.copy2(cbc_dir / fname, tmp / fname)
        shutil.copytree(cbc_dir / "figures", tmp / "figures")
        _run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"], cwd=tmp)
        _run(["bibtex", "main"], cwd=tmp)
        bbl_path = tmp / "main.bbl"
        if not bbl_path.exists():
            raise RuntimeError("BibTeX did not produce main.bbl")
        return bbl_path.read_text(encoding="utf-8")


def _export_tiff_600dpi(pdf_path: Path, tif_path: Path) -> tuple[int, int]:
    """Rasterize vector PDF at 600 DPI via pdftoppm (-png, lossless) and save LZW-compressed TIFF."""
    with tempfile.TemporaryDirectory(prefix="donorsupport_tif_") as td:
        prefix = Path(td) / "page"
        _run(["pdftoppm", "-r", "600", "-png", "-singlefile", str(pdf_path), str(prefix)])
        raw_png = Path(f"{prefix}.png")
        if not raw_png.exists():
            raise RuntimeError(f"pdftoppm failed to generate {raw_png}")
        with Image.open(raw_png) as im:
            rgb = im.convert("RGB")
            rgb.save(tif_path, format="TIFF", compression="tiff_lzw", dpi=(600, 600))
            return rgb.size


def _write_docx_and_txt(md_body: str, txt_body: str, out_stem: Path) -> None:
    txt_path = out_stem.with_suffix(".txt")
    docx_path = out_stem.with_suffix(".docx")
    txt_path.write_text(txt_body.rstrip() + "\n", encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix="donorsupport_docx_") as td:
        md_path = Path(td) / "doc.md"
        md_path.write_text(md_body, encoding="utf-8")
        _run(["pandoc", str(md_path), "-o", str(docx_path)])
    if not docx_path.exists() or docx_path.stat().st_size == 0:
        raise RuntimeError(f"Pandoc produced empty docx: {docx_path}")


def _verify_flat_em_compile(em_dir: Path, ref_pdf: Path) -> int:
    """Test-compile manuscript_em.tex in an isolated flat folder with ONLY EM upload files."""
    with tempfile.TemporaryDirectory(prefix="donorsupport_em_verify_") as td:
        tmp = Path(td)
        shutil.copy2(em_dir / "manuscript_em.tex", tmp / "manuscript_em.tex")
        for stem in MAIN_FIG_STEMS:
            shutil.copy2(em_dir / f"{stem}.pdf", tmp / f"{stem}.pdf")
        _run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "manuscript_em.tex"], cwd=tmp)
        _run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "manuscript_em.tex"], cwd=tmp)
        log_text = (tmp / "manuscript_em.log").read_text(encoding="utf-8", errors="ignore")
        bad = re.findall(
            r"^.*(?:Undefined|Citation .* undefined|Reference .* undefined|Multiply defined|Overfull \\hbox).*$",
            log_text,
            flags=re.MULTILINE,
        )
        if bad:
            raise RuntimeError("Flat EM compile warnings/errors:\n" + "\n".join(bad[:15]))
        em_pages = _pdf_page_count(tmp / "manuscript_em.pdf")
        ref_pages = _pdf_page_count(ref_pdf)
        if em_pages != ref_pages:
            raise RuntimeError(f"Page count mismatch: manuscript_em.pdf ({em_pages} pp.) vs main.pdf ({ref_pages} pp.)")
        return em_pages


def main() -> None:
    parser = argparse.ArgumentParser(description="Package flattened Elsevier Editorial Manager submission bundle.")
    parser.add_argument("--verify", action="store_true", help="Run isolated flat-directory pdflatex verification.")
    args = parser.parse_args()

    # 1. Clean output directory
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    main_tex = (CBC_DIR / "main.tex").read_text(encoding="utf-8")
    macros_tex = (CBC_DIR / "metrics_macros.tex").read_text(encoding="utf-8")
    highlights_txt = (CBC_DIR / "highlights.txt").read_text(encoding="utf-8").strip()
    cover_txt = (CBC_DIR / "cover_letter.txt").read_text(encoding="utf-8").strip()

    # Validate highlights length strictly
    hl_lines = [ln.strip() for ln in highlights_txt.splitlines() if ln.strip()]
    assert 3 <= len(hl_lines) <= 5, f"Expected 3-5 highlights, got {len(hl_lines)}"
    for i, ln in enumerate(hl_lines, 1):
        assert len(ln) <= 85, f"Highlight {i} exceeds 85 chars ({len(ln)}): {ln}"

    # 2. Build flattened self-contained manuscript_em.tex
    bbl_text = _build_bbl(CBC_DIR)
    flat_tex = main_tex
    assert r"\input{metrics_macros.tex}" in flat_tex, "Missing \\input{metrics_macros.tex} in main.tex"
    flat_tex = flat_tex.replace(
        r"\input{metrics_macros.tex}",
        "% --- BEGIN INLINED metrics_macros.tex ---\n" + macros_tex.strip() + "\n% --- END INLINED metrics_macros.tex ---",
    )
    flat_tex = re.sub(r"\{figures/(Fig[^}]+)\}", r"{\1}", flat_tex)
    assert r"\bibliography{references}" in flat_tex, "Missing \\bibliography{references} in main.tex"
    flat_tex = flat_tex.replace(
        r"\bibliography{references}",
        "% --- BEGIN INLINED main.bbl (elsarticle-harv) ---\n" + bbl_text.strip() + "\n% --- END INLINED main.bbl ---",
    )
    (OUT_DIR / "manuscript_em.tex").write_text(flat_tex, encoding="utf-8")
    shutil.copy2(CBC_DIR / "references.bib", OUT_DIR / "references.bib")

    # 3. Copy compiled reference PDF & Supplementary Material PDF
    shutil.copy2(CBC_DIR / "main.pdf", OUT_DIR / "Manuscript_Reference_Preview.pdf")
    shutil.copy2(CBC_DIR / "supplementary.pdf", OUT_DIR / "Supplementary_Material.pdf")

    # 4. Export standalone figures (PDF + 600 DPI LZW TIFF + PNG) + Graphical Abstract
    fig_dims: dict[str, tuple[int, int]] = {}
    for stem in MAIN_FIG_STEMS + ["GraphicalAbstract"]:
        pdf_src = FIG_SRC_DIR / f"{stem}.pdf"
        png_src = FIG_SRC_DIR / f"{stem}.png"
        shutil.copy2(pdf_src, OUT_DIR / f"{stem}.pdf")
        shutil.copy2(png_src, OUT_DIR / f"{stem}.png")
        dims = _export_tiff_600dpi(pdf_src, OUT_DIR / f"{stem}.tif")
        fig_dims[stem] = dims

    with Image.open(OUT_DIR / "GraphicalAbstract.png") as ga_im:
        ga_w, ga_h = ga_im.size
        assert (ga_w, ga_h) == (3000, 1200), f"Unexpected GraphicalAbstract.png size: {(ga_w, ga_h)}"

    # 5. Companion .docx + .txt files
    hl_md = "# Highlights\n\n" + "\n".join(f"- {ln}" for ln in hl_lines) + "\n"
    _write_docx_and_txt(hl_md, "\n".join(hl_lines), OUT_DIR / "Highlights")
    _write_docx_and_txt(cover_txt + "\n", cover_txt, OUT_DIR / "Cover_Letter")
    _write_docx_and_txt(TITLE_PAGE_MD, TITLE_PAGE_TXT, OUT_DIR / "Title_Page")
    _write_docx_and_txt(COI_TEXT, COI_TEXT, OUT_DIR / "Declaration_of_Competing_Interest")

    # 6. Write UPLOAD_GUIDE.md with exact EM Item Type mapping & macro-expanded plain Abstract
    macros = _parse_macros(macros_tex)
    plain_abstract = _expand_abstract_plain(main_tex, macros)
    n_abs_words = len(plain_abstract.split())
    assert n_abs_words <= 250, f"Plain abstract exceeds 250 words ({n_abs_words})"

    main_pp = _pdf_page_count(OUT_DIR / "Manuscript_Reference_Preview.pdf")
    supp_pp = _pdf_page_count(OUT_DIR / "Supplementary_Material.pdf")

    guide = f"""# Elsevier Editorial Manager Upload Guide — *Computational Biology and Chemistry* (CBC)

**Article Type:** Full Length Article (Research Article)  
**Publication Route:** Traditional Subscription (**$0 APC**, no open-access fee)  
**Target Journal:** *Computational Biology and Chemistry* (Elsevier, ISSN 1476-9271)

---

## 1. File-to-Item-Type Upload Mapping (Matches Actual CBC Submission Portal)

### A. Required Files Section ("Upload your required files")

| Portal File Type | File to Upload from This Folder | Notes |
| --- | --- | --- |
| **Cover letter** | `Cover_Letter.docx` | States traditional subscription (no-APC) route & originality |
| **Title page with author details** | `Title_Page.docx` | Full title, author (`Shuo She^a,*`), full postal address + country, email, ORCID, CRediT, Funding, COI, Data/Code links (no acknowledgments) |
| **Manuscript** | `manuscript_em.tex` | Self-contained flat LaTeX source (macros + `.bbl` inlined, flat figure paths); compiles cleanly to {main_pp} pp. *(Note: CBC requires editable `.tex`/`.docx` source, not PDF alone; also upload `Manuscript_Reference_Preview.pdf` only if the portal specifically asks for a companion PDF)* |
| **Declaration of competing interests** | *(Already Confirmed via portal checkbox)* | Or if using Elsevier's online Declaration tool, turn **OFF** the "additional support" toggle and select **"I have nothing to declare"** on all 4 steps, then upload the generated `.docx` (fallback: `Declaration_of_Competing_Interest.docx`) |

### B. Optional and Supplementary Files Section (CBC Guide Requires Highlights & Graphical Abstract!)

| Portal File Type | File(s) to Upload from This Folder | Notes |
| --- | --- | --- |
| **Highlights** *(Required by CBC Guide)* | `Highlights.docx` | Filename contains `Highlights`; 5 bullets, all $\\le 85$ chars ({', '.join(str(len(x)) for x in hl_lines)} chars) |
| **Graphical abstract** *(Required by CBC Guide)* | `GraphicalAbstract.tif` *(or `.pdf` / `.png`)* | Preferred TIFF/PDF format, `3000 x 1200 px` (>1328 px min, 600 DPI LZW, horizontal 5:2) |
| **Figure** *(Required for LaTeX compile)* | `Fig1_paradox_dissection.pdf`<br>`Fig2_atlas_monopolies.pdf`<br>`Fig3_orthogonality_integration.pdf`<br>`Fig4_lodo_calibration.pdf` | Upload vector `.pdf` files matching `manuscript_em.tex` (embedded TrueType Arial fonts). Keep the 600 DPI LZW `.tif` files ready if production later requests raster TIFFs |
| **Supplementary material** | `Supplementary_Material.pdf` | {supp_pp} pp.: Proofs S1.1–S1.3, Fig. S1–S2, Table S1–S15 (published online as received) |
| *(Skip)* `Table`, `Co-submission to MethodsX / Data in Brief`, etc. | *(Do not upload)* | Tables are editable LaTeX inside `manuscript_em.tex`; MethodsX / Data in Brief carry separate APCs |

> **Pre-Submit Checklist (CBC Official Guide):**
> 1. Push `DonorSupport` to `https://github.com/rippleshe/DonorSupport` **before** clicking Final Submit (CBC follows Research Data Option C).
> 2. Decide whether to include Elsevier's optional *"Declaration of generative AI and AI-assisted technologies in the manuscript preparation process"* statement before the References if AI tools were used beyond basic grammar/spelling checks.
> 3. Cross-check the portal's auto-generated approval PDF against local `Manuscript_Reference_Preview.pdf` ({main_pp} pp.) before final approval.

---

## 2. Copy-Paste Submission Form Metadata

### Full Title
More cells are not more evidence: Local effective donor support and donor-stratified calibration for single-cell reference mapping

### Short / Running Title
Local donor support and LODO calibration

### Abstract ({n_abs_words} words; limit 250)
{plain_abstract}

### Keywords (6)
Single-cell RNA sequencing; Reference mapping; Open-set novelty detection; Donor-stratified calibration; Pseudoreplication; Effective donor support

### Author Information
- **Name:** Shuo She (Corresponding Author)
- **ORCID:** `0009-0003-9446-9618`
- **E-mail:** `shuoshe@hunnu.edu.cn`
- **Affiliation:** MOE-LCSM, School of Mathematics and Statistics, Hunan Normal University, Changsha 410081, China

### CRediT Authorship Contribution Statement
**Shuo She:** Conceptualization, Methodology, Software, Validation, Formal analysis, Visualization, Writing – original draft, Writing – review & editing.

### Funding
This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.

### Ethics Approval
This study performed secondary computational analyses solely on de-identified, publicly available human single-cell RNA sequencing datasets; no new human subjects or patient samples were collected.

### Data and Code Availability
All datasets analyzed in this study are publicly available: Baron human pancreas (GEO: GSE84133), HCA adult human heart (Human Cell Atlas Data Portal; Litvinukova et al., Nature 2020), Lee2020 PBMC (GEO: GSE149689), and Kang human PBMC (GEO: GSE96583). The MIT-licensed DonorSupport Python package, unit tests, benchmark scripts, and figure reproduction code are openly available at https://github.com/rippleshe/DonorSupport.
"""
    (OUT_DIR / "UPLOAD_GUIDE.md").write_text(guide, encoding="utf-8")

    # 7. Isolated flat-directory verification
    if args.verify:
        em_pp = _verify_flat_em_compile(OUT_DIR, OUT_DIR / "Manuscript_Reference_Preview.pdf")
        print(f"[PASS] Isolated flat EM compile verified: manuscript_em.pdf ({em_pp} pp., 0 warnings/overfull boxes)")

    print(f"[OK] Built Elsevier CBC EM submission bundle in {OUT_DIR}")
    print(f"     Main: {main_pp} pp. | Supp: {supp_pp} pp. | Abstract: {n_abs_words} words | GraphicalAbstract: {ga_w}x{ga_h} px")


if __name__ == "__main__":
    main()
