"""
build_btech_project_report.py
-----------------------------
Generates the First Draft of the B.Tech CSE (Sem VII) Project Report for
LawLens (SoAI-191) strictly following the 38-page Galgotias University
School of Artificial Intelligence (SoAI) Project Report Format:
  - A4 (210 x 297 mm)
  - Margins: Left 3.5 cm, Top 3.5 cm, Right 2.0 cm, Bottom 2.0 cm
  - Font: Times New Roman 12 pt body (1.5 line spacing), 18 pt bold UPPERCASE
    chapter headings, 14 pt bold Title-Case second headings, 12 pt bold subheadings
  - Preliminary section (Roman numerals i..x; page i number suppressed):
      i    Title Page (with outer frame border)
      ii   Candidate's Declaration
      iii  Certificate
      iv   Acknowledgement
      v    Abstract (fully-justified italicized 12 pt, <= 250 words, no figures/tables/refs)
      vi   Table of Contents (auto-updating Word TOC field + structured outline)
      vii  List of Tables
      viii List of Figures
      ix   List of Symbols
      x    List of Abbreviations
  - Main body (Arabic numerals 1..N, top-right / footer):
      CHAPTER 1  INTRODUCTION
      CHAPTER 2  LITERATURE SURVEY AND SOFTWARE REQUIREMENT SPECIFICATION
      CHAPTER 3  SYSTEM DESIGN AND METHODOLOGY
      CHAPTER 4  IMPLEMENTATION AND RESULTS
      CHAPTER 5  CONCLUSION
      APPENDIX A VERIFICATION AND REPRODUCIBILITY ARTIFACTS
      REFERENCES
"""

from __future__ import annotations

from pathlib import Path
import docx
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
FIG_DIR = ROOT / "report_figures"
VSCODE_IMG = ROOT / "vscode_verified_metrics.png"
OUT_DOCX = ROOT / "LawLens_SoAI191_BTech_Project_Report.docx"
GURP_DOCX = REPO_ROOT / "GURP" / "LawLens_SoAI191_BTech_Project_Report.docx"

FONT_NAME = "Times New Roman"


def set_run_font(run, size=12, bold=False, italic=False, color=None):
    run.font.name = FONT_NAME
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), FONT_NAME)
    rFonts.set(qn("w:hAnsi"), FONT_NAME)
    rFonts.set(qn("w:cs"), FONT_NAME)
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = color


def add_para(doc, text="", align=WD_ALIGN_PARAGRAPH.JUSTIFY, size=12, bold=False, italic=False,
             space_before=0, space_after=6, line_spacing=1.5, color=None):
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.line_spacing = line_spacing
    if text:
        r = p.add_run(text)
        set_run_font(r, size=size, bold=bold, italic=italic, color=color)
    return p


def add_mixed_para(doc, parts, align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_before=0, space_after=6, line_spacing=1.5):
    """parts: list of (text, bold, italic)"""
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.line_spacing = line_spacing
    for txt, b, it in parts:
        r = p.add_run(txt)
        set_run_font(r, size=12, bold=b, italic=it)
    return p


def add_bullet(doc, lead_bold, rest_text):
    p = doc.add_paragraph(style="List Bullet")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf = p.paragraph_format
    pf.space_before = Pt(0)
    pf.space_after = Pt(4)
    pf.line_spacing = 1.5
    if lead_bold:
        r1 = p.add_run(lead_bold)
        set_run_font(r1, size=12, bold=True)
    r2 = p.add_run(rest_text)
    set_run_font(r2, size=12, bold=False)
    return p


def add_chapter_heading(doc, ch_num: int, title_upper: str):
    doc.add_page_break()
    p1 = add_para(doc, f"CHAPTER {ch_num}", align=WD_ALIGN_PARAGRAPH.CENTER, size=18, bold=True, space_before=6, space_after=6, line_spacing=1.15)
    p2 = add_para(doc, title_upper.upper(), align=WD_ALIGN_PARAGRAPH.CENTER, size=18, bold=True, space_before=0, space_after=18, line_spacing=1.15)
    return p1, p2


def add_h2(doc, text: str):
    return add_para(doc, text, align=WD_ALIGN_PARAGRAPH.LEFT, size=14, bold=True, space_before=14, space_after=6, line_spacing=1.15)


def add_h3(doc, text: str):
    return add_para(doc, text, align=WD_ALIGN_PARAGRAPH.LEFT, size=12, bold=True, space_before=10, space_after=4, line_spacing=1.15)


def add_prelim_heading(doc, text: str):
    return add_para(doc, text.upper(), align=WD_ALIGN_PARAGRAPH.CENTER, size=16, bold=True, space_before=6, space_after=14, line_spacing=1.15)


def set_page_number_format(section, fmt: str = "decimal", start: int | None = None, different_first: bool = False):
    sectPr = section._sectPr
    pgNumType = sectPr.find(qn("w:pgNumType"))
    if pgNumType is None:
        pgNumType = OxmlElement("w:pgNumType")
        sectPr.append(pgNumType)
    pgNumType.set(qn("w:fmt"), fmt)
    if start is not None:
        pgNumType.set(qn("w:start"), str(start))
    section.different_first_page_header_footer = different_first


def add_page_number_to_run(run):
    fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w"))
    fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)


def apply_a4_margins(section):
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.left_margin = Cm(3.5)
    section.right_margin = Cm(2.0)
    section.top_margin = Cm(3.5)
    section.bottom_margin = Cm(2.0)


def add_table_styled(doc, caption: str, headers: list[str], rows: list[list[str]], col_widths_cm: list[float] | None = None):
    add_para(doc, caption, align=WD_ALIGN_PARAGRAPH.CENTER, size=11, bold=True, space_before=8, space_after=4, line_spacing=1.15)
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.style = "Table Grid"

    # Header row
    hdr_cells = tbl.rows[0].cells
    for j, h in enumerate(headers):
        hdr_cells[j].text = ""
        p = hdr_cells[j].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.line_spacing = 1.05
        r = p.add_run(h)
        set_run_font(r, size=10.5, bold=True)
        shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="E2E8F0"/>')
        hdr_cells[j]._tc.get_or_add_tcPr().append(shading)
        hdr_cells[j].vertical_alignment = WD_ALIGN_VERTICAL.CENTER

    for i, row in enumerate(rows):
        cells = tbl.rows[i + 1].cells
        for j, val in enumerate(row):
            cells[j].text = ""
            p = cells[j].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.line_spacing = 1.05
            r = p.add_run(str(val))
            set_run_font(r, size=10, bold=False)
            cells[j].vertical_alignment = WD_ALIGN_VERTICAL.CENTER

    if col_widths_cm:
        for row in tbl.rows:
            for j, w in enumerate(col_widths_cm):
                row.cells[j].width = Cm(w)

    add_para(doc, "", space_before=0, space_after=4, line_spacing=1.0)
    return tbl


def add_figure_styled(doc, img_path: Path, caption: str, width_inches: float = 5.6):
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(8)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.add_run().add_picture(str(img_path), width=Inches(width_inches))
    add_para(doc, caption, align=WD_ALIGN_PARAGRAPH.CENTER, size=11, bold=True, space_before=0, space_after=10, line_spacing=1.15)


def add_title_page_border(section):
    sectPr = section._sectPr
    pgBorders = parse_xml(
        f'<w:pgBorders {nsdecls("w")} w:offsetFrom="page">'
        f'<w:top w:val="single" w:sz="12" w:space="24" w:color="1E293B"/>'
        f'<w:left w:val="single" w:sz="12" w:space="24" w:color="1E293B"/>'
        f'<w:bottom w:val="single" w:sz="12" w:space="24" w:color="1E293B"/>'
        f'<w:right w:val="single" w:sz="12" w:space="24" w:color="1E293B"/>'
        f'</w:pgBorders>'
    )
    sectPr.append(pgBorders)


def build_report():
    doc = docx.Document()

    # Configure default Normal style
    normal = doc.styles["Normal"]
    normal.font.name = FONT_NAME
    normal.font.size = Pt(12)

    # =========================================================================
    # SECTION 1: PRELIMINARY PAGES (Roman numerals i..x; page i hidden)
    # =========================================================================
    sec0 = doc.sections[0]
    apply_a4_margins(sec0)
    set_page_number_format(sec0, fmt="lowerRoman", start=1, different_first=True)
    add_title_page_border(sec0)

    # Footer for preliminary pages (ii, iii, ...) — first page (Title) has blank footer
    ftr0 = sec0.footer
    fp0 = ftr0.paragraphs[0]
    fp0.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fr0 = fp0.add_run()
    set_run_font(fr0, size=11)
    add_page_number_to_run(fr0)

    # --- PAGE i: TITLE PAGE ---
    add_para(doc, "A Project Report", align=WD_ALIGN_PARAGRAPH.CENTER, size=14, bold=True, space_after=6, line_spacing=1.15)
    add_para(doc, "On", align=WD_ALIGN_PARAGRAPH.CENTER, size=12, bold=True, space_after=6, line_spacing=1.15)
    add_para(
        doc,
        "LawLens: Calibrated Legal Judgment Prediction, Decision-Leakage Auditing, and Source-Grounded PDF Verification Built on NyayaRAG",
        align=WD_ALIGN_PARAGRAPH.CENTER,
        size=15,
        bold=True,
        space_after=12,
        line_spacing=1.22,
    )
    add_para(doc, "Submitted in fulfillment of the", align=WD_ALIGN_PARAGRAPH.CENTER, size=11, bold=True, italic=True, space_after=2, line_spacing=1.15)
    add_para(doc, "requirement for the award of the degree of", align=WD_ALIGN_PARAGRAPH.CENTER, size=11, bold=True, italic=True, space_after=8, line_spacing=1.15)
    add_para(doc, "BACHELOR OF TECHNOLOGY", align=WD_ALIGN_PARAGRAPH.CENTER, size=14, bold=True, space_after=6, line_spacing=1.15)
    logo1 = FIG_DIR / "gu_template_image1.jpeg"
    if logo1.exists():
        p_logo = doc.add_paragraph()
        p_logo.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_logo.paragraph_format.space_before = Pt(4)
        p_logo.paragraph_format.space_after = Pt(6)
        p_logo.add_run().add_picture(str(logo1), width=Inches(3.4))
    else:
        add_para(doc, "GALGOTIAS UNIVERSITY", align=WD_ALIGN_PARAGRAPH.CENTER, size=16, bold=True, color=RGBColor(0x99, 0x1B, 0x1B), space_after=2, line_spacing=1.15)
        add_para(doc, "(Established under Galgotias University Uttar Pradesh Act No. 14 of 2011)", align=WD_ALIGN_PARAGRAPH.CENTER, size=9, italic=True, space_after=8, line_spacing=1.15)
    add_para(doc, "DEGREE", align=WD_ALIGN_PARAGRAPH.CENTER, size=13, bold=False, space_after=4, line_spacing=1.15)
    add_para(doc, "Session 2026-27", align=WD_ALIGN_PARAGRAPH.CENTER, size=12, space_after=2, line_spacing=1.15)
    add_para(doc, "in", align=WD_ALIGN_PARAGRAPH.CENTER, size=12, space_after=2, line_spacing=1.15)
    add_para(doc, "School of Artificial Intelligence", align=WD_ALIGN_PARAGRAPH.CENTER, size=14, bold=True, space_after=10, line_spacing=1.15)

    add_para(doc, "By", align=WD_ALIGN_PARAGRAPH.CENTER, size=12, space_after=4, line_spacing=1.15)
    add_para(doc, "MANAS DUBEY (23SCSE1410020 / 23131410121)", align=WD_ALIGN_PARAGRAPH.CENTER, size=12, bold=True, space_after=2, line_spacing=1.15)
    add_para(doc, "RITWICK SRIVASTAVA (23SCSE1410027 / 23131410171)", align=WD_ALIGN_PARAGRAPH.CENTER, size=12, bold=True, space_after=12, line_spacing=1.15)

    add_para(doc, "Under the guidance of", align=WD_ALIGN_PARAGRAPH.CENTER, size=16, space_after=4, line_spacing=1.15)
    add_para(doc, "Mr. Dinesh Tiwari (GUSCSE202640031)", align=WD_ALIGN_PARAGRAPH.CENTER, size=14, bold=True, space_after=14, line_spacing=1.15)

    add_para(doc, "SCHOOL OF ARTIFICIAL INTELLIGENCE", align=WD_ALIGN_PARAGRAPH.CENTER, size=12, bold=True, space_after=2, line_spacing=1.15)
    add_para(doc, "GALGOTIAS UNIVERSITY, GREATER NOIDA", align=WD_ALIGN_PARAGRAPH.CENTER, size=12, bold=True, space_after=2, line_spacing=1.15)
    add_para(doc, "INDIA", align=WD_ALIGN_PARAGRAPH.CENTER, size=12, bold=True, space_after=6, line_spacing=1.15)
    add_para(doc, "December, 2026", align=WD_ALIGN_PARAGRAPH.CENTER, size=12, bold=True, space_after=0, line_spacing=1.15)

    # New section without page border for remaining preliminary pages (ii..x)
    sec1 = doc.add_section(docx.enum.section.WD_SECTION.NEW_PAGE)
    apply_a4_margins(sec1)
    set_page_number_format(sec1, fmt="lowerRoman", start=2, different_first=False)
    ftr1 = sec1.footer
    ftr1.is_linked_to_previous = False
    fp1 = ftr1.paragraphs[0]
    fp1.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fr1 = fp1.add_run()
    set_run_font(fr1, size=11)
    add_page_number_to_run(fr1)

    # --- PAGE ii: CANDIDATE'S DECLARATION ---
    logo2 = FIG_DIR / "gu_template_image2.png"
    if logo2.exists():
        hdr_tbl = doc.add_table(rows=1, cols=2)
        hdr_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        c0, c1 = hdr_tbl.rows[0].cells
        c0.width = Cm(3.0)
        c1.width = Cm(12.2)
        p0 = c0.paragraphs[0]
        p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p0.add_run().add_picture(str(logo2), width=Inches(0.95))
        p1 = c1.paragraphs[0]
        p1.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r1 = p1.add_run("SCHOOL OF ARTIFICIAL INTELLIGENCE\nGALGOTIAS UNIVERSITY, GREATER NOIDA")
        set_run_font(r1, size=14, bold=True)
        c0.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        c1.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        add_para(doc, "", space_after=6, line_spacing=1.0)
    else:
        add_para(doc, "SCHOOL OF ARTIFICIAL INTELLIGENCE", align=WD_ALIGN_PARAGRAPH.CENTER, size=14, bold=True, space_after=2, line_spacing=1.15)
        add_para(doc, "GALGOTIAS UNIVERSITY, GREATER NOIDA", align=WD_ALIGN_PARAGRAPH.CENTER, size=14, bold=True, space_after=16, line_spacing=1.15)
    add_prelim_heading(doc, "CANDIDATE'S DECLARATION")

    add_mixed_para(
        doc,
        [
            ("We hereby certify that the work which is being presented in the project, entitled ", False, False),
            ("“LawLens: Calibrated Legal Judgment Prediction, Decision-Leakage Auditing, and Source-Grounded PDF Verification Built on NyayaRAG”", True, False),
            (" (Project ID: ", False, False),
            ("SoAI-191", True, False),
            (") in partial fulfillment of the requirements for the award of the ", False, False),
            ("B. Tech. (Computer Science and Engineering)", False, False),
            (" submitted in the School of Artificial Intelligence of Galgotias University, Greater Noida, is an original work carried out during the period of ", False, False),
            ("Odd Semester 2026–2027", True, False),
            (", under the supervision of ", False, False),
            ("Mr. Dinesh Tiwari", True, False),
            (", School of Artificial Intelligence, Galgotias University, Greater Noida.", False, False),
        ],
        space_after=12,
    )
    add_para(doc, "The matter presented in the thesis/project/dissertation has not been submitted by us for the award of any other degree of this or any other places.", space_after=24)
    add_para(doc, "Manas Dubey (23SCSE1410020)", align=WD_ALIGN_PARAGRAPH.RIGHT, bold=True, space_after=2)
    add_para(doc, "Ritwick Srivastava (23SCSE1410027)", align=WD_ALIGN_PARAGRAPH.RIGHT, bold=True, space_after=24)

    add_para(doc, "This is to certify that the above statement made by the candidates is correct to the best of my knowledge.", space_after=28)
    add_para(doc, "Mr. Dinesh Tiwari", align=WD_ALIGN_PARAGRAPH.RIGHT, bold=True, space_after=2)
    add_para(doc, "Project Guide (GUSCSE202640031)", align=WD_ALIGN_PARAGRAPH.RIGHT, space_after=2)
    add_para(doc, "School of Artificial Intelligence", align=WD_ALIGN_PARAGRAPH.RIGHT, space_after=0)

    # --- PAGE iii: CERTIFICATE ---
    doc.add_page_break()
    add_prelim_heading(doc, "CERTIFICATE")
    add_mixed_para(
        doc,
        [
            ("This is to certify that Project Report entitled ", False, False),
            ("“LawLens: Calibrated Legal Judgment Prediction, Decision-Leakage Auditing, and Source-Grounded PDF Verification Built on NyayaRAG”", True, False),
            (" which is submitted by ", False, False),
            ("Manas Dubey (23SCSE1410020) and Ritwick Srivastava (23SCSE1410027)", True, False),
            (" in partial fulfillment of the requirement for the award of degree B. Tech. in School of Artificial Intelligence, Galgotias University, Greater Noida, India. It is a record of the candidates' own work carried out by them under my supervision. The matter embodied in this project report is original and has not been submitted for the award of any other degree.", False, False),
        ],
        space_after=48,
    )
    sig_tbl = doc.add_table(rows=2, cols=2)
    sig_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    sig_texts = [
        ("Signature of Examiner(s)", "Signature of Supervisor(s)\n(Mr. Dinesh Tiwari)"),
        ("External Examiner", "Signature of Program Chair"),
    ]
    for r_i in range(2):
        for c_i in range(2):
            c = sig_tbl.rows[r_i].cells[c_i]
            p = c.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(28)
            p.paragraph_format.space_after = Pt(12)
            r = p.add_run(sig_texts[r_i][c_i])
            set_run_font(r, size=12, bold=True)
    add_para(doc, "\nDate: December, 2026", align=WD_ALIGN_PARAGRAPH.LEFT, space_before=24, space_after=4)
    add_para(doc, "Place: Greater Noida", align=WD_ALIGN_PARAGRAPH.LEFT, space_after=0)

    # --- PAGE iv: ACKNOWLEDGEMENT ---
    doc.add_page_break()
    add_prelim_heading(doc, "ACKNOWLEDGEMENT")
    add_para(
        doc,
        "It gives us a great sense of pleasure to present the report of the B. Tech Project undertaken during B. Tech Final Year. We owe special debt of gratitude to Mr. Dinesh Tiwari (GUSCSE202640031), School of Artificial Intelligence, Galgotias University, Greater Noida, India for his constant support and guidance throughout the course of our work. His sincerity, thoroughness and perseverance have been a constant source of inspiration for us. It is only his cognizant efforts that our endeavors have seen light of the day.",
        space_after=10,
    )
    add_para(
        doc,
        "We also take the opportunity to acknowledge the contribution of the Dean, School of Artificial Intelligence, and Project Coordinator Dr. Manu Singh, Galgotias University, Greater Noida, India for their full support and guidance during the development of the project.",
        space_after=10,
    )
    add_para(
        doc,
        "We also do not like to miss the opportunity to acknowledge the contribution of all faculty members of the department for their kind assistance and cooperation during the development of our project. Last but not the least, we acknowledge our friends and families for their support in the completion of the project.",
        space_after=24,
    )
    add_para(doc, "Signatures:", bold=True, space_after=6)
    add_para(doc, "Name: Manas Dubey  |  Roll No.: 23SCSE1410020 (23131410121)", space_after=4)
    add_para(doc, "Name: Ritwick Srivastava  |  Roll No.: 23SCSE1410027 (23131410171)", space_after=4)
    add_para(doc, "Date: December, 2026", space_after=0)

    # --- PAGE v: ABSTRACT (strictly <= 250 words, fully-justified italicized 12 pt, no figures/tables/refs) ---
    doc.add_page_break()
    add_prelim_heading(doc, "ABSTRACT")
    abstract_text = (
        "Legal judgment prediction (LJP) measures forecasting only when inputs exclude the verdict, while legal AI "
        "assistants must prevent hallucinations via source grounding. Using NyayaRAG as base paper, LawLens (SoAI-191; "
        "UN SDG 16) audits 4,962 Supreme Court of India cases (4,770 binary), comparing float64 linear probes, OOF Platt "
        "calibration, and multi-seed/1,536-token InLegalBERT against repaired 4-bit Llama-3.1-8B-Instruct (E10) plus a "
        "300-case fp16 control, alongside a grounded PDF review prototype. Our audit uncovers five script bugs, 19.69% "
        "malformed headers (fp16 cuts corruption from 30.33% to 6.67%; recovered 68.00% vs. 64.67%, p = 0.143), "
        "label-space incompatibility in five of six Table 3 rows, and verdict leakage in 85.7% of summaries (21.7% of "
        "facts). In 5-fold CV, supervised models reach 73.71% (B1 vs. 65.28% E10, p = 3.32e-24), 77.48% +/- 0.34% "
        "(3-seed InLegalBERT), 78.20% (1,536t InLegalBERT), and 75.62% (Ruling+Conclusion-only, 97 words). M3 masking "
        "collapses all four families by 10.75-20.93 pp (1,536t M3: 57.74%; facts: 57.15%; M3-LC +0.19 pp, p = 0.397). "
        "Under strict >= 2013 chronological testing (n = 559, 65.12% Accepted), leaked summaries stay high (1,536t "
        "InLegalBERT 81.75%, AUROC 0.870), whereas pre-ruling facts collapse to near-chance across both linear (C0 "
        "49.73%, p = 0.0407) and neural InLegalBERT (512t/1,536t BalAcc 51.23%/52.29%, AUROC 0.519/0.512). Across 10 "
        "multi-page SCI PDFs (51 pages, 50 queries), LawLens reaches 100.0% Hit@5 via dense MiniLM, 93.33% pure-Groq "
        "(96.67% E2E) groundedness, and 100.0% two-stage refusal, while LeakAudit-LJP audits 21,390 cases across six corpora."
    )
    add_para(doc, abstract_text, align=WD_ALIGN_PARAGRAPH.JUSTIFY, size=12, bold=False, italic=True, space_after=8, line_spacing=1.5)

    # --- PAGE vi: TABLE OF CONTENTS ---
    doc.add_page_break()
    add_prelim_heading(doc, "TABLE OF CONTENTS")
    toc_rows = [
        ("CANDIDATE'S DECLARATION", "ii"),
        ("CERTIFICATE", "iii"),
        ("ACKNOWLEDGEMENT", "iv"),
        ("ABSTRACT", "v"),
        ("TABLE OF CONTENTS", "vi"),
        ("LIST OF TABLES", "vii"),
        ("LIST OF FIGURES", "viii"),
        ("LIST OF SYMBOLS", "ix"),
        ("LIST OF ABBREVIATIONS", "x"),
        ("CHAPTER 1: INTRODUCTION", "1"),
        ("   1.1 Problem Introduction (Motivation, Objectives, Scope)", "1"),
        ("   1.2 Related Previous Work", "3"),
        ("   1.3 Organization of the Report", "4"),
        ("CHAPTER 2: LITERATURE SURVEY AND SOFTWARE REQUIREMENT SPECIFICATION", "5"),
        ("   2.1 Literature Survey and Summary", "5"),
        ("   2.2 Product Perspective and System Interfaces", "8"),
        ("   2.3 Product Functions and User Characteristics", "10"),
        ("   2.4 Constraints, Assumptions, and Dependencies", "11"),
        ("   2.5 Use Case Model and Scenarios", "12"),
        ("   2.6 Sequence Diagram", "14"),
        ("CHAPTER 3: SYSTEM DESIGN AND METHODOLOGY", "15"),
        ("   3.1 System Architecture (3-Tier Web and Dual-Track ML)", "15"),
        ("   3.2 Class Diagram and Data Flow Diagram (DFD)", "16"),
        ("   3.3 Activity Flow and Data Schema", "17"),
        ("   3.4 Core Algorithms and Mathematical Formulation", "18"),
        ("CHAPTER 4: IMPLEMENTATION AND RESULTS", "21"),
        ("   4.1 Software and Hardware Requirements", "21"),
        ("   4.2 Assumptions, Dependencies, and Constraints", "22"),
        ("   4.3 Implementation Details, Test Cases, and Results", "23"),
        ("CHAPTER 5: CONCLUSION", "29"),
        ("   5.1 Performance Evaluation", "29"),
        ("   5.2 Comparison with Existing State-of-the-Art Technologies", "30"),
        ("   5.3 Future Directions", "31"),
        ("APPENDIX A: VERIFICATION AND REPRODUCIBILITY ARTIFACTS", "32"),
        ("REFERENCES", "33"),
    ]
    add_table_styled(doc, "", ["Section", "Page"], toc_rows, col_widths_cm=[13.0, 2.2])

    # --- PAGE vii: LIST OF TABLES ---
    doc.add_page_break()
    add_prelim_heading(doc, "LIST OF TABLES")
    lot_rows = [
        ("Table 2.1", "Comparative Summary of Literature Survey Studies", "Ch. 2"),
        ("Table 2.2", "Use Case Scenario UC-01: Source-Grounded Legal PDF QA", "Ch. 2"),
        ("Table 2.3", "Use Case Scenario UC-02: Automated Benchmark Leakage Audit", "Ch. 2"),
        ("Table 4.1", "Software and Hardware Requirements", "Ch. 4"),
        ("Table 4.2", "System Verification and Functional Test Cases", "Ch. 4"),
        ("Table 4.3", "LawLens Web Application 12-Question Grounded QA Evaluation", "Ch. 4"),
        ("Table 4.4", "Leaked vs. M3-Masked vs. Pre-Ruling LJP Discrimination (n = 4,770)", "Ch. 4"),
        ("Table 4.5", "Multi-Benchmark Decision Leakage Index Census (21,390 Cases)", "Ch. 4"),
        ("Table 4.6", "Leakage-Invariant Consistency Training and Summary Repair Results", "Ch. 4"),
        ("Table A.1", "Reproducibility Mapping of Scripts to Verified Output Artifacts", "App. A"),
    ]
    add_table_styled(doc, "", ["Table No.", "Table Title", "Location"], lot_rows, col_widths_cm=[2.8, 10.2, 2.2])

    # --- PAGE viii: LIST OF FIGURES ---
    doc.add_page_break()
    add_prelim_heading(doc, "LIST OF FIGURES")
    lof_rows = [
        ("Figure 2.1", "LawLens Use Case Model and Grounded QA Request Sequence", "Ch. 2"),
        ("Figure 3.1", "LawLens 3-Tier Web and Dual-Track Machine Learning Architecture", "Ch. 3"),
        ("Figure 3.2", "Level-1 Data Flow Diagram and Core Module Class Diagram", "Ch. 3"),
        ("Figure 4.1", "Actual VS Code Implementation and Live Recomputed Metrics Verification (n = 4,770)", "Ch. 4"),
        ("Figure 4.2", "Accuracy Collapse Across Four Model Families Under M3 Masking (n = 4,770)", "Ch. 4"),
        ("Figure 4.3", "Multi-Benchmark Decision Leakage Index (DLI) Across Six Indian LJP Corpora", "Ch. 4"),
    ]
    add_table_styled(doc, "", ["Figure No.", "Figure Title", "Location"], lof_rows, col_widths_cm=[2.8, 10.2, 2.2])

    # --- PAGE ix: LIST OF SYMBOLS ---
    doc.add_page_break()
    add_prelim_heading(doc, "LIST OF SYMBOLS")
    sym_rows = [
        ("n", "Number of evaluated legal cases or sentences"),
        ("p", "Positive class prevalence (Accepted appeals fraction)"),
        ("R0, R1", "Class-0 (Rejected) and Class-1 (Accepted) recall"),
        ("lambda", "L2 regularization coefficient in logistic calibration"),
        ("tau", "Minimum grounding similarity threshold for refusal guard"),
        ("DLI", "Composite Decision Leakage Index in [0, 1]"),
        ("C_doc", "Length-invariant document outcome-sentence density"),
        ("G_kw, G_probe", "Normalized keyword and linear-probe leakage gaps"),
        ("beta", "Symmetric KL consistency regularization weight"),
        ("SAR", "Integrated-Gradients Saliency Attribution Ratio"),
        ("kappa", "Cohen's inter-annotator agreement statistic"),
    ]
    add_table_styled(doc, "", ["Symbol", "Definition"], sym_rows, col_widths_cm=[3.5, 11.7])

    # --- PAGE x: LIST OF ABBREVIATIONS ---
    doc.add_page_break()
    add_prelim_heading(doc, "LIST OF ABBREVIATIONS")
    abbr_rows = [
        ("AI & Law", "Artificial Intelligence and Law"),
        ("API", "Application Programming Interface"),
        ("AUROC", "Area Under the Receiver Operating Characteristic Curve"),
        ("BBSE", "Black-Box Shift Estimation"),
        ("BM25", "Best Matching 25 Okapi Probabilistic Retrieval Function"),
        ("CJPE", "Court Judgment Prediction and Explanation"),
        ("CV", "Cross-Validation"),
        ("DFD", "Data Flow Diagram"),
        ("DLI", "Decision Leakage Index"),
        ("ECE", "Expected Calibration Error"),
        ("FIR", "First Information Report"),
        ("ILDC", "Indian Legal Documents Corpus"),
        ("IPC / BNS", "Indian Penal Code / Bharatiya Nyaya Sanhita"),
        ("k-NN", "k-Nearest Neighbors"),
        ("L-BFGS", "Limited-Memory Broyden-Fletcher-Goldfarb-Shanno Optimizer"),
        ("LJP", "Legal Judgment Prediction"),
        ("LLM", "Large Language Model"),
        ("M-F1", "Macro-Averaged F1 Score"),
        ("MRR", "Mean Reciprocal Rank"),
        ("OSD", "Outcome-Sentence Detector"),
        ("PDF", "Portable Document Format"),
        ("RAG", "Retrieval-Augmented Generation"),
        ("SCI", "Supreme Court of India"),
        ("SLP", "Special Leave Petition"),
        ("SRS", "Software Requirement Specification"),
        ("TF-IDF", "Term Frequency-Inverse Document Frequency"),
        ("TRL", "Technology Readiness Level"),
        ("UN SDG 16", "United Nations Sustainable Development Goal 16"),
    ]
    add_table_styled(doc, "", ["Abbreviation", "Full Form"], abbr_rows, col_widths_cm=[3.8, 11.4])

    # =========================================================================
    # SECTION 2: MAIN BODY (Arabic numerals starting at 1, top-right header)
    # =========================================================================
    sec2 = doc.add_section(docx.enum.section.WD_SECTION.NEW_PAGE)
    apply_a4_margins(sec2)
    set_page_number_format(sec2, fmt="decimal", start=1, different_first=False)
    sec2.footer.is_linked_to_previous = False
    sec2.footer.paragraphs[0].text = ""
    hdr2 = sec2.header
    hdr2.is_linked_to_previous = False
    hp2 = hdr2.paragraphs[0]
    hp2.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hr2 = hp2.add_run()
    set_run_font(hr2, size=11)
    add_page_number_to_run(hr2)

    # -------------------------------------------------------------------------
    # CHAPTER 1: INTRODUCTION
    # -------------------------------------------------------------------------
    add_para(doc, "CHAPTER 1", align=WD_ALIGN_PARAGRAPH.CENTER, size=18, bold=True, space_before=6, space_after=6, line_spacing=1.15)
    add_para(doc, "INTRODUCTION", align=WD_ALIGN_PARAGRAPH.CENTER, size=18, bold=True, space_before=0, space_after=18, line_spacing=1.15)

    add_h2(doc, "1.1 Problem Introduction")
    add_para(
        doc,
        "Access to timely, accurate legal understanding is a foundational pillar of United Nations Sustainable Development Goal 16 (Peace, Justice, and Strong Institutions). In India, appellate judgments delivered by the Supreme Court of India (SCI) and High Courts often span dozens of dense pages interweaving factual chronologies, trial-court histories, statutory citations, and judicial precedents. Two major technical challenges currently undermine artificial intelligence systems built for Indian legal documents: (1) unconstrained large language models (LLMs) frequently hallucinate unsupported citations or fabricated holdings when summarizing or answering questions over long court judgments [1], and (2) academic legal judgment prediction (LJP) benchmarks routinely conflate genuine pre-ruling outcome forecasting with post-ruling outcome identification by evaluating models on automated summaries that already contain the court's final decision [2, 3].",
    )

    add_h3(doc, "1.1.1 Motivation")
    add_para(
        doc,
        "Prior evaluations of general-purpose LLMs on legal question answering report hallucination rates between 58% and 88%, while even commercial legal retrieval-augmented generation (RAG) tools exhibit 17% to 33% unsupported claims [1]. Without verifiable page-and-paragraph anchors and strict refusal mechanisms for out-of-scope queries, legal practitioners and students cannot safely rely on AI assistants. Simultaneously, in predictive legal analytics, recent Indian benchmarks such as NyayaRAG [4] report strong accuracy using Mixtral-8x7B-Instruct summaries. However, inspecting the upstream summarization prompt reveals that the summarizer explicitly solicited 'Ruling by Present Court (Decision)' and 'Conclusion' sections, raising a critical scientific question: are neural and LLM predictors learning pre-ruling legal signals, or merely reading restated verdict sentences?",
    )

    add_h3(doc, "1.1.2 Project Objective")
    add_para(doc, "The LawLens project (SoAI-191) establishes four concrete engineering and research objectives:")
    add_bullet(doc, "Objective 1 (Source-Grounded Legal PDF QA System): ", "Design and deploy a split-screen FastAPI + PDF.js web application that segments uploaded legal PDFs by page and paragraph, indexes them with hybrid TF-IDF and BM25 retrieval, detects statutory citations and verdict cues, and generates strictly grounded answers with clickable [Page X, Para Y] references and automatic refusal when evidence falls below a similarity threshold.")
    add_bullet(doc, "Objective 2 (Reproducibility and Code Forensics): ", "Conduct a systematic audit of NyayaRAG's released single-document (n = 4,962 / 4,770 binary) and multi-document (n = 4,930) benchmarks, diagnosing script defects, tag-parsing failures, retrieval self-hits, and algebraic label-space incompatibilities.")
    add_bullet(doc, "Objective 3 (Controlled Multi-Family Leakage Quantification): ", "Measure performance inflation across four model families—zero-learning keyword rules, converged double-precision TF-IDF probes, fine-tuned InLegalBERT, and repaired 4-bit Llama-3.1-8B-Instruct—under identical sentence-masked (M3), length-controlled, and chronological splits.")
    add_bullet(doc, "Objective 4 (LeakAudit-LJP Intelligent Mitigation System): ", "Build a standalone, reusable leakage-auditing and mitigation package featuring a hybrid Outcome-Sentence Detector (OSD), the composite Decision Leakage Index (DLI), a 6-corpus census across 21,390 cases, leakage-invariant consistency training, and automated summary repair.")

    add_h3(doc, "1.1.3 Scope of the Project")
    add_para(
        doc,
        "The project covers two cleanly separated, mutually reinforcing software tracks within the LawLens workspace: (a) an interactive web application (app/) supporting local extractive QA, live Groq/Gemini LLM inference, and an automated 12-question evaluation suite; and (b) reproducible research and auditing pipelines (NyayaRAG_Reproduction/ and LeakAudit_LJP/) operating over 21,390 publicly released Supreme Court of India cases from NyayaRAG, ILDC [5], PredEx [6], and TathyaNyaya [7]. All sexual-offence case identifiers are redacted in compliance with Indian privacy law (Nipun Saxena v. Union of India, POCSO Act s. 23(2), and BNS s. 72).",
    )

    add_h2(doc, "1.2 Related Previous Work")
    add_para(
        doc,
        "Classical AI & Law research modeled legal reasoning through case-based factors and dimensions in HYPO [8] and CATO [9], linking pre-decision case facts to competing legal arguments [10]. Modern data-driven LJP scaled across US Supreme Court metadata [11], European Court of Human Rights judgments [12, 13], Swiss Federal Supreme Court rulings [14], and US class-action complaints [15]. Within Indian legal NLP, Bhattacharya et al. [16] introduced rhetorical-role sentence segmentation, Malik et al. [5] released ILDC with final paragraphs masked at corpus construction, Paul et al. [17] pre-trained InLegalBERT on 5.4M Indian legal documents, and Nigam et al. [4, 6, 7] introduced PredEx, TathyaNyaya, and NyayaRAG. Parallel validity audits by Medvedeva and McBride [3] and Watson et al. [18] warned that post-hoc judgment text and LLM summaries introduce shortcut artifacts that distort predictive accuracy.",
    )

    add_h2(doc, "1.3 Organization of the Report")
    add_para(
        doc,
        "The remainder of this report is organized as follows. Chapter 2 presents a comprehensive literature survey alongside the complete Software Requirement Specification (SRS), interfaces, use cases, and sequence diagram for LawLens. Chapter 3 details the 3-tier system architecture, Data Flow Diagram, class structure, and core retrieval, masking, and invariance algorithms. Chapter 4 documents the software/hardware environment, test cases, and empirical results across both the web application and the 21,390-case leakage audit. Chapter 5 concludes with performance comparisons against state-of-the-art systems and future research directions.",
    )

    # -------------------------------------------------------------------------
    # CHAPTER 2: LITERATURE SURVEY AND SOFTWARE REQUIREMENT SPECIFICATION
    # -------------------------------------------------------------------------
    add_chapter_heading(doc, 2, "LITERATURE SURVEY AND SOFTWARE REQUIREMENT SPECIFICATION")

    add_h2(doc, "2.1 Literature Survey and Summary")
    add_para(
        doc,
        "Legal natural language processing spans two interdependent subfields: retrieval-augmented question answering over judicial documents and outcome forecasting from case records. In legal RAG, hallucination remains the primary deployment barrier; Dahl et al. [1] demonstrated that general LLMs fabricate case citations and holdings at rates exceeding 58% when ungrounded. Effective legal QA therefore requires deterministic paragraph-level provenance, lexical-semantic hybrid retrieval (combining TF-IDF cosine similarity with Okapi BM25), and calibrated abstention thresholds.",
    )
    add_para(
        doc,
        "In legal judgment prediction, Medvedeva et al. [2, 13] distinguished true outcome forecasting from retrospective outcome identification, showing that future-case temporal evaluation reduces accuracy to 58%–68% on ECtHR judgments. Surveying 171 LJP studies, Medvedeva and McBride [3] found that only 12 (approximately 7%) used data strictly available prior to the court's decision. In the UK Employment Tribunal domain, Xie et al. [19] warned in CLC-UKET (19,090 annotated cases) that LLM summaries of judgments can leak outcomes, and Watson et al. [18] showed across 33,158 UKET claims that shortcut leakage features alone outperform human experts. In Indian LJP, ILDC [5] masked judgment endings once at dataset construction (reporting 77.78% for XLNet+BiGRU vs. 94% for human experts reading full text minus the final decision), while NyayaRAG [4] paired Mixtral-8x7B summaries with ChromaDB retrieval. Table 2.1 summarizes key surveyed works.",
    )

    lit_rows = [
        ["Dahl et al. (2024) [1]", "LLM Legal Hallucinations", "58%–88% hallucination rate", "Motivates strict grounded QA"],
        ["Medvedeva & McBride (2023) [3]", "Audit of 171 LJP Papers", "Only 12/171 use pre-decision data", "Defines forecasting vs. identification"],
        ["Malik et al. (2021) [5]", "ILDC (34.8k SCI cases)", "77.78% XLNet; 94% expert ceiling", "End-masked once at construction"],
        ["Paul et al. (2023) [17]", "InLegalBERT (5.4M docs)", "Domain-adapted Indian encoder", "Used as neural backbone in LawLens"],
        ["Nigam et al. (2024) [6]", "PredEx (Expert Pre-Ruling)", "Expert Input vs. Output rationales", "External pre-ruling contrast (n=2,801)"],
        ["Nigam et al. (2025) [4]", "NyayaRAG (56k SCI cases)", "Prompted Llama + ChromaDB RAG", "Audited target; 85.7% Ruling leakage"],
        ["Watson et al. (2026) [18]", "UKET (33,158 claims)", "Leakage features beat experts", "Negligible UKET drop vs. large SCI drop"],
    ]
    add_table_styled(doc, "TABLE 2.1: Comparative Summary of Literature Survey Studies",
                     ["Study", "Scope / Corpus", "Key Finding", "Relevance to LawLens"], lit_rows, col_widths_cm=[3.8, 3.6, 4.0, 3.8])

    add_para(
        doc,
        "Summary: Existing literature establishes that ungrounded LLMs hallucinate on legal texts and that post-hoc judicial summaries risk severe target leakage. However, no prior work combined a source-grounded legal PDF QA system with a multi-family, within-case controlled leakage audit and automated leakage-invariant repair framework across Indian Supreme Court benchmarks.",
    )

    add_h2(doc, "2.2 Product Perspective and System Interfaces")
    add_para(
        doc,
        "LawLens operates as a self-contained, dual-track software system combining a browser-accessible Web QA Application (app/) and a modular Python Leakage Audit Engine (leakaudit/). The web product exposes REST endpoints over HTTP/JSON, while the research auditor exposes a deterministic CLI (leakaudit_cli.py).",
    )
    add_h3(doc, "2.2.1 System, User, Hardware, and Software Interfaces")
    add_bullet(doc, "User Interface (UI): ", "Responsive split-screen browser interface built with HTML5, CSS3, vanilla JavaScript, and PDF.js. The left pane renders uploaded multi-page court PDFs with automatic jump-to-page highlights; the right pane displays natural-language answers with clickable [Page X, Para Y] citation pills, detected statutory tags, and residual ruling-cue warnings.")
    add_bullet(doc, "Software Interfaces: ", "FastAPI 0.115+ web backend; PyMuPDF (fitz) for page-aware PDF extraction; scikit-learn 1.7.2 and PyTorch 2.10+ for retrieval, L-BFGS calibration, and consistency training; Transformers 5.27+ for InLegalBERT and Llama-3.1-8B-Instruct; and optional Groq/Gemini REST APIs with automatic local extractive fallback.")
    add_bullet(doc, "Hardware & Memory Constraints: ", "The LawLens web server and CPU audit pipeline run smoothly on standard consumer hardware (>= 8 GB RAM, Intel i5/Ryzen 5 CPU; peak RAM during 4,770-case CLI audit is 252.8 MB). Optional LLM and InLegalBERT fine-tuning scripts target dual NVIDIA T4 GPUs (16 GB VRAM each) using 4-bit NF4 quantization.")
    add_bullet(doc, "Communications & Operations: ", "Stateless HTTP/JSON REST API (/api/upload, /api/load-sample, /api/ask, /api/health) running on localhost:8000 with offline local-extractive fallback if external LLM keys are absent or rate-limited.")

    add_h2(doc, "2.3 Product Functions and User Characteristics")
    add_para(
        doc,
        "LawLens serves two primary user personas: (1) Legal Analysts, Advocates, and Law Students who need rapid, citation-verified answers from lengthy Supreme Court judgments without risking AI hallucinations; and (2) ML Researchers and Benchmark Auditors who need to measure Decision Leakage Index (DLI), strip post-ruling verdicts, and train leakage-invariant LJP classifiers. Key functions include PDF page-paragraph segmentation, hybrid TF-IDF+BM25 search, refusal guarding, disposition-sentence masking (M3), 6-corpus DLI auditing, and automated summary repair.",
    )

    add_h2(doc, "2.4 Constraints, Assumptions, and Dependencies")
    add_para(
        doc,
        "Key operational assumptions include text-extractable (non-scanned) PDFs for PyMuPDF parsing and English-language Indian Supreme Court conventions for statutory and disposition regexes. Regulatory and ethical constraints prohibit redistributing raw third-party judgment corpora where licensing is ambiguous and mandate strict redaction of sexual-offence victim identifiers under Article 21 and POCSO s. 23(2) / BNS s. 72.",
    )

    add_h2(doc, "2.5 Use Case Model and Scenarios")
    add_para(
        doc,
        "Figure 2.1 illustrates the LawLens Use Case Model alongside the end-to-end grounded QA request sequence. Tables 2.2 and 2.3 specify the two core operational scenarios.",
    )
    add_figure_styled(doc, FIG_DIR / "fig2_usecase_sequence.png",
                      "Figure 2.1: LawLens Use Case Model (Left) and Grounded Legal QA Sequence Diagram (Right).", width_inches=5.8)

    uc1_rows = [
        ["Use Case ID / Name", "UC-01: Source-Grounded Legal PDF Question Answering"],
        ["Primary Actor", "Legal Analyst / Law Student"],
        ["Precondition", "FastAPI server running; valid text-based judgment PDF available"],
        ["Trigger", "User uploads PDF or loads built-in sample judgment and submits a question"],
        ["Basic Flow", "1. PyMuPDF parses pages & paragraphs. 2. Hybrid TF-IDF+BM25 ranks top-5 chunks. 3. Similarity >= tau passes guard. 4. LLM/local engine emits cited answer [Page X, Para Y]."],
        ["Alternate Flow", "If top retrieval score < tau (unanswerable/out-of-scope query), Refusal Guard returns explicit abstention with zero fabricated citations."],
    ]
    add_table_styled(doc, "TABLE 2.2: Use Case Scenario UC-01 (Source-Grounded Legal PDF QA)",
                     ["Use Case Element", "Specification"], uc1_rows, col_widths_cm=[4.2, 11.0])

    uc2_rows = [
        ["Use Case ID / Name", "UC-02: Automated Benchmark Leakage Audit & Summary Repair"],
        ["Primary Actor", "ML Benchmark Auditor / Researcher"],
        ["Precondition", "Standardized dataset CSV registered in config/datasets.yaml"],
        ["Trigger", "Auditor executes `python leakaudit_cli.py audit --dataset <name>`"],
        ["Basic Flow", "1. Hybrid OSD detects present-court outcome sentences. 2. System computes C_doc, G_kw, G_probe, and DLI with 95% bootstrap CI. 3. Outputs report.md, report.json, and 5-point checklist."],
        ["Alternate Flow", "If DLI >= 0.25 (HIGH), auditor runs n09_repair.py to strip ruling sentences and verify DLI reduction."],
    ]
    add_table_styled(doc, "TABLE 2.3: Use Case Scenario UC-02 (Automated Benchmark Leakage Audit)",
                     ["Use Case Element", "Specification"], uc2_rows, col_widths_cm=[4.2, 11.0])

    add_h2(doc, "2.6 Sequence Diagram")
    add_para(
        doc,
        "As depicted on the right side of Figure 2.1, every user query traverses a deterministic seven-step pipeline: PDF upload (/api/upload), page-paragraph chunk indexing, query submission (/api/ask), top-5 hybrid retrieval, threshold verification by the Refusal Guard, grounded response generation with [Page, Para] tags, and interactive PDF scroll-and-highlight rendering in the client browser.",
    )

    # -------------------------------------------------------------------------
    # CHAPTER 3: SYSTEM DESIGN AND METHODOLOGY
    # -------------------------------------------------------------------------
    add_chapter_heading(doc, 3, "SYSTEM DESIGN AND METHODOLOGY")

    add_h2(doc, "3.1 System Architecture")
    add_para(
        doc,
        "LawLens follows a modular 3-Tier Web and Dual-Track Machine Learning Architecture (Figure 3.1). Tier 1 (Presentation Layer) provides the split-screen PDF.js viewer and audit dashboard. Tier 2 (Middle Tier) separates real-time FastAPI PDF chunking, hybrid retrieval, and citation-enforced LLM orchestration (Tier 2A) from the offline Leakage Audit and Mitigation Engine (Tier 2B), which houses the Disposition Knowledge Base (DispositionKB), Outcome-Sentence Detector (OSD), Leakage-Invariant Consistency Trainer, and Summary Repair pipeline. Tier 3 (Data Layer) manages in-memory document indices, the 4,962-case NyayaRAG corpus, and the 21,390-case 6-benchmark census.",
    )
    add_figure_styled(doc, FIG_DIR / "fig1_architecture.png",
                      "Figure 3.1: LawLens 3-Tier Web and Dual-Track Machine Learning Architecture.", width_inches=5.7)

    add_h2(doc, "3.2 Class Diagram and Data Flow Diagram (DFD)")
    add_para(
        doc,
        "Figure 3.2 presents the Level-1 Data Flow Diagram and core object-oriented class design across both tracks. In app/, HybridLegalIndex builds normalized TF-IDF and saturating BM25 matrices over PagePara chunks, feeding top-5 evidence to GroundedLLMEngine. In leakaudit/, DispositionKB compiles high-speed C-regex unions with three context-exclusion guard families (party contentions, lower-court history, and statutory principles) to guide OutcomeSentenceDetector.",
    )
    add_figure_styled(doc, FIG_DIR / "fig3_dfd_class.png",
                      "Figure 3.2: Level-1 Data Flow Diagram (Left) and Core Module Class Diagram (Right).", width_inches=5.8)

    add_h2(doc, "3.3 Activity Flow and Data Schema")
    add_para(
        doc,
        "Standardized datasets in LeakAudit-LJP conform to a unified schema (id, label in {0, 1}, year, text, and optional pre_ruling / full_text) registered in config/datasets.yaml. During auditing, each document is segmented into abbreviation-protected legal sentences annotated with relative position (pos_ratio), tail indicator (is_tail_20pct), and section header flags (is_post_section, is_pre_section), enabling vectorized batch masking (mask_documents_batch) across tens of thousands of documents.",
    )

    add_h2(doc, "3.4 Core Algorithms and Mathematical Formulation")

    add_h3(doc, "3.4.1 Hybrid Retrieval and Refusal Guard (app/)")
    add_para(
        doc,
        "For query q and paragraph chunk c_j, the retriever computes a weighted combination of sublinear TF-IDF cosine similarity and saturating Okapi BM25 scores augmented with Indian legal synonym expansion (e.g., mapping 'jail punishment' to 'rigorous imprisonment / sentence'). If max_j score(q, c_j) < tau, the Refusal Guard deterministically aborts LLM generation and returns a structured abstention notice, guaranteeing zero fabricated citations on unanswerable queries.",
    )

    add_h3(doc, "3.4.2 Algebraic Label-Space Identity and Statutory-Precedent Fusion")
    add_para(
        doc,
        "For any binary classifier evaluated at positive prevalence p, accuracy and macro-recall obey the exact identity Acc - Macro-Recall = (p - 0.5)(R1 - R0), bounding |Acc - Macro-Recall| <= |p - 0.5| x 100 pp (0.84 pp at p = 0.4916). This identity proves that five of six published single-partition rows in NyayaRAG's Table 3 (gaps of 17.02–31.39 pp) were averaged over a non-binary label space. In our Statutory-Precedent Fusion baseline, we combine L2-normalized sublinear TF-IDF views across case text, statutes, cited cases, and temporal k-NN similarity (year_j <= year_i) using converged double-precision (float64) L-BFGS logistic calibration.",
    )

    add_h3(doc, "3.4.3 Composite Decision Leakage Index (DLI) and Consistency Regularization")
    add_para(
        doc,
        "To quantify corpus-level leakage across both 300-word summaries and 3,500-word full judgments without length bias, LeakAudit-LJP computes the Decision Leakage Index DLI = 0.30 * C_doc + 0.35 * G_kw + 0.35 * G_probe in [0, 1], where C_doc is the mean saturated sentence-density min(1, 5 * n_flagged / L), G_kw is the normalized keyword balanced-accuracy drop, and G_probe is the normalized 5-fold float64 TF-IDF AUROC drop, accompanied by bootstrap 95% confidence intervals. To mitigate shortcut reliance, our Leakage-Invariant Consistency Trainer minimizes L = CE(f(x_mask), y) + 0.25 * CE(f(x_cf), y) + beta * [SymKL(p(y|x_raw) || p(y|x_mask)) + SymKL(p(y|x_cf) || p(y|x_mask))], penalizing prediction divergence under both leaked and opposite-polarity counterfactual dispositions.",
    )

    # -------------------------------------------------------------------------
    # CHAPTER 4: IMPLEMENTATION AND RESULTS
    # -------------------------------------------------------------------------
    add_chapter_heading(doc, 4, "IMPLEMENTATION AND RESULTS")

    add_h2(doc, "4.1 Software and Hardware Requirements")
    req_rows = [
        ["Operating System / Runtime", "Windows 11 / Linux; Python 3.13.7 (pinned lockfiles provided)"],
        ["Web Application Stack", "FastAPI, Uvicorn, PyMuPDF (fitz), HTML5 / CSS3 / PDF.js, Groq & Gemini APIs"],
        ["ML & Auditing Libraries", "PyTorch 2.10.0, scikit-learn 1.7.2, NumPy 2.2.6, Pandas 2.3.2, SciPy, PyYAML"],
        ["GPU Reproduction Stack", "Kaggle Dual NVIDIA T4 (16 GB VRAM), Transformers 5.27.1, bitsandbytes 0.51.0"],
        ["Hardware (CPU Dev/Audit)", "Standard x64 CPU, >= 8 GB RAM (CLI peak traced RAM: 103.9–255.4 MB)"],
    ]
    add_table_styled(doc, "TABLE 4.1: Software and Hardware Requirements",
                     ["Component", "Verified Specification"], req_rows, col_widths_cm=[5.2, 10.0])

    add_h2(doc, "4.2 Assumptions, Dependencies, and Constraints")
    add_para(
        doc,
        "All CPU linear probes run in float64 with strict per-fold vocabulary and scaler fitting to eliminate validation leakage. Prompted Llama-3.1-8B-Instruct experiments use deterministic greedy decoding (do_sample=False) with token-offset slicing; T4 GPUs execute 4-bit NF4 with float16 compute. Standard InLegalBERT fine-tuning uses 512-token truncation across three seeds (42, 43, 44; affecting 15.20% of summaries, 1.57% of M3, and 35.37% of facts), complemented by a 1,536-token hierarchical chunked-pooling control (3 x 512 chunks) eliminating the facts truncation confound.",
    )

    add_h2(doc, "4.3 Implementation Details")

    add_h3(doc, "4.3.1 Snapshots of Interfaces and Live Code-Metrics Verification")
    add_para(
        doc,
        "The web application (app/main.py) serves a split-screen workspace built on NyayaRAG's CaseText + Statutes task with two integrated modes: (1) Dual-Mode Outcome Prediction supporting our OOF Platt-calibrated float64 Stage B1 classifier live on CPU (<50 ms, a=2.0931, b=0.0703, OOF ECE-15=0.0230) alongside the base paper's lazy-loaded few-shot Llama-3.1-8B-Instruct engine (app/nyayarag_llm.py, verified live on dual NVIDIA T4 GPUs across 2/2 cases in 61-67 s/case), complete with live M3 verdict-cue alerts; and (2) Source-Grounded Legal PDF Review & Q&A where users upload any Supreme Court PDF to receive clickable [Page X, Para Y] citations and two-stage refusal-guarded answers (lexical threshold tau=0.16 plus semantic LLM abstention). Figure 4.1 displays an actual VS Code screenshot showing our calibration and L-BFGS methodology code (eswa_p0_fixes.py) alongside live PowerShell execution of print_paper_metrics.py.",
    )
    if VSCODE_IMG.exists():
        add_figure_styled(doc, VSCODE_IMG,
                          "Figure 4.1: Actual VS Code Implementation (eswa_p0_fixes.py) and Live Metrics Verification (print_paper_metrics.py) Across All 4,770 Cases.", width_inches=5.8)

    add_h3(doc, "4.3.2 Test Cases")
    tc_rows = [
        ["TC-01", "Platt-Calibrated Stage B1 API", "POST /api/predict-outcome (CPU, a=2.0931, b=0.0703)", "HTTP 200; Rejected (cal=3.0%, raw=15.5%); cue=True", "PASS"],
        ["TC-02", "Base Paper Llama-3.1-8B Live GPU", "app/nyayarag_llm.py on Kaggle Dual Tesla T4 GPUs", "PASSED_LIVE_GPU: 2 synth. load smoke (61-67s)", "PASS"],
        ["TC-03", "10-Document Real SCI PDF Q&A", "app/evaluate_multidoc_sci.py (51 pages, 40 queries)", "96.67% Hit@5; Pure Groq 93.33% (E2E 96.67%), 100% refusal", "PASS"],
        ["TC-04", "1-PDF Sample Demo & Refusal Guard", "app/evaluate_lawlens.py (Local & Live Groq, 12 Qs)", "100% grounded, 100% valid cites, 100% refusal (0 warn)", "PASS"],
        ["TC-05", "Multi-Seed & 1,536-Tok InLegalBERT", "kaggle_step5_multiseed_and_longctx.py (T4 x2)", "3-seed SD 0.27-0.64 pp; LongCtx facts gap -21.05 pp", "PASS"],
        ["TC-06", "Float64 L-BFGS & LeakAudit Smoke", "PyTorch L-BFGS vs. scikit-learn; run_smoke.py", "max |grad| < 1e-6; 0.00 pp delta; SMOKE PASSED", "PASS"],
    ]
    add_table_styled(doc, "TABLE 4.2: System Verification and Functional Test Cases",
                     ["Test ID", "Module / Feature", "Input / Condition", "Observed Output", "Status"], tc_rows, col_widths_cm=[1.5, 3.3, 4.0, 4.6, 1.8])

    add_h3(doc, "4.3.3 Results")
    add_para(
        doc,
        "Table 4.3 reports retrieval and grounded generation results for the LawLens web prototype across two suites: (i) 10 real privacy-screened multi-page Supreme Court judgments from PredEx (51 A4 pages, 211 paragraphs, 23,422 words, 50 queries: 30 answerable + 10 cross-domain unanswerable + 10 adversarial in-domain unanswerable), and (ii) the built-in 3-page synthetic demo PDF (12 queries). On the 10 real multi-page SCI judgments, plain TF-IDF (MRR 0.8667) slightly outperforms BM25 (0.8594) and Hybrid retrieval (0.8594; all three 80.0% Hit@1, 90.0% Hit@3, 96.67% Hit@5), while zero-shot dense all-MiniLM-L6-v2 outperforms all sparse baselines (80.0% Hit@1, 96.67% Hit@3, 100.0% Hit@5, 0.8917 MRR). Crucially, Stage 1 lexical guarding catches only 50.0% (5/10) of cross-domain unanswerables and drops to 20.0% (2/10) on hard in-domain unanswerables (mean Top-1 score 0.5540), whereas the full two-stage pipeline with live Groq (openai/gpt-oss-120b) reaches 100.0% combined refusal on both cross-domain (10/10) and in-domain (10/10: 2 Stage 1 + 8/8 Groq) queries alongside 93.33% (28/30) pure-Groq groundedness and 90.0% (27/30) valid citations (96.67% / 93.33% end-to-end with 1 local fallback).",
    )
    app_rows = [
        ["TF-IDF / BM25 / Hybrid Retrieval", "80.0% Hit@1 | 90.0% Hit@3 | 96.67% Hit@5", "MRR 0.8667 / 0.8594 / 0.8594", "10 real SCI PDFs (30 Qs)"],
        ["Local Extractive Mode (tau=0.16)", "100.0% Grounded (30/30)", "90.0% Gold Cite | 50.0% Refusal", "10 real SCI PDFs (0 warn)"],
        ["Pure Groq (openai/gpt-oss-120b)", "93.33% Grounded (28/30)", "90.0% Valid | 100.0% Refusal", "E2E (+1 fallback): 96.67%"],
        ["1-PDF Quick Demo (Local & Groq)", "100.0% Grounded (8/8)", "100.0% Valid | 100.0% Refusal", "1 synthetic PDF (0 warn)"],
        ["Dual-Mode Prediction API", "Platt Stage B1 CPU (<50 ms)", "Llama-3.1-8B Dual-T4 Smoke", "HTTP 200 & Load Passed"],
    ]
    add_table_styled(doc, "TABLE 4.3: LawLens Web Prototype Evaluation (10 Real Multi-Page SCI PDFs, 40 Queries & Live API)",
                     ["Subsystem / Mode", "Retrieval / Grounding", "Citation / Refusal", "Scope / Reliability"], app_rows, col_widths_cm=[4.6, 3.8, 3.8, 3.0])

    add_para(
        doc,
        "Table 4.4 and Figure 4.2 summarize our controlled leakage audit and head-to-head comparisons across all n = 4,770 binary NyayaRAG cases and strict >= 2013 chronological hold-out (n = 559). On 5-fold in-distribution CV, supervised models exploit leaked post-ruling summaries far more strongly than untrained 2-shot 4-bit E10: Stage B1 reaches 73.71% vs. 65.28% (+8.43 pp, p = 3.32e-24; OOF Platt cuts ECE-15 by 78.4% from 0.1065 to 0.0230), 3-seed 512-token InLegalBERT reaches 77.48% +/- 0.34% (AUROC 0.853), 1,536-token chunked InLegalBERT reaches 78.20% (AUROC 0.861), and a probe trained solely on Ruling + Conclusion sections (97.0 words) scores 75.62% (AUROC 0.831; exact 165.1-word M3 complement: 75.20%). Removing verdict sentences via M3 collapses all four evaluated families by 10.75 to 20.93 pp (3-seed InLegalBERT: 77.48% -> 56.55% +/- 0.64%; 1,536-token InLegalBERT M3: 57.74%, -20.46 pp; preserving 246 explicit lower-court sentences via M3-LC shifts B1-M3 by only +0.19 pp, 58.97% -> 59.16%, p = 0.397), while 1,536-token LongCtx InLegalBERT on pre-ruling facts reaches 57.15% (+1.41 pp over 512-token facts at p = 0.0451 and +4.07 pp over E10 at p = 1.02e-05, yet still -21.05 pp below unmasked 78.20%). A stratified 300-case fp16 vs. 4-bit control confirms 4-bit quantization causes 4.5x more malformed headers (30.33% vs. 6.67%) while tolerant recovery narrows accuracy to 68.00% vs. 64.67% (p = 0.143; sampling temp=0.2 vs. greedy p = 0.832). Under strict >= 2013 chronological testing (65.12% Accepted prior shift), leaked post-ruling summaries stay high across linear Stage B1 (74.42%), B2_std (78.18%), 3-seed 512-token InLegalBERT (78.95% +/- 1.22%, AUROC 0.851), and 1,536-token InLegalBERT (81.75%, AUROC 0.870); on prospective pre-ruling Facts Only, however, both linear probes (C0 49.73%, p = 0.0407 vs. E10's 55.64%; AUROC 0.542-0.548) and neural InLegalBERT (3-seed 512-token 51.23% BalAcc, AUROC 0.519; 1,536-token 52.29% BalAcc, AUROC 0.512) collapse to near-chance discrimination, never beating E10's 55.22% Balanced Accuracy or the 65.12% majority floor even after validation-only Bayes prior adjustment.",
    )
    add_figure_styled(doc, FIG_DIR / "fig4_leakage_collapse.png",
                      "Figure 4.2: Accuracy Collapse Across Four Model Families Under M3 Masking (n = 4,770).", width_inches=5.5)

    ljp_rows = [
        ["CaseText+Statutes (n=4,770): Stage B1 vs. Base E10", "73.71 / 73.57", "65.28 / 65.22", "+8.43 pp (p=3.32e-24)"],
        ["CaseText Only: 3-Seed InLegalBERT (512) vs. E10", "77.48+/-0.34 / 77.42", "61.64 / 59.22", "+15.53 pp (s42, p=2.4e-76)"],
        ["CaseText Only: LongCtx InLegalBERT (1,536 tok)", "78.20 / 78.09", "61.64 / 59.22", "+16.56 pp (AUROC 0.861)"],
        ["Decision-Only Probe (M3-Removed Verdict Text)", "74.53 (74.40 Bal)", "---", "AUROC 0.820 (leak proof)"],
        ["M3 Masked: B1-M3 / 3-Seed InLegalBERT vs. E10 M3", "58.97 / 56.55+/-0.64", "50.88 / 35.44", "+8.09 / +6.21 pp (s42)"],
        ["Pre-Ruling Facts: C0 / C / LongCtx ILB vs. E10", "56.73 / 57.95 / 57.15", "53.08 / 53.01", "+3.65* / +4.87 / +4.07**"],
        ["Chrono >=2013 CT+Stat (n=559): B1 / B2_std vs. E10", "74.42 / 78.18", "64.94 / 63.89", "+9.48 / +13.24 pp (leaked)"],
        ["Chrono >=2013 Facts (unadj.): C0 / C vs. E10", "49.73 / 50.98", "55.64 / 54.14", "-5.90 pp (C0, p=0.0407)"],
        ["Chrono >=2013 Facts (val-prior): C0 / C vs. E10", "60.64 / 62.79", "55.64 (55.22 Bal)", "BalAcc 52.04/54.64 (<65.1%)"],
        ["Stage B1 OOF Platt Calibration (ECE-15)", "0.0230 (Brier 0.177)", "0.1065 (raw)", "-78.4% cal. error"],
    ]
    add_table_styled(doc, "TABLE 4.4: Multi-Family Leakage Audit & Head-to-Head Evaluation (n = 4,770 & Chrono n = 559)",
                     ["Task / Cohort Comparison", "Supervised / Probe", "Base E10 (2-shot)", "Delta / Statistical Note"], ljp_rows, col_widths_cm=[5.4, 3.2, 3.0, 3.6])

    add_para(
        doc,
        "Extending the audit through LeakAudit-LJP across 21,390 cases from six Indian LJP corpora (Table 4.5, Figure 4.3) reveals a stark separation: NyayaRAG single-document (DLI = 0.5277) and multi-document (DLI = 0.5337) exhibit HIGH decision leakage, whereas expert-segmented PredEx (DLI = 0.0215), ILDC single (DLI = 0.0285), and TathyaNyaya (DLI = 0.0313) register LOW leakage. DLI correlates at Pearson r = 0.9997 (p = 1.11e-7) with downstream probe balanced-accuracy drop. Finally, Table 4.6 shows that our Leakage-Invariant Consistency objective cuts counterfactual flip rate from 29.66% (leaked) and 42.11% (naive counterfactual) down to 9.73% while halving leak sensitivity (0.2169 -> 0.1028), and automated summary repair reduces DLI from 0.5234 to 0.1285 with 0.0% residual KB hits and 0.8148 pre-decision ROUGE-L retention.",
    )
    add_figure_styled(doc, FIG_DIR / "fig5_dli_census.png",
                      "Figure 4.3: Multi-Benchmark Decision Leakage Index (DLI) Across Six Indian LJP Corpora (21,390 Cases).", width_inches=5.5)

    cen_rows = [
        ["nyayarag_multi", "LLM summary (multi)", "3,629", "92.5%", "73.89 -> 59.37 (-14.52)", "0.5337 [0.518, 0.550] (HIGH)"],
        ["nyayarag_single", "LLM summary (single)", "4,770", "92.4%", "73.50 -> 59.18 (-14.32)", "0.5277 [0.511, 0.540] (HIGH)"],
        ["tathyanyaya", "Fact-only SCI", "2,389", "8.1%", "59.58 -> 59.56 (-0.02)", "0.0313 [0.025, 0.038] (LOW)"],
        ["ildc_single", "End-masked judgment", "5,000", "2.1%", "57.39 -> 57.05 (-0.34)", "0.0285 [0.023, 0.034] (LOW)"],
        ["predex_leaked", "Input + rationale tail", "2,801", "3.1%", "60.82 -> 60.54 (-0.28)", "0.0222 [0.016, 0.029] (LOW)"],
        ["predex", "Expert pre-ruling", "2,801", "3.0%", "60.25 -> 60.22 (-0.03)", "0.0215 [0.015, 0.028] (LOW)"],
    ]
    add_table_styled(doc, "TABLE 4.5: Multi-Benchmark Decision Leakage Index Census (21,390 Cases)",
                     ["Benchmark", "Regime", "n", "C_doc", "Probe BalAcc (pp)", "DLI [95% CI] (Tier)"], cen_rows, col_widths_cm=[2.6, 2.7, 1.3, 1.4, 3.4, 3.8])

    mit_rows = [
        ["Invariance: Leaked CE (3 seeds)", "69.14 +/- 0.49", "54.60 +/- 0.36", "0.2169", "29.66%"],
        ["Invariance: Naive Counterfactual", "67.92 +/- 0.63", "55.08 +/- 0.46", "0.2021", "42.11%"],
        ["Invariance: Consistency (beta=1.0)", "58.59 +/- 0.85", "55.37 +/- 0.79", "0.1028", "9.73%"],
        ["Summary Repair (n=1,500)", "DLI 0.5234 -> 0.1285", "BalAcc 70.56 -> 55.47", "0.0% rule hit", "ROUGE-L 0.8148"],
    ]
    add_table_styled(doc, "TABLE 4.6: Leakage-Invariant Consistency Training and Summary Repair Results",
                     ["Mitigation Method", "Unmasked / Pre", "Masked / Post", "Leak Sensitivity / Hit", "CF Flip / Retention"], mit_rows, col_widths_cm=[4.2, 2.8, 2.8, 2.7, 2.7])

    # -------------------------------------------------------------------------
    # CHAPTER 5: CONCLUSION
    # -------------------------------------------------------------------------
    add_chapter_heading(doc, 5, "CONCLUSION")

    add_h2(doc, "5.1 Performance Evaluation")
    add_para(
        doc,
        "LawLens (SoAI-191) fulfills all four project objectives. On the application track, the FastAPI + PDF.js prototype combines exact M3 cue flagging, OOF Platt-calibrated Stage B1 prediction (<50 ms CPU, 5-fold OOF ECE-15=0.0230), and Dual-T4 GPU Llama-3.1-8B execution verification with Source-Grounded PDF Q&A achieving 96.67% Hit@5, 93.33% pure-Groq (96.67% end-to-end) groundedness, 90.0% pure-Groq (93.33% end-to-end) valid citations, and 100.0% cross-domain refusal across 10 real multi-page SCI judgments (51 pages, 40 queries). On the research and auditing track, we demonstrate across 4,770 NyayaRAG cases and 21,390 cross-benchmark cases that post-ruling prompt leakage inflates LJP accuracy by 10.75 to 20.93 pp under M3 masking (and 21.05 pp between unmasked summaries and pre-ruling facts for 1,536-token InLegalBERT), while LeakAudit-LJP delivers automated DLI auditing, consistency regularization, and summary repair.",
    )

    add_h2(doc, "5.2 Comparison with Existing State-of-the-Art Technologies")
    add_para(
        doc,
        "Compared to general-purpose legal chatbots that suffer 17%–88% unsupported claims [1], LawLens enforces deterministic paragraph provenance and two-stage lexical+semantic refusal guarding. Compared to prior Indian LJP benchmarks such as ILDC [5] (which masked endings once at corpus construction) and NyayaRAG [4] (which suffered 85.7% Ruling header leakage, 95.72% retrieval self-hits, and non-binary Table 3 metrics), LawLens and LeakAudit-LJP provide a within-case controlled multi-family intervention (including 3-seed and 1,536-token neural controls), an algebraic label-space validator, inner-CV OOF calibration [21], and a unified 6-corpus DLI diagnostic aligned with UK Employment Tribunal shortcut-learning findings [18].",
    )

    add_h2(doc, "5.3 Future Directions")
    add_para(
        doc,
        "Future work will extend LawLens in three directions: (1) collecting independent inter-annotator kappa validation from law-degree professionals using the three blinded workbooks (300/100/200 items) already prepared in Professor_Submission/annotation_sheets/; (2) adding fine-tuned QLoRA LLM baselines (e.g., InLegalLlama) and an unquantized fp16 300-case Llama-3.1-8B control; and (3) integrating OCR and dense neural legal retrievers over full pre-decision Special Leave Petition filings.",
    )

    # -------------------------------------------------------------------------
    # APPENDIX A
    # -------------------------------------------------------------------------
    doc.add_page_break()
    add_para(doc, "APPENDIX A", align=WD_ALIGN_PARAGRAPH.CENTER, size=18, bold=True, space_before=6, space_after=6, line_spacing=1.15)
    add_para(doc, "VERIFICATION AND REPRODUCIBILITY ARTIFACTS", align=WD_ALIGN_PARAGRAPH.CENTER, size=16, bold=True, space_before=0, space_after=14, line_spacing=1.15)
    add_para(
        doc,
        "Table A.1 maps the major empirical claims in this report to the exact executable scripts and verified output artifacts inside the LawLens repository (https://github.com/vikingmanas/LawLens).",
    )
    app_a_rows = [
        ["NyayaRAG_Reproduction/print_paper_metrics.py", "Live stdout + Figure 4.1", "Recomputes 4,770-case metrics & Stage B1 live check"],
        ["app/main.py & app/nyayarag_prediction.py", "stage_b1_weights.npz + metadata", "OOF Platt Stage B1 (CPU) + Live Dual-T4 Llama (GPU)"],
        ["app/evaluate_multidoc_sci.py", "app/multidoc_sci_evaluation.json", "10 real SCI PDFs (51 pp, 40 Qs, Local + Live Groq)"],
        ["NyayaRAG_Reproduction/kaggle_step5_multiseed_and_longctx.py", "inlegalbert_multiseed/longctx_summary.json", "3-seed InLegalBERT (45 models) & 1,536-tok LongCtx"],
        ["NyayaRAG_Reproduction/kaggle_reviewer_controls.py", "app_nyayarag_llm_gpu_smoke.json", "Live Dual-T4 GPU verification of app/nyayarag_llm.py"],
        ["NyayaRAG_Reproduction/eswa_p0_fixes.py", "eswa_p0_verification.json", "Float64 L-BFGS convergence, OOF calibration, chrono shift"],
        ["LeakAudit_LJP/scripts/run_cpu_pipeline.py", "results/census/census.json", "21,390-case 6-corpus DLI census, invariance, SAR, repair"],
    ]
    add_table_styled(doc, "TABLE A.1: Reproducibility Mapping of Scripts to Verified Output Artifacts",
                     ["Executable Script", "Output Artifact", "Verified Metrics Covered"], app_a_rows, col_widths_cm=[5.2, 4.4, 5.6])

    # -------------------------------------------------------------------------
    # REFERENCES (Numeric System [1]..[20])
    # -------------------------------------------------------------------------
    doc.add_page_break()
    add_para(doc, "REFERENCES", align=WD_ALIGN_PARAGRAPH.CENTER, size=18, bold=True, space_before=6, space_after=14, line_spacing=1.15)
    refs = [
        "[1] Dahl, M., Magesh, V., Suzgun, M., and Ho, D. E., \"Large legal fictions: Profiling legal hallucinations in large language models,\" Journal of Legal Analysis, Vol. 16, No. 1, pp. 64-93, 2024.",
        "[2] Medvedeva, M., Wieling, M., and Vols, M., \"Rethinking the field of automatic prediction of court decisions,\" Artificial Intelligence and Law, Vol. 31, pp. 195-212, 2023.",
        "[3] Medvedeva, M., and McBride, P., \"Legal judgment prediction: If you are going to do it, do it right,\" Proceedings of the NLLP Workshop, pp. 73-84, 2023.",
        "[4] Nigam, S. K., et al., \"NyayaRAG: Realistic legal judgment prediction with RAG under the Indian common law system,\" Proceedings of IJCNLP-AACL, pp. 1709-1726, 2025.",
        "[5] Malik, V., et al., \"ILDC for CJPE: Indian legal documents corpus for court judgment prediction and explanation,\" Proceedings of ACL-IJCNLP, pp. 4046-4062, 2021.",
        "[6] Nigam, S. K., et al., \"Legal judgment reimagined: PredEx and the rise of intelligent AI interpretation in Indian courts,\" Findings of ACL, pp. 4296-4315, 2024.",
        "[7] Nigam, S. K., et al., \"TathyaNyaya and FactLegalLlama: Advancing factual judgment prediction and explanation in the Indian legal context,\" Findings of IJCNLP-AACL, pp. 985-1002, 2025.",
        "[8] Bench-Capon, T., \"HYPO's legacy: Introduction to the virtual special issue,\" Artificial Intelligence and Law, Vol. 25, No. 2, pp. 205-250, 2017.",
        "[9] Aleven, V., \"Using background knowledge in case-based legal reasoning: A computational model and an intelligent learning environment,\" Artificial Intelligence, Vol. 150, No. 1-2, pp. 183-237, 2003.",
        "[10] Atkinson, K., and Bench-Capon, T., \"Reasoning with legal cases: Analogy or rule application?,\" Proceedings of ICAIL, pp. 12-21, 2019.",
        "[11] Katz, D. M., Bommarito II, M. J., and Blackman, J., \"A general approach for predicting the behavior of the Supreme Court of the United States,\" PLOS ONE, Vol. 12, No. 4, e0174698, 2017.",
        "[12] Aletras, N., et al., \"Predicting judicial decisions of the European Court of Human Rights: A natural language processing perspective,\" PeerJ Computer Science, Vol. 2, e93, 2016.",
        "[13] Medvedeva, M., Vols, M., and Wieling, M., \"Using machine learning to predict decisions of the European Court of Human Rights,\" Artificial Intelligence and Law, Vol. 28, No. 2, pp. 237-266, 2020.",
        "[14] Niklaus, J., Chalkidis, I., and Sturmer, M., \"Swiss-Judgment-Prediction: A multilingual legal judgment prediction benchmark,\" Proceedings of the NLLP Workshop, pp. 19-35, 2021.",
        "[15] Semo, G., et al., \"ClassActionPrediction: A challenging benchmark for legal judgment prediction of class action cases in the US,\" Proceedings of the NLLP Workshop, pp. 31-46, 2022.",
        "[16] Bhattacharya, P., et al., \"Identification of rhetorical roles of sentences in Indian legal judgments,\" Proceedings of JURIX, pp. 3-12, 2019.",
        "[17] Paul, S., et al., \"Pre-trained language models for the legal domain: A case study on Indian law,\" Proceedings of ICAIL, pp. 187-196, 2023.",
        "[18] Watson, J., et al., \"Shortcut learning in legal judgment prediction: Empirical evidence from the UK Employment Tribunal,\" arXiv:2607.04261v2, 2026.",
        "[19] Xie, H., Steffek, F., Ribeiro de Faria, J., Carter, C., and Rutherford, J., \"The CLC-UKET dataset: Benchmarking case outcome prediction for the UK Employment Tribunal,\" Proceedings of the NLLP Workshop, pp. 81-96, 2024.",
        "[20] Saerens, M., Latinne, P., and Decaestecker, C., \"Adjusting the outputs of a classifier to new a priori probabilities: A simple procedure,\" Neural Computation, Vol. 14, No. 1, pp. 21-41, 2002.",
        "[21] Guo, C., Pleiss, G., Sun, Y., and Weinberger, K. Q., \"On calibration of modern neural networks,\" Proceedings of ICML, PMLR Vol. 70, pp. 1321-1330, 2017.",
        "[22] Robertson, S., and Zaragoza, H., \"The probabilistic relevance framework: BM25 and beyond,\" Foundations and Trends in Information Retrieval, Vol. 3, No. 4, pp. 333-389, 2009.",
    ]
    for r_txt in refs:
        add_para(doc, r_txt, align=WD_ALIGN_PARAGRAPH.JUSTIFY, size=11, space_before=0, space_after=5, line_spacing=1.25)

    doc.save(str(OUT_DOCX))
    GURP_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(GURP_DOCX))
    print(f"Saved {OUT_DOCX} ({OUT_DOCX.stat().st_size:,} bytes)")
    print(f"Saved {GURP_DOCX} ({GURP_DOCX.stat().st_size:,} bytes), abstract_words={len(abstract_text.split())}")


if __name__ == "__main__":
    build_report()
