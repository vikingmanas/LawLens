"""
build_btech_ppt.py
------------------
Generates a clean, plain-English, human-readable 16:9 widescreen Final
Presentation (.pptx) for LawLens (SoAI-191), covering all mandatory evaluation
topics without unnecessary technical jargon.
"""

from __future__ import annotations

from pathlib import Path
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "report_figures"
OUT_PPTX = ROOT / "LawLens_SoAI191_Final_Presentation.pptx"

NAVY = RGBColor(0x0F, 0x17, 0x2A)
BLUE = RGBColor(0x1D, 0x4E, 0xD8)
CRIMSON = RGBColor(0x99, 0x1B, 0x1B)
SLATE = RGBColor(0x33, 0x41, 0x55)
MUTED = RGBColor(0x64, 0x74, 0x8B)
BG_LIGHT = RGBColor(0xF8, 0xFA, 0xFC)
CARD_BG = RGBColor(0xFF, 0xFF, 0xFF)
BORDER = RGBColor(0xCB, 0xD5, 0xE1)
GREEN = RGBColor(0x15, 0x80, 0x3D)
AMBER = RGBColor(0xB4, 0x53, 0x09)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "Calibri"


def add_bg(slide, color=BG_LIGHT):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, title: str, tag: str, page_num: int):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.88))
    bar.fill.solid(); bar.fill.fore_color.rgb = NAVY; bar.line.fill.background()

    strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0.88), Inches(13.333), Inches(0.06))
    strip.fill.solid(); strip.fill.fore_color.rgb = CRIMSON; strip.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.5), Inches(0.14), Inches(9.5), Inches(0.62))
    tf = tb.text_frame; tf.word_wrap = True
    r = tf.paragraphs[0].add_run()
    r.text = title; r.font.name = FONT; r.font.size = Pt(24); r.font.bold = True; r.font.color.rgb = WHITE

    tb2 = slide.shapes.add_textbox(Inches(10.0), Inches(0.22), Inches(2.85), Inches(0.45))
    p2 = tb2.text_frame.paragraphs[0]; p2.alignment = PP_ALIGN.RIGHT
    r2 = p2.add_run()
    r2.text = tag; r2.font.name = FONT; r2.font.size = Pt(12); r2.font.bold = True; r2.font.color.rgb = RGBColor(0x93, 0xC5, 0xFD)

    ft = slide.shapes.add_textbox(Inches(0.5), Inches(7.12), Inches(10.5), Inches(0.3))
    fr = ft.text_frame.paragraphs[0].add_run()
    fr.text = "LawLens (SoAI-191)  |  School of Artificial Intelligence, Galgotias University  |  UN SDG Goal 16"
    fr.font.name = FONT; fr.font.size = Pt(10); fr.font.color.rgb = MUTED

    pg = slide.shapes.add_textbox(Inches(11.8), Inches(7.12), Inches(1.03), Inches(0.3))
    pp = pg.text_frame.paragraphs[0]; pp.alignment = PP_ALIGN.RIGHT
    pr = pp.add_run()
    pr.text = f"{page_num} / 12"; pr.font.name = FONT; pr.font.size = Pt(10); pr.font.bold = True; pr.font.color.rgb = SLATE


def add_card(slide, x, y, w, h, title: str, bullets: list[tuple[str, str]], accent=BLUE, title_size=15, body_size=13):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    card.fill.solid(); card.fill.fore_color.rgb = CARD_BG; card.line.color.rgb = BORDER; card.line.width = Pt(1.1)

    hdr = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(0.44))
    hdr.fill.solid(); hdr.fill.fore_color.rgb = accent; hdr.line.fill.background()

    htb = slide.shapes.add_textbox(Inches(x + 0.16), Inches(y + 0.06), Inches(w - 0.32), Inches(0.32))
    hr = htb.text_frame.paragraphs[0].add_run()
    hr.text = title; hr.font.name = FONT; hr.font.size = Pt(title_size); hr.font.bold = True; hr.font.color.rgb = WHITE

    btb = slide.shapes.add_textbox(Inches(x + 0.18), Inches(y + 0.54), Inches(w - 0.36), Inches(h - 0.62))
    tf = btb.text_frame; tf.word_wrap = True
    for idx, (lead, rest) in enumerate(bullets):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(8); p.line_spacing = 1.22
        if lead:
            r1 = p.add_run(); r1.text = "• " + lead; r1.font.name = FONT; r1.font.size = Pt(body_size); r1.font.bold = True; r1.font.color.rgb = NAVY
            r2 = p.add_run(); r2.text = rest; r2.font.name = FONT; r2.font.size = Pt(body_size); r2.font.color.rgb = SLATE
        else:
            r = p.add_run(); r.text = "• " + rest; r.font.name = FONT; r.font.size = Pt(body_size); r.font.color.rgb = SLATE


def add_table(slide, x, y, w, h, headers, rows, font_size=11.5):
    tbl = slide.shapes.add_table(1 + len(rows), len(headers), Inches(x), Inches(y), Inches(w), Inches(h)).table
    for j, head in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.fill.solid(); cell.fill.fore_color.rgb = NAVY; cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = head; r.font.name = FONT; r.font.size = Pt(font_size); r.font.bold = True; r.font.color.rgb = WHITE

    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = tbl.cell(i + 1, j)
            cell.fill.solid(); cell.fill.fore_color.rgb = WHITE if i % 2 == 0 else RGBColor(0xF1, 0xF5, 0xF9)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            r = p.add_run(); r.text = str(val); r.font.name = FONT; r.font.size = Pt(font_size - 0.5)
            r.font.color.rgb = NAVY if j == 0 else SLATE
            if j == 0:
                r.font.bold = True
    return tbl


def main():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ------------------------------------------------------------------ SLIDE 1: TITLE
    s1 = prs.slides.add_slide(blank); add_bg(s1, NAVY)
    acc = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.28), Inches(7.5))
    acc.fill.solid(); acc.fill.fore_color.rgb = CRIMSON; acc.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(0.9), Inches(0.75), Inches(11.6), Inches(0.5))
    r = tb.text_frame.paragraphs[0].add_run()
    r.text = "GALGOTIAS UNIVERSITY  |  SCHOOL OF ARTIFICIAL INTELLIGENCE  |  B.TECH CSE (SEM VII)"
    r.font.name = FONT; r.font.size = Pt(14); r.font.bold = True; r.font.color.rgb = RGBColor(0x93, 0xC5, 0xFD)

    tb_t = s1.shapes.add_textbox(Inches(0.9), Inches(1.5), Inches(11.6), Inches(2.0))
    tf = tb_t.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.line_spacing = 1.15
    r = p.add_run()
    r.text = "LawLens (SoAI-191):\nSmart Legal Document Q&A and Honest Court Outcome Prediction"
    r.font.name = FONT; r.font.size = Pt(34); r.font.bold = True; r.font.color.rgb = WHITE

    tb_s = s1.shapes.add_textbox(Inches(0.9), Inches(3.8), Inches(11.4), Inches(0.6))
    r = tb_s.text_frame.paragraphs[0].add_run()
    r.text = "Final Project Presentation, Demonstration & Viva-Voce  •  UN SDG Goal 16 (Access to Justice)"
    r.font.name = FONT; r.font.size = Pt(17); r.font.italic = True; r.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    add_card(s1, 0.9, 4.85, 5.5, 1.85, "Submitted By", [
        ("Manas Dubey: ", "23SCSE1410020 / 23131410121"),
        ("Ritwick Srivastava: ", "23SCSE1410027 / 23131410171"),
        ("Date: ", "23 December 2026 (Odd Sem 2026–27)"),
    ], accent=CRIMSON, title_size=14, body_size=13)
    add_card(s1, 6.75, 4.85, 5.7, 1.85, "Project Supervision & Status", [
        ("Project Guide: ", "Mr. Dinesh Tiwari (GUSCSE202640031)"),
        ("Readiness Level: ", "TRL 5–6 (Working Prototype Tested)"),
        ("Deliverables: ", "Legal Q&A Web App + Benchmark Audit Tool"),
    ], accent=BLUE, title_size=14, body_size=13)

    # ------------------------------------------------------------------ SLIDE 2: INTRODUCTION & PROBLEM STATEMENT
    s2 = prs.slides.add_slide(blank); add_bg(s2); add_header(s2, "1. Introduction & Problem Statement", "Why This Matters", 2)
    add_card(s2, 0.5, 1.2, 6.0, 5.65, "Two Big Problems in Legal AI Today", [
        ("1. AI Makes Up Fake Legal Facts: ", "Normal AI chatbots guess or invent fake court rules in 58% to 88% of legal questions. Lawyers and students cannot trust them."),
        ("2. Prediction Benchmarks 'Cheat' by Accident: ", "Many AI court-prediction datasets use summaries written after the trial, which already state the final judge decision inside the text."),
        ("3. Example from NyayaRAG: ", "In 85.7% of its case summaries, a section called 'Ruling by Present Court' literally gives away whether the appeal was accepted or dismissed."),
    ], accent=NAVY, body_size=13.5)
    add_card(s2, 6.8, 1.2, 6.0, 5.65, "Our Solution: LawLens (Two Connected Parts)", [
        ("Part 1 — Honest Legal PDF Q&A App: ", "Upload any court judgment PDF, ask a question in plain English, and get an answer with clickable [Page, Paragraph] proof—or an honest 'Not found in document'."),
        ("Part 2 — Leakage Check & Repair Tool: ", "Automatically checks if a legal dataset is hiding the final verdict inside the input, removes those answer sentences, and tests true prediction accuracy."),
    ], accent=CRIMSON, body_size=13.5)

    # ------------------------------------------------------------------ SLIDE 3: OBJECTIVES & RESEARCH GAPS
    s3 = prs.slides.add_slide(blank); add_bg(s3); add_header(s3, "2. Research Gaps & Project Objectives", "What We Aimed For", 3)
    add_card(s3, 0.5, 1.2, 6.0, 5.65, "Gaps Found in Existing Systems", [
        ("No Exact Page Proof: ", "Most legal AI tools give long answers without showing which exact page or paragraph the answer came from."),
        ("No Safe Refusal: ", "When a question is outside the uploaded PDF, normal AI tools still try to guess an answer instead of saying 'I don't know'."),
        ("Hidden Answer Leakage: ", "Existing Indian court prediction benchmarks had script bugs and leaked the judge's final decision inside the input text."),
    ], accent=AMBER, body_size=13.5)
    add_card(s3, 6.8, 1.2, 6.0, 5.65, "Our 4 Project Objectives (All Completed)", [
        ("1. Build a Grounded PDF Q&A Web App: ", "Every answer shows clickable [Page, Paragraph] links and refuses out-of-scope questions."),
        ("2. Audit Existing Benchmark Code & Data: ", "Find and fix bugs in NyayaRAG and check how much of its input text leaks the final verdict."),
        ("3. Fair Before-and-After Testing: ", "Compare AI accuracy before and after removing the leaked verdict sentences across 4 different AI models."),
        ("4. Build an Automated Audit & Repair Tool: ", "Create a reusable tool that scores leakage across 6 Indian legal datasets (21,390 cases) and cleans dirty summaries."),
    ], accent=GREEN, body_size=13)

    # ------------------------------------------------------------------ SLIDE 4: LITERATURE REVIEW & METHODOLOGY
    s4 = prs.slides.add_slide(blank); add_bg(s4); add_header(s4, "3. Literature Review & Our Approach", "Background", 4)
    add_table(s4, 0.5, 1.18, 12.33, 2.75,
              ["Prior Work", "What They Did", "Limitation Found", "How LawLens Improves It"],
              [
                  ["Dahl et al. (2024)", "Tested AI chatbots on legal questions", "AI invented fake facts 58%–88% of the time", "Adds exact [Page, Para] citations + safe refusal"],
                  ["Medvedeva & McBride (2023)", "Reviewed 171 court-prediction papers", "Only ~7% used clean pre-decision text", "Tests clean vs. leaked text on the exact same cases"],
                  ["ILDC (2021)", "34.8k Indian Supreme Court judgments", "Removed ending once; no before/after test", "Compares 4 AI models side-by-side before & after masking"],
                  ["NyayaRAG (2025)", "Used AI summaries to predict outcomes", "Summaries included the final ruling section", "Finds 85.7% leak, fixes bugs, and repairs summaries"],
                  ["Watson et al. (2026)", "Studied shortcut learning in UK courts", "UK tribunal text kept signal after masking", "Shows Indian Supreme Court scores drop sharply after masking"],
              ], font_size=11)
    add_card(s4, 0.5, 4.18, 12.33, 2.7, "How Our Method Works (Simple 2-Step Workflow)", [
        ("For Legal PDF Q&A (Web App): ", "1) Split PDF into numbered pages & paragraphs -> 2) Search best matching paragraphs -> 3) If match is weak, refuse safely -> 4) Show answer with clickable [Page, Para] buttons."),
        ("For Court Prediction Auditing: ", "1) Detect & remove sentences that give away the final verdict -> 2) Re-test AI models on the cleaned text -> 3) Score each dataset from 0 (clean) to 1 (heavily leaked) -> 4) Automatically clean leaked summaries."),
    ], accent=BLUE, body_size=13)

    # ------------------------------------------------------------------ SLIDE 5: SYSTEM ARCHITECTURE
    s5 = prs.slides.add_slide(blank); add_bg(s5); add_header(s5, "4. System Architecture & Design", "How It Fits Together", 5)
    s5.shapes.add_picture(str(FIG_DIR / "fig1_architecture.png"), Inches(0.5), Inches(1.12), width=Inches(8.15))
    add_card(s5, 8.85, 1.15, 3.98, 5.65, "Three Simple Layers", [
        ("1. User Screen (Browser): ", "Split screen with the PDF on the left and Q&A chat on the right. Clicking a citation scrolls the PDF."),
        ("2. Python Backend (FastAPI): ", "Reads the PDF, finds matching paragraphs, checks our safety threshold, and calls Groq AI or local mode."),
        ("3. Audit & Data Layer: ", "Checks court datasets for verdict leaks, cleans them, and saves reproducible reports."),
    ], accent=NAVY, body_size=13)

    # ------------------------------------------------------------------ SLIDE 6: DATA FLOW & CORE LOGIC
    s6 = prs.slides.add_slide(blank); add_bg(s6); add_header(s6, "5. Data Flow & Core Logic", "Under the Hood", 6)
    s6.shapes.add_picture(str(FIG_DIR / "fig3_dfd_class.png"), Inches(0.48), Inches(1.18), width=Inches(7.7))
    add_card(s6, 8.38, 1.18, 4.45, 5.6, "Core Ideas in Plain English", [
        ("Smart Paragraph Search: ", "Matches both exact legal words (like 'Section 65B') and common meaning ('jail punishment' = 'rigorous imprisonment')."),
        ("Safety Refusal Gate: ", "If no paragraph strongly matches the user's question, the app stops and says 'Not found in the uploaded document'."),
        ("Outcome Sentence Remover: ", "Uses Indian legal rules + a trained detector to strip final verdict lines while keeping facts and statutes intact."),
        ("Leakage Score (0 to 1): ", "Measures how much of a dataset's accuracy comes from leaked verdict words vs. real case facts."),
    ], accent=CRIMSON, body_size=12.5)

    # ------------------------------------------------------------------ SLIDE 7: WEB APP RESULTS
    s7 = prs.slides.add_slide(blank); add_bg(s7); add_header(s7, "6. Results: Legal PDF Q&A Web App", "App Performance", 7)
    add_table(s7, 0.5, 1.2, 12.33, 2.4,
              ["What We Tested (12-Question Benchmark)", "Offline Local Mode", "Live Cloud AI (Groq)", "Result"],
              [
                  ["Answers Backed by Real Document Text (8 Questions)", "100% (8 / 8)", "100% (8 / 8)", "PASS"],
                  ["Valid Clickable [Page, Paragraph] Citations", "100% Valid", "100% Valid", "PASS"],
                  ["Out-of-Scope Questions Safely Refused (4 Questions)", "100% Refused (4 / 4)", "100% Refused (4 / 4)", "ZERO Hallucinations"],
                  ["Exact Target Paragraph Ranked #1 (Hit@1)", "87.5% (Top-3: 100%)", "87.5% (Top-3: 100%)", "PASS"],
              ], font_size=11.5)
    add_card(s7, 0.5, 3.9, 6.0, 2.95, "Real Example (Answerable Question)", [
        ("Question: ", "'Why were the digital server logs rejected?'"),
        ("App Answer: ", "Explains Section 65B(4) certificate was missing at filing, and attaches clickable [Page 1, Para 6] and [Page 2, Para 3] links."),
    ], accent=GREEN, body_size=13)
    add_card(s7, 6.8, 3.9, 6.0, 2.95, "Real Example (Fake / Out-of-Scope Question)", [
        ("Question: ", "'What GST tax penalty was levied under Section 74?'"),
        ("App Answer: ", "Immediately refuses: 'Not found in the uploaded document' — zero made-up facts."),
    ], accent=BLUE, body_size=13)

    # ------------------------------------------------------------------ SLIDE 8: LEAKAGE AUDIT RESULTS
    s8 = prs.slides.add_slide(blank); add_bg(s8); add_header(s8, "7. Results: What Happens When We Remove the Leak?", "4,770 Court Cases", 8)
    s8.shapes.add_picture(str(FIG_DIR / "fig4_leakage_collapse.png"), Inches(0.45), Inches(1.18), width=Inches(7.35))
    add_card(s8, 8.0, 1.18, 4.83, 5.6, "What the Chart Proves", [
        ("Blue Bars (With Leak): ", "AI models score 62% to 77% when the summary still contains the final ruling."),
        ("Orange Bars (Answer Removed): ", "When we delete the verdict sentences, accuracy drops by 11% to 20% across every single AI model."),
        ("Green Bars (Facts Only): ", "Predicting from facts alone scores only 52% to 57% (just above a 50.8% coin flip)."),
        ("Not Just Shorter Text: ", "Deleting random words of the same length keeps 65.7% accuracy, proving the drop is from removing the leaked answer."),
    ], accent=CRIMSON, body_size=12.5)

    # ------------------------------------------------------------------ SLIDE 9: 6-DATASET CENSUS & REPAIR
    s9 = prs.slides.add_slide(blank); add_bg(s9); add_header(s9, "8. Testing 21,390 Cases Across 6 Indian Legal Datasets", "Audit & Repair", 9)
    s9.shapes.add_picture(str(FIG_DIR / "fig5_dli_census.png"), Inches(0.45), Inches(1.18), width=Inches(7.2))
    add_card(s9, 7.85, 1.18, 4.98, 5.6, "Key Takeaways", [
        ("Clear Separation: ", "Our Leakage Score clearly flags NyayaRAG (0.53 — HIGH) while confirming clean datasets like PredEx (0.022), ILDC (0.029), and TathyaNyaya (0.031) are LOW."),
        ("Strong Agreement: ", "Our automated leakage score matches actual accuracy drops almost 1-to-1 across all 6 datasets."),
        ("Automatic Repair Works: ", "Our repair tool cleans 1,500 leaked summaries down to 0.0% rule hits while keeping 81.5% of the useful case facts."),
    ], accent=GREEN, body_size=12.5)

    # ------------------------------------------------------------------ SLIDE 10: LIVE DEMO & STATUS
    s10 = prs.slides.add_slide(blank); add_bg(s10); add_header(s10, "9. Live Project Demonstration & Current Status", "Demo Steps", 10)
    add_card(s10, 0.5, 1.2, 6.0, 5.65, "Live Demo Flow (What We Will Show Now)", [
        ("1. Start Web Server: ", "Run python -m uvicorn app.main:app --port 8000 and open localhost:8000."),
        ("2. Load Supreme Court PDF: ", "Click 'Load Sample Judgment' (shows 3 pages, 15 paragraphs, 15 detected laws)."),
        ("3. Ask a Real Question: ", "Ask about Section 65B(4) -> click [Page 2, Para 3] to jump straight to that paragraph."),
        ("4. Test Safety Refusal: ", "Ask an unrelated GST tax question -> app safely refuses with zero guessing."),
    ], accent=BLUE, body_size=13)
    add_card(s10, 6.8, 1.2, 6.0, 5.65, "Implementation Status (100% Built & Tested)", [
        ("Web Application (app/): ", "Complete and working both offline (Local Mode) and online (Groq AI)."),
        ("NyayaRAG Audit (4,770 Cases): ", "All experiments and bug fixes completed on CPU and Kaggle GPUs."),
        ("LeakAudit-LJP Tool (21,390 Cases): ", "Complete across 6 Indian legal datasets with automated reports."),
        ("Privacy Compliance: ", "All sensitive victim names/IDs are properly redacted."),
    ], accent=GREEN, body_size=13)

    # ------------------------------------------------------------------ SLIDE 11: TRL & SUBMISSION STATUS
    s11 = prs.slides.add_slide(blank); add_bg(s11); add_header(s11, "10. Technology Readiness Level (TRL) & Submissions", "Project Status", 11)
    add_card(s11, 0.5, 1.2, 12.33, 1.95, "Current Readiness: TRL 5–6 (Working Prototype Validated in Real Environment)", [
        ("Why TRL 5–6: ", "The web app and leakage-audit tool are fully integrated, tested on 21,390 real Supreme Court of India cases, and pass all automated functional and grounding checks."),
    ], accent=NAVY, body_size=13)
    add_table(s11, 0.5, 3.45, 12.33, 3.35,
              ["Submission Item", "File / Folder", "Status", "Target / Deadline"],
              [
                  ["B.Tech Project Report (First Draft)", "LawLens_SoAI191_BTech_Project_Report_Draft1.docx", "Ready (University Format)", "Submit to Guide & Vercel by 25 Dec 2026"],
                  ["Final Evaluation PPT", "LawLens_SoAI191_Final_Presentation.pptx", "Ready", "23 Dec 2026 Viva-Voce"],
                  ["Grounded Legal Q&A Web App", "app/ (FastAPI + PDF.js)", "Working Prototype", "Live Demo Today"],
                  ["Research Paper (ICAIL 2027)", "Professor_Submission/LawLens_ICAIL2027_ACM.tex", "Revised & Verified", "Conference Deadline: 28 Jan 2027"],
                  ["LeakAudit-LJP Tool (Journal Track)", "LeakAudit_LJP/", "Experiments Complete", "ESWA Journal Preparation"],
              ], font_size=11.5)

    # ------------------------------------------------------------------ SLIDE 12: CONCLUSION & FUTURE SCOPE
    s12 = prs.slides.add_slide(blank); add_bg(s12); add_header(s12, "11. Conclusion, Limitations & Future Scope", "Wrap-Up", 12)
    add_card(s12, 0.5, 1.2, 6.0, 5.65, "Conclusion & Main Takeaways", [
        ("Trustworthy Legal Q&A: ", "LawLens answers questions strictly from the uploaded judgment with 100% valid page/paragraph proof and 0% made-up answers."),
        ("Honest Court Prediction: ", "We proved that high AI scores on NyayaRAG (up to 77%) came from leaked verdict text; without the leak, true prediction is ~57%–59%."),
        ("Real-World Impact (SDG 16): ", "Helps law students, citizens, and researchers read judgments safely and build honest legal AI."),
    ], accent=NAVY, body_size=13)
    add_card(s12, 6.8, 1.2, 6.0, 5.65, "Limitations & Future Scope", [
        ("Scanned PDFs: ", "Currently needs text-based PDFs; we plan to add OCR so scanned court documents work too."),
        ("Longer Documents: ", "Adding long-document AI models so full 50-page judgments can be processed without cutting text."),
        ("Legal Expert Review: ", "Having law-degree reviewers double-check our 300-case audit sheets before final paper submission."),
    ], accent=CRIMSON, body_size=13)

    prs.save(str(OUT_PPTX))
    print(f"Saved simplified PPTX: {OUT_PPTX} ({OUT_PPTX.stat().st_size:,} bytes), slides={len(prs.slides)}")


if __name__ == "__main__":
    main()
