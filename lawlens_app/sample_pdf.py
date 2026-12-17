"""Generate a realistic 3-page Supreme Court of India sample judgment PDF for one-click demos."""

from __future__ import annotations

import fitz  # PyMuPDF


SAMPLE_PAGES = [
    [
        "IN THE SUPREME COURT OF INDIA\nCRIMINAL APPELLATE JURISDICTION\nCRIMINAL APPEAL NO. 1428 OF 2023",
        "State of Maharashtra ... Appellant\nVersus\nArjun Deshmukh & Anr. ... Respondents",
        "1. Leave granted. This appeal arises out of the final judgment and order dated 14.09.2022 passed by the High Court of Judicature at Bombay in Criminal Appeal No. 412 of 2019, whereby the High Court acquitted the respondents of offences punishable under Section 420, Section 468, and Section 120B of the Indian Penal Code (IPC) and Section 66C of the Information Technology Act, 2000.",
        "2. Brief Facts of the Case: The complainant, a cooperative bank located in Pune, lodged First Information Report (FIR) No. 89 of 2016 alleging that between March 2015 and November 2015, Respondent No. 1, who was employed as Senior Systems Officer, conspired with Respondent No. 2 to forge digital authorization vouchers and transfer Rs. 1.84 crores into shell accounts.",
        "3. During investigation under Section 173 of the Code of Criminal Procedure (CrPC), the Cyber Crime Cell seized the primary server hard drives and obtained electronic audit logs. However, the prosecution did not produce the mandatory certificate under Section 65B(4) of the Indian Evidence Act, 1872 at the time of filing the charge-sheet, and instead tendered a belated certificate during cross-examination of PW-7.",
        "4. The Trial Court convicted both respondents under Section 420 IPC and sentenced them to rigorous imprisonment for three years with a fine of Rs. 50,000 each, relying primarily on the electronic server logs and the testimony of the bank manager (PW-2).",
    ],
    [
        "5. Issues for Consideration: The primary legal issues before this Court are: (i) whether electronic server logs admitted without a contemporaneous certificate under Section 65B(4) of the Evidence Act can sustain a conviction when the original hard disk was never examined in court; and (ii) whether independent documentary evidence proves dishonest inducement under Section 420 IPC beyond reasonable doubt.",
        "6. Submissions of the Appellant: Learned Senior Counsel appearing for the State contended that under Arjun Panditrao Khotkar v. Kailash Kushanrao Gorantyal (2020) 7 SCC 1, a Section 65B(4) certificate may be produced at any stage before the conclusion of trial, provided no prejudice is caused to the accused. It was further submitted that physical bank ledgers independently corroborated the unauthorized transfers.",
        "7. Submissions of the Respondents: Learned Counsel for the Respondents submitted that the certificate tendered by PW-7 was signed by an officer who was neither in lawful control of the server in 2015 nor responsible for its operation, thereby failing the statutory requirements of Section 65B(2) and Section 65B(4) of the Evidence Act. Furthermore, the prosecution failed to establish the chain of custody of the seized hard drives, creating a reasonable doubt under Article 21 of the Constitution.",
        "8. Legal Analysis on Electronic Evidence: Section 65B(4) of the Indian Evidence Act mandates that the certificate must identify the electronic record, describe the manner in which it was produced, give particulars of the device involved, and be signed by a person occupying a responsible official position in relation to the operation of the relevant device. While belated filing is curable in appropriate circumstances, a certificate issued by a person lacking personal knowledge of the device's operation during the relevant period cannot satisfy statutory admissibility.",
    ],
    [
        "9. Evaluation of Independent Evidence: Excluding the inadmissible electronic printouts, we have carefully scrutinized the physical clearing vouchers (Exhibits P-12 to P-19) and the testimony of PW-2 and PW-4. The handwriting expert (PW-9) categorically deposed that the signatures on Exhibits P-12 to P-19 did not match the specimen signatures of Respondent No. 1. No recovery of the allegedly siphoned funds was effected from either respondent.",
        "10. Scope of Appellate Interference Against Acquittal: It is settled law that an appellate court should not interfere with an order of acquittal merely because another view is possible, unless the findings of the High Court are perverse, ignore material evidence, or suffer from a manifest error of law. In the present record, the High Court rightly appreciated the fatal defects in the Section 65B(4) certificate and the absence of corroborative financial trail.",
        "11. Conclusion and Decision: For the foregoing reasons, we find no merit in this appeal. The judgment of the High Court of Bombay acquitting the respondents is upheld, and the appeal is hereby dismissed. Pending applications, if any, shall stand disposed of.",
        "New Delhi; October 18, 2023.  [Bench: Justice R. K. Verma and Justice S. N. Iyer]",
    ],
]


def build_sample_judgment_pdf() -> bytes:
    """Create a clean 3-page PDF in memory using PyMuPDF."""
    doc = fitz.open()
    for page_idx, paragraphs in enumerate(SAMPLE_PAGES, start=1):
        page = doc.new_page(width=595, height=842)  # A4
        y = 56
        for p_idx, text in enumerate(paragraphs):
            is_title = page_idx == 1 and p_idx == 0
            fontsize = 12 if is_title else 10.5
            rect = fitz.Rect(54, y, 541, 790)
            rc = page.insert_textbox(
                rect,
                text,
                fontsize=fontsize,
                fontname="helv",
                align=fitz.TEXT_ALIGN_CENTER if is_title else fitz.TEXT_ALIGN_LEFT,
            )
            # Estimate consumed height cleanly
            lines = max(1, len(text) // 78 + text.count("\n") + 1)
            used_h = lines * (fontsize * 1.42) + 14
            if rc < 0:
                used_h += 24
            y += used_h
        # Page footer
        page.insert_text((275, 815), f"Page {page_idx} of {len(SAMPLE_PAGES)}", fontsize=9, fontname="helv")

    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes
