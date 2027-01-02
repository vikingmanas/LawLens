"""
verify_all_live.py
------------------
Run this single command inside VS Code in front of Sir:
    python facts/verify_all_live.py

It refreshes the `facts/` proof folder from raw outputs and runs the complete live
terminal verification across Section 3, Table 3, Section 8, Table 4, Table 5,
the 14/14 LawLens comparison, and live CPU Stage B1 inference.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

FACTS_DIR = Path(__file__).resolve().parent
ROOT = FACTS_DIR.parent


def main() -> None:
    subprocess.run([sys.executable, str(FACTS_DIR / "build_facts_folder.py")], check=True)
    subprocess.run([sys.executable, str(ROOT / "NyayaRAG_Reproduction" / "live_professor_demo.py")], check=True)


if __name__ == "__main__":
    main()
