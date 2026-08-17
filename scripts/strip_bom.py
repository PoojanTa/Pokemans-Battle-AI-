"""Strip UTF-8 BOMs from agent sources.

Kaggle exec()s main.py; a leading U+FEFF is a SyntaxError there even though a
normal `import` would tolerate it. PowerShell's `Set-Content -Encoding utf8`
writes one, so any agent variant generated that way must be cleaned.
"""
from __future__ import annotations

import glob
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def main() -> int:
    patterns = sys.argv[1:] or [os.path.join(ROOT, "agents", "*", "main.py")]
    fixed = 0
    checked = 0
    for pat in patterns:
        for path in glob.glob(pat):
            checked += 1
            with open(path, "rb") as f:
                data = f.read()
            if data.startswith(b"\xef\xbb\xbf"):
                with open(path, "wb") as f:
                    f.write(data[3:])
                print(f"stripped BOM: {path}")
                fixed += 1
    print(f"checked {checked} file(s), stripped {fixed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
