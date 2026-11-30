#!/usr/bin/env python3
"""
Builds submission.zip from your bot folder -- the right way -- and validates it.

  python make_submission.py               # zips my_bot/ into submission.zip, then validates
  python make_submission.py path/to/bot   # zip a different folder
  python make_submission.py --round 3 --variant threecheck   # finals: validate under the new rules

The zip contains the CONTENTS of the folder (bot.py at the top level),
without caches or hidden files. Upload the resulting submission.zip on the
Google Form. Remember: only ONE submission per team.
"""

import subprocess
import sys
import zipfile
from pathlib import Path

KIT = Path(__file__).resolve().parent
SKIP_PARTS = {"__pycache__", ".git", ".ipynb_checkpoints", ".DS_Store", "__MACOSX", "venv", ".venv"}


def main():
    # A folder may come first; options (e.g. --round 3 --variant threecheck) are passed to validate.py.
    args = sys.argv[1:]
    folder_arg = args.pop(0) if args and not args[0].startswith("-") else KIT / "my_bot"
    folder = Path(folder_arg).resolve()
    out = Path.cwd() / "submission.zip"

    if not (folder / "bot.py").is_file():
        sys.exit(f"ERROR: {folder} has no bot.py")

    files = sorted(
        p for p in folder.rglob("*")
        if p.is_file()
        and not SKIP_PARTS & set(p.relative_to(folder).parts)
        and not p.name.startswith(".")
        and p.suffix != ".pyc"
    )
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, p.relative_to(folder).as_posix())

    print(f"Created {out.name} with {len(files)} file(s):")
    for p in files:
        print("  ", p.relative_to(folder).as_posix())
    print(f"Size: {out.stat().st_size / 1024:.0f} KB\n")
    print("Now validating it exactly as the arena will run it...\n")

    code = subprocess.call([sys.executable, str(KIT / "validate.py"), str(out), *args])
    if code == 0:
        print("\nUpload submission.zip on the Google Form. You only get ONE submission per team.")
    sys.exit(code)


if __name__ == "__main__":
    main()
