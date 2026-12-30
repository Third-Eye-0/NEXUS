"""Fail if a file tracked by git is not mentioned in MANUAL.md.
Generated files may be covered by a pattern in the manual, such as `results/*/tables/*.csv`."""
import re
import subprocess
import sys
from fnmatch import fnmatch
from common import ROOT

manual = (ROOT / "MANUAL.md").read_text()
patterns = set(re.findall(r"`([^`\s]+)`", manual))
files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split("\n")
missing = [f for f in files if f and not any(f == p or ("*" in p and fnmatch(f, p)) for p in patterns)]
print(f"{len([f for f in files if f])} tracked files, {len(missing)} missing from MANUAL.md")
print("\n".join(missing))
sys.exit(bool(missing))
