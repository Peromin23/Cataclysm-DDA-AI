"""Check relative links in maintained project documentation entry points."""
from pathlib import Path
import re
from urllib.parse import unquote

ROOT=Path(__file__).resolve().parents[2]
FILES=[ROOT/name for name in ("README.md","README.ru.md","CHANGELOG.md","CONTRIBUTING.md","SECURITY.md","ISSUES.md")]
FILES += [ROOT/"ai/docs"/name for name in ("README.md","INSTALLATION.md","USER_GUIDE.md","STATUS.md","RELEASE.md","ROADMAP_CURRENT.md")]
FILES += [ROOT/"ai/research/results/README.md"]
errors=[]
for path in FILES:
    raw=path.read_text(encoding="utf-8")
    for match in re.finditer(r"\[[^\]\n]*\]\(([^)\s]+)\)",raw):
        target=match.group(1).split("#",1)[0]
        if not target or re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:",target):
            continue
        if not (path.parent/unquote(target)).exists():
            errors.append(f"{path.relative_to(ROOT)}: {target}")
if errors:
    raise SystemExit("\n".join(errors))
print(f"Checked {len(FILES)} documentation entry points (relative paths only)")
