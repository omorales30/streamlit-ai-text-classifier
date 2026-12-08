"""Inventory runtime license metadata; missing metadata blocks the check."""
from importlib.metadata import metadata
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

roots = [line.strip().split("==", 1)[0] for line in Path("requirements.txt").read_text(encoding="utf-8").splitlines() if line.strip() and not line.startswith("#")]
pending, seen, missing = roots[:], set(), []
while pending:
    name = pending.pop()
    normalized = canonicalize_name(name)
    if normalized in seen:
        continue
    seen.add(normalized)
    package = metadata(name)
    expression = package.get("License-Expression")
    classifiers = [item.rsplit(" :: ", 1)[-1] for item in package.get_all("Classifier", []) if item.startswith("License ::")]
    legacy = (package.get("License") or "").strip()
    legacy = legacy if len(legacy) <= 100 and "\n" not in legacy else ""
    print(f"{normalized}=={package['Version']}: {expression or ', '.join(classifiers) or legacy or 'REVIEW_REQUIRED'}")
    if not expression and not classifiers and not legacy:
        missing.append(normalized)
    for item in package.get_all("Requires-Dist", []):
        dependency = Requirement(item)
        if dependency.marker is None or dependency.marker.evaluate({"extra": ""}):
            pending.append(dependency.name)
print("Metadata inventory is not legal clearance; review license files and notices separately.")
if missing:
    raise SystemExit("License metadata requires review for: " + ", ".join(sorted(missing)))
