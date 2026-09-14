#!/usr/bin/env python3
"""Validate cross-skill interface consistency.

Checks:
  1. SKILL.md frontmatter name matches parent directory
  2. Sub-skill names in cuda-optimizer match actual skill names
  3. Bottleneck type names consistent across optimizer, analyzer, generator
  4. All ../ relative paths in SKILL.md files resolve
  5. Every skill the optimizer references exists
  6. File-count claims in search guides / cuda-knowledge SKILL.md match the
     filesystem (per-API totals, "N files" body claims, structure-tree
     "# N files" comments, "`dir/` (N files)" sub-counts)
  7. Doc files/dirs referenced by search-guide structure trees and backticked
     paths in guides + SKILL.md actually exist
     (version strings and dates are NOT verifiable against the filesystem)

Usage: python3 scripts/check_skills.py
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKILLS_DIR = ROOT / "skills"
REFS_DIR = SKILLS_DIR / "cuda-knowledge" / "references"

# search guide -> doc directory it describes
GUIDE_DOCS = {
    "ptx-isa.md": "ptx-docs",
    "cuda-runtime.md": "cuda-runtime-docs",
    "cuda-driver.md": "cuda-driver-docs",
    "cuda-math.md": "cuda-math-docs",
    "cublas.md": "cublas-docs",
    "nccl.md": "nccl-docs",
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def parse_frontmatter(path: Path) -> dict:
    """Extract name and description from YAML frontmatter."""
    text = path.read_text()
    m = re.search(r"^---\s*\n(.*?)\n---", text, re.DOTALL)
    if not m:
        return {}
    fm = {}
    for line in m.group(1).split("\n"):
        kv = re.match(r"(\w+):\s*(.*)", line)
        if kv:
            fm[kv.group(1)] = kv.group(2).strip().strip('"')
    return fm


def find_skill_dirs() -> list[Path]:
    return sorted(d for d in SKILLS_DIR.iterdir() if d.is_dir() and (d / "SKILL.md").exists())


def extract_bottleneck_types(text: str) -> set[str]:
    """Extract bottleneck type names like DRAM_MEMORY_BOUND from text."""
    return set(re.findall(r'\b(?:DRAM_MEMORY_BOUND|L1_PRESSURE_BOUND|LATENCY_BOUND'
                          r'|COMPUTE_BOUND|OCCUPANCY_BOUND|MIXED_BOUND)\b', text))


def extract_subskill_names(text: str) -> set[str]:
    """Extract skill names referenced by cuda-optimizer as sub-skills to call."""
    # Match skill names that look like 'cuda-code-generator', 'kernel-benchmarker', etc.
    # in the dependency table or calling specifications
    names = set()
    # Find in table cells: | `kernel-benchmarker` | or `cuda-code-generator`
    for m in re.finditer(r'`(cuda-code-generator|kernel-benchmarker|ncu-rep-analyzer|cuda-samples|cuda-knowledge|cuda-optimizer)`', text):
        names.add(m.group(1))
    return names


def extract_relative_paths(text: str, source_file: Path) -> list[str]:
    """Extract '../xxx' relative paths from markdown links."""
    # Match `../dir/file.md` or `../dir/` in markdown links/backticks
    paths = re.findall(r'`(\.\.[\w\-/]+\.?\w*)`', text)
    # Also catch paths mentioned in prose like `../cuda-knowledge/references/`
    paths += re.findall(r'(\.\./[\w\-]+/[\w\-/]+)', text)
    return [p.rstrip('/') for p in paths]


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------

def check_frontmatter_names(skill_dirs: list[Path]) -> list[str]:
    errors = []
    for d in skill_dirs:
        fm = parse_frontmatter(d / "SKILL.md")
        name = fm.get("name", "")
        if name != d.name:
            errors.append(f"{d.name}/SKILL.md: name '{name}' != dir '{d.name}'")
    return errors


def check_subskill_names(skill_dirs: list[Path]) -> list[str]:
    errors = []
    all_names = {d.name for d in skill_dirs}

    optim_path = SKILLS_DIR / "cuda-optimizer" / "SKILL.md"
    if not optim_path.exists():
        return ["cuda-optimizer/SKILL.md not found"]

    text = optim_path.read_text()
    # Extract the sub-skills the optimizer explicitly calls
    referenced = extract_subskill_names(text)

    # The optimizer orchestrates three action skills (knowledge bases are
    # referenced by the action skills themselves, not by the optimizer)
    expected = {"cuda-code-generator", "kernel-benchmarker", "ncu-rep-analyzer"}

    missing = expected - referenced
    unknown = referenced - all_names

    if missing:
        errors.append(f"cuda-optimizer missing references to: {missing}")
    if unknown:
        errors.append(f"cuda-optimizer references unknown skills: {unknown}")

    # Also check that referenced skills actually exist
    for ref in referenced:
        if ref != "cuda-optimizer" and ref not in all_names:
            errors.append(f"cuda-optimizer references '{ref}' which has no SKILL.md")

    return errors


def check_bottleneck_types() -> list[str]:
    errors = []
    files = {
        "optimizer": SKILLS_DIR / "cuda-optimizer" / "SKILL.md",
        "analyzer": SKILLS_DIR / "ncu-rep-analyzer" / "SKILL.md",
        "generator": SKILLS_DIR / "cuda-code-generator" / "SKILL.md",
    }

    types = {}
    for key, path in files.items():
        if not path.exists():
            errors.append(f"{key}: {path} not found")
            return errors
        types[key] = extract_bottleneck_types(path.read_text())

    # The analyzer defines the canonical set; others should be subsets
    canonical = types["analyzer"]
    for key in ("optimizer", "generator"):
        missing_in = canonical - types[key]
        extra_in = types[key] - canonical
        if missing_in:
            errors.append(
                f"bottleneck types in analyzer but missing from {key}: {missing_in}"
            )
        if extra_in:
            errors.append(
                f"bottleneck types in {key} but not in analyzer: {extra_in}"
            )

    return errors


def check_relative_paths() -> list[str]:
    errors = []
    for skill_dir in find_skill_dirs():
        skill_md = skill_dir / "SKILL.md"
        text = skill_md.read_text()
        paths = extract_relative_paths(text, skill_md)
        for p in paths:
            resolved = (skill_dir / p).resolve()
            # Try adding .md extension if the bare path doesn't exist
            if not resolved.exists() and not resolved.suffix:
                resolved_md = Path(str(resolved) + ".md")
                if resolved_md.exists():
                    continue
            if not resolved.exists():
                errors.append(
                    f"{skill_dir.name}/SKILL.md: '../{p}' → not found"
                )
    return errors


def check_cross_reference_consistency() -> list[str]:
    """Verify cuda-code-generator's mandatory requirement references are consistent."""
    errors = []
    gen_path = SKILLS_DIR / "cuda-code-generator" / "SKILL.md"
    if not gen_path.exists():
        return errors

    text = gen_path.read_text()

    # Check references to cuda-knowledge and cuda-samples
    if "../cuda-knowledge/references/" not in text:
        errors.append("cuda-code-generator missing reference to ../cuda-knowledge/references/")
    if "../cuda-samples/" not in text:
        errors.append("cuda-code-generator missing reference to ../cuda-samples/")

    # Check ncu-rep-analyzer references
    an_path = SKILLS_DIR / "ncu-rep-analyzer" / "SKILL.md"
    if an_path.exists():
        an_text = an_path.read_text()
        if "../cuda-knowledge/references/performance-traps.md" not in an_text:
            errors.append("ncu-rep-analyzer missing reference to performance-traps.md")
        if "../cuda-knowledge/references/ncu-guide.md" not in an_text:
            errors.append("ncu-rep-analyzer missing reference to ncu-guide.md")

    # Check kernel-benchmarker references
    kb_path = SKILLS_DIR / "kernel-benchmarker" / "SKILL.md"
    if kb_path.exists():
        kb_text = kb_path.read_text()
        if "benchmark.py" not in kb_text:
            errors.append("kernel-benchmarker missing reference to benchmark.py")

    return errors


# ---------------------------------------------------------------------------
# Search-guide claim checks (counts + references)
# ---------------------------------------------------------------------------

def _count_md(d: Path) -> int:
    return len(list(d.rglob("*.md"))) if d.is_dir() else -1


def _check_count_claims(label: str, text: str, docs_dir: Path, errors: list[str]) -> None:
    """Verify every recognizable file-count claim in `text` against `docs_dir`."""
    total = _count_md(docs_dir)
    subdir_counts = {
        d.name: _count_md(d) for d in docs_dir.iterdir() if d.is_dir()
    } if docs_dir.is_dir() else {}

    def err(claim: str, actual: int, what: str):
        errors.append(f"{label}: claims {claim} but {what} has {actual}")

    # "✅ 870 files organized by chapter/topic" and "✅ 45 files: ..."
    for m in re.finditer(r'✅ (\d+) files[:\s]', text):
        if int(m.group(1)) != total:
            err(f"{m.group(1)} files", total, f"{docs_dir.name} total")

    # "**Files**: 357 files across 8 chapters"
    for m in re.finditer(r'\*\*Files\*\*: (\d+) files across (\d+) chapters', text):
        if int(m.group(1)) != total:
            err(f"{m.group(1)} files", total, f"{docs_dir.name} total")
        chapters = len([d for d in docs_dir.iterdir() if d.is_dir()])
        if int(m.group(2)) != chapters:
            err(f"{m.group(2)} chapters", chapters, f"{docs_dir.name}")

    # "14 modules + 30 data structures" (TOC lines and **Files** lines)
    for m in re.finditer(r'(\d+) modules \+ (\d+) data structures', text):
        for claimed, name in ((int(m.group(1)), "modules"), (int(m.group(2)), "data-structures")):
            actual = subdir_counts.get(name, -1)
            if actual >= 0 and claimed != actual:
                err(f"{claimed} {name}", actual, f"{docs_dir.name}/{name}")

    # Structure-tree comments: "├── data-structures/   # 30 files" and
    # "├── 9-instruction-set/ # Complete instruction reference (475 files!)"
    for line in text.splitlines():
        m = re.match(r'(?:│\s{3})*[├└]──\s+([\w\-.]+)(/)?\s*#.*?(\d+) files', line)
        if not m:
            continue
        name = m.group(1)
        actual = subdir_counts.get(name, -1)
        if actual >= 0 and int(m.group(3)) != actual:
            err(f"{m.group(3)} files in {name}/", actual, f"{docs_dir.name}/{name}")

    # "`modules/` (14 files)" sub-counts in SKILL.md per-API blocks
    for m in re.finditer(r'`([\w\-/]+)/`\s*\((\d+) files', text):
        name = m.group(1).rstrip('/').split('/')[-1]
        actual = subdir_counts.get(name, -1)
        if actual >= 0 and int(m.group(2)) != actual:
            err(f"{m.group(2)} files in {name}/", actual, f"{docs_dir.name}/{name}")


def _check_tree_and_backtick_refs(label: str, text: str, docs_dir: Path,
                                  errors: list[str]) -> None:
    """Every doc file/dir named in structure trees or backticked paths exists."""
    DOC_PREFIXES = ("modules/", "data-structures/", "usage/", "api/",
                    "nccl4py/", "troubleshooting/")

    # 1) Structure-tree entries (```text blocks): track nesting via '│   ' depth
    stack: list[str] = []
    for line in text.splitlines():
        m = re.match(r'^((?:│\s{3})*)[├└]──\s+([\w\-.][\w\-./\*]*)', line)
        if not m:
            continue
        depth = len(m.group(1)) // 4
        name = m.group(2)
        if '*' in name or not name.strip('.'):  # globs (9.7.1-*) and ellipsis (...)
            continue
        stack = stack[:depth]
        rel = "/".join(stack + [name.rstrip('/')])
        if not (docs_dir / rel).exists():
            errors.append(f"{label}: tree entry '{rel}' not found in {docs_dir.name}/")
        if name.endswith('/'):
            stack.append(name.rstrip('/'))

    # 2) Backticked doc paths in prose (e.g. `modules/group__x.md`,
    #    `ptx-docs/9-instruction-set/...`, `2-using-the-cublas-api/2.7-*.md`)
    for ref in set(re.findall(r'`([A-Za-z0-9_\-./]+\.md)`', text)):
        if not (ref.startswith(DOC_PREFIXES) or re.match(r'^\d[\w\-]*/', ref)
                or re.match(r'^[\w\-]+-docs/', ref)):
            continue
        rel = re.sub(r'^[\w\-]+-docs/', '', ref)
        if '*' in rel:  # glob in examples
            continue
        if not (docs_dir / rel).exists():
            errors.append(f"{label}: referenced '{ref}' not found in {docs_dir.name}/")


def check_guide_claims() -> list[str]:
    """Validate count claims and doc references in search guides + SKILL.md."""
    errors: list[str] = []

    for guide, docs in GUIDE_DOCS.items():
        guide_path = REFS_DIR / guide
        docs_dir = REFS_DIR / docs
        if not guide_path.exists():
            errors.append(f"{guide}: guide file not found")
            continue
        text = guide_path.read_text()
        _check_count_claims(guide, text, docs_dir, errors)
        _check_tree_and_backtick_refs(guide, text, docs_dir, errors)

    # cuda-knowledge/SKILL.md: per-API blocks bind claims to one docs dir
    skill_path = SKILLS_DIR / "cuda-knowledge" / "SKILL.md"
    if skill_path.exists():
        text = skill_path.read_text()
        current: list[str] = []  # lines of the current per-API block
        current_dir: Path | None = None
        for line in text.splitlines() + ["**END** — `references/x-docs/`"]:
            m = re.match(r'\*\*.+?\*\* — `references/([\w\-]+)-docs/`', line)
            if m or line.startswith("**END**"):
                if current_dir is not None:
                    block = "\n".join(current)
                    _check_count_claims("SKILL.md", block, current_dir, errors)
                    _check_tree_and_backtick_refs("SKILL.md", block, current_dir, errors)
                current_dir = (REFS_DIR / f"{m.group(1)}-docs") if m else None
                current = []
            elif current_dir is not None:
                current.append(line)

    return errors


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    skill_dirs = find_skill_dirs()
    if len(skill_dirs) < 6:
        print(f"WARNING: only {len(skill_dirs)} skills found (expected >= 6)")

    checks = [
        ("Frontmatter names", check_frontmatter_names(skill_dirs)),
        ("Sub-skill references", check_subskill_names(skill_dirs)),
        ("Bottleneck type consistency", check_bottleneck_types()),
        ("Cross-skill paths", check_relative_paths()),
        ("Cross-reference consistency", check_cross_reference_consistency()),
        ("Search guide claims & references", check_guide_claims()),
    ]

    total_errors = 0
    for label, errors in checks:
        print(f"\n=== {label} ===")
        if errors:
            for e in errors:
                print(f"  ✗ {e}")
            total_errors += len(errors)
        else:
            print("  ✓ All OK")

    print(f"\n{'='*60}")
    if total_errors == 0:
        print("All skill interfaces consistent ✓")
    else:
        print(f"{total_errors} issue(s) found ✗")
    return 1 if total_errors > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
