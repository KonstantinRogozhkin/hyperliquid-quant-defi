"""Regression checks for workspace skills (.agents/skills/), README links, and Wiki integrity."""

from __future__ import annotations

from pathlib import Path
import re

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_SKILLS = {
    "hl-mm-and-microstructure",
    "hl-carry-hip3-and-boros",
    "hl-live-desk-and-observability",
    "hl-pr-release-and-dokploy",
}


def test_workspace_skills_have_valid_frontmatter_and_concise_size() -> None:
    skills_root = REPO_ROOT / ".agents" / "skills"
    assert skills_root.is_dir(), ".agents/skills directory must exist"
    found = {p.name for p in skills_root.iterdir() if p.is_dir()}
    assert EXPECTED_SKILLS.issubset(found)

    for skill_name in sorted(EXPECTED_SKILLS):
        skill_md = skills_root / skill_name / "SKILL.md"
        assert skill_md.is_file(), f"Missing {skill_md}"
        text = skill_md.read_text(encoding="utf-8")
        assert text.startswith("---\n"), f"{skill_md} must start with YAML frontmatter"
        _, fm_raw, body = text.split("---", 2)
        meta = yaml.safe_load(fm_raw)
        assert isinstance(meta, dict)
        assert meta.get("name") == skill_name
        desc = str(meta.get("description") or "").strip()
        assert len(desc) >= 40, f"{skill_name} description too short"
        assert len(body.strip()) >= 200
        assert len(text.splitlines()) <= 200, f"{skill_name} SKILL.md should stay concise for progressive disclosure"


def test_readme_local_links_and_hero_svg_exist() -> None:
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    hero = REPO_ROOT / "assets" / "readme" / "hero.svg"
    assert hero.is_file()
    svg_text = hero.read_text(encoding="utf-8")
    assert "<title" in svg_text and "<desc" in svg_text and 'viewBox="0 0 1200' in svg_text

    # Check markdown and href local relative links
    md_targets = re.findall(r"\]\((?!https?://|mailto:|#)([^)]+)\)", readme)
    html_targets = re.findall(r'(?:href|src)="(?!https?://|mailto:|#)([^"]+)"', readme)
    for rel in md_targets + html_targets:
        clean = rel.split("#", 1)[0].strip()
        if not clean:
            continue
        assert (REPO_ROOT / clean).exists(), f"Broken README relative link: {rel}"


def test_wiki_sidebar_and_home_links_resolve() -> None:
    wiki_dir = REPO_ROOT / "docs" / "wiki"
    for idx_name in ("_Sidebar.md", "Home.md"):
        content = (wiki_dir / idx_name).read_text(encoding="utf-8")
        for target in re.findall(r"\]\((?!https?://|#)([A-Za-z0-9_-]+)\)", content):
            assert (wiki_dir / f"{target}.md").is_file(), f"Broken Wiki page link {target!r} in {idx_name}"
