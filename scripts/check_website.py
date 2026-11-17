#!/usr/bin/env python3
"""Check documentation source coverage and local links without extra packages.

The source check is intentionally small: it catches missing operation modules,
missing topic entries, broken page links, sidebar targets, and unlinked Rust
type references in prose. Source line anchors are checked against local files. The HTML
check verifies local link targets/assets after Quarto renders. External URLs and
HTML anchor fragments are left for the editorial cross-reference pass.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "website"


def local_target(raw: str) -> str | None:
    url = urlsplit(raw)
    if url.scheme or url.netloc or not url.path:
        return None
    return unquote(url.path)


def without_code(text: str) -> str:
    return re.sub(r"^(`{3,}|~{3,}).*?^\1\s*$", "", text, flags=re.M | re.S)


def public_type_names() -> set[str]:
    """Library-defined types whose prose mentions must link to implementation."""
    names: set[str] = set()
    declaration = re.compile(
        r"^\s*pub(?:\([^)]*\))?\s+(?:unsafe\s+)?(?:struct|enum|trait|type)\s+(\w+)",
        re.M,
    )
    for source in (ROOT / "src").rglob("*.rs"):
        if source.name.endswith("tests.rs") or "tests" in source.parts:
            continue
        names.update(declaration.findall(source.read_text()))
    return names


def unlinked_types(text: str, known_types: set[str]) -> list[tuple[int, str]]:
    # Preserve line numbers while masking fenced code and existing Markdown links.
    def mask(match: re.Match[str]) -> str:
        return "".join("\n" if c == "\n" else " " for c in match.group())

    prose = re.sub(r"^(`{3,}|~{3,}).*?^\1\s*$", mask, text, flags=re.M | re.S)
    prose = re.sub(r"!?\[[^\]]*\]\([^)]*\)", mask, prose)
    missing: list[tuple[int, str]] = []
    for match in re.finditer(r"(?<!`)`([^`\n]+)`(?!`)", prose):
        # The first capitalized path segment identifies the type, rather than a
        # variant with a coincidentally identical name (e.g. Frame::Source).
        identifiers = re.findall(r"(?:^|::)([A-Z][A-Za-z0-9_]*)", match.group(1))
        if identifiers and identifiers[0] in known_types:
            missing.append((prose.count("\n", 0, match.start()) + 1, match.group(1)))
    return missing


def check_sources() -> tuple[list[str], int]:
    errors: list[str] = []
    inventory = json.loads((SITE / "operations/inventory.json").read_text())
    declared = set(re.findall(r"^pub\s+mod\s+(\w+)\s*[;{]", (ROOT / "src/ops/mod.rs").read_text(), re.M))
    mapped = set(inventory["ops"])
    for name in sorted(declared - mapped):
        errors.append(f"operation module missing from inventory: {name}")
    for name in sorted(mapped - declared):
        errors.append(f"inventory names an absent operation module: {name}")
    for group in ("ops", "additional"):
        for name, topic in inventory.get(group, {}).items():
            page = SITE / "operations" / topic
            if not page.is_file():
                errors.append(f"{name}: missing topic page {topic}")
            elif not re.search(r"\b" + re.escape(name) + r"\b", page.read_text()):
                errors.append(f"{name}: topic {topic} never mentions module")
            source = ROOT / "src" / ("ops" if group == "ops" else "") / f"{name}.rs"
            package = source.with_suffix("") / "mod.rs"
            if not source.is_file() and not package.is_file():
                errors.append(f"{name}: inventory has no matching source file")
    index = (SITE / "operations/index.qmd").read_text()
    for name in sorted(declared):
        if f"ops::{name}`" not in index:
            errors.append(f"operation module missing from public index: {name}")
    known_types = public_type_names()
    pages = sorted(SITE.rglob("*.qmd"))
    for page in pages:
        text = page.read_text()
        for line, symbol in unlinked_types(text, known_types):
            errors.append(f"{page.relative_to(ROOT)}:{line}: Rust type reference needs a source link: {symbol}")
        if not re.match(r"\A---\s*\ntitle:", text):
            errors.append(f"{page.relative_to(ROOT)}: missing title front matter")
        for diagram in re.findall(r"```\{mermaid\}\n(.*?)```", text, re.S):
            if re.search(r"^#\|", diagram, re.M):
                errors.append(f"{page.relative_to(ROOT)}: Mermaid options must use %%|, not #|")
        for match in re.finditer(r"!?\[[^\]]*\]\(([^\s)]+)(?:\s+[^)]*)?\)", without_code(text)):
            raw = match.group(1).strip("<>")
            repo_prefix = "https://github.com/henriksson-lab/blockflow/"
            if raw.startswith(repo_prefix):
                parts = urlsplit(raw).path.split("/")
                if len(parts) > 5 and parts[3] in ("blob", "tree") and parts[4] == "main":
                    repo_path = ROOT / unquote("/".join(parts[5:]))
                    if not repo_path.exists():
                        errors.append(f"{page.relative_to(ROOT)}: repository target absent: {raw}")
                    elif repo_path.is_file():
                        fragment = urlsplit(raw).fragment
                        anchor = re.fullmatch(r"L(\d+)(?:-L(\d+))?", fragment)
                        if anchor:
                            last = int(anchor.group(2) or anchor.group(1))
                            if int(anchor.group(1)) < 1 or last > len(repo_path.read_text().splitlines()):
                                errors.append(f"{page.relative_to(ROOT)}: source line anchor outside file: {raw}")
            target = local_target(raw)
            if target is None:
                continue
            resolved = SITE / target.lstrip("/") if target.startswith("/") else page.parent / target
            if not resolved.exists():
                errors.append(f"{page.relative_to(ROOT)}: missing link {target}")
    config = (SITE / "_quarto.yml").read_text()
    for target in re.findall(r"(?:href:\s*|^\s*-\s+)([\w/-]+\.qmd)\s*$", config, re.M):
        if not (SITE / target).is_file():
            errors.append(f"sidebar target missing: {target}")
    return errors, len(declared)


class Links(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        for key, value in attrs:
            if value and key in ("href", "src", "poster"):
                self.links.append(value)


def check_html(directory: Path) -> tuple[list[str], int]:
    errors: list[str] = []
    pages = sorted(directory.rglob("*.html"))
    if not pages:
        return [f"no rendered HTML found in {directory}"], 0
    for page in pages:
        parser = Links()
        parser.feed(page.read_text())
        for raw in parser.links:
            target = local_target(raw)
            if target is None:
                continue
            if target.startswith("/"):
                # GitHub project Pages can include the configured /blockflow/ prefix.
                relative = target.removeprefix("/blockflow/").lstrip("/")
                resolved = directory / relative
            else:
                resolved = page.parent / target
            if not resolved.exists():
                errors.append(f"{page.relative_to(directory)}: missing rendered target {target}")
    for stylesheet in directory.rglob("*.css"):
        for raw in re.findall(r"url\(\s*([^)]*?)\s*\)", stylesheet.read_text()):
            target = local_target(raw.strip("\"'"))
            if target is not None and not (stylesheet.parent / target).exists():
                errors.append(f"{stylesheet.relative_to(directory)}: missing CSS asset {target}")
    return sorted(set(errors)), len(pages)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--html", type=Path, help="also check a rendered output directory")
    args = parser.parse_args()
    try:
        errors, count = check_sources()
    except (OSError, ValueError, KeyError) as exc:
        print(f"website source check failed: {exc}", file=sys.stderr)
        return 1
    print(f"Checked source pages and coverage of {count} public operation modules.")
    if args.html:
        html_errors, html_count = check_html(args.html.resolve())
        errors.extend(html_errors)
        print(f"Checked local targets in {html_count} rendered HTML pages.")
    for error in errors:
        print(error, file=sys.stderr)
    return bool(errors)


if __name__ == "__main__":
    sys.exit(main())
