"""CLI entry point — builds the full report, a single section, or one file."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from engine import config, md_to_docx
from engine.manifest import build_manifest
from engine.sections.base import Section
from engine.styles import new_document


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="report-build",
        description="Render the T-AIA-902 report to a DOCX file.",
    )
    parser.add_argument(
        "--only",
        metavar="KEY",
        help=(
            "Render only the section with this key (e.g. lockdown). "
            "Writes a standalone preview DOCX; useful while iterating."
        ),
    )
    parser.add_argument(
        "--file",
        metavar="MD",
        help=(
            "Render a single arbitrary markdown file (outside the manifest) "
            "to a standalone DOCX. Useful for testing the renderer."
        ),
    )
    parser.add_argument(
        "--output",
        metavar="PATH",
        help=(
            "Override the output path. Defaults to build/report.docx for full "
            "builds, build/_section_<KEY>.docx with --only, or "
            "build/_file_<name>.docx with --file."
        ),
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List the section keys in render order and exit.",
    )
    parser.add_argument(
        "--no-figures",
        action="store_true",
        help="Skip regenerating terminal-source figures before rendering.",
    )
    args = parser.parse_args(argv)

    sections = build_manifest()

    if args.list:
        for section in sections:
            print(f"{section.key:20s} {type(section).__name__}")
        return 0

    config.BUILD_DIR.mkdir(parents=True, exist_ok=True)

    # Regenerate figures: terminal captures (figures/src/*.txt) + diagrams.
    if not args.no_figures:
        from engine.assets import diagrams, terminal_png

        for path in terminal_png.render_all():
            print(f"[figures] {path.name}")
        for path in diagrams.render_all():
            print(f"[diagram] {path.name}")

    if args.file:
        return _build_file(args.file, args.output)
    if args.only:
        return _build_single(sections, args.only, args.output)
    return _build_full(sections, args.output)


def _build_full(sections: list[Section], output: str | None) -> int:
    output_path = Path(output) if output else config.BUILD_DIR / config.FINAL_DOCX_NAME
    document = new_document()
    for section in sections:
        print(f"[render] {section.key}")
        section.render(document)
    document.core_properties.author = config.AUTHORS
    document.core_properties.title = config.TITLE
    document.save(output_path)
    print(f"[done] {output_path}")
    return 0


def _build_single(sections: list[Section], key: str, output: str | None) -> int:
    matches = [s for s in sections if s.key == key]
    if not matches:
        available = ", ".join(s.key for s in sections)
        print(
            f"error: unknown section {key!r}. Available: {available}",
            file=sys.stderr,
        )
        return 2
    section = matches[0]

    output_path = Path(output) if output else config.BUILD_DIR / f"_section_{key}.docx"
    document = new_document()
    section.render(document)
    document.core_properties.author = config.AUTHORS
    document.core_properties.title = f"{config.TITLE} · section {key}"
    document.save(output_path)
    print(f"[done] {output_path}")
    return 0


def _build_file(md_path_str: str, output: str | None) -> int:
    md_path = Path(md_path_str)
    if not md_path.exists():
        print(f"error: no such file: {md_path}", file=sys.stderr)
        return 2

    output_path = (
        Path(output) if output else config.BUILD_DIR / f"_file_{md_path.stem}.docx"
    )
    document = new_document()
    md_to_docx.render_markdown(document, md_path.read_text(encoding="utf-8"))
    document.core_properties.author = config.AUTHORS
    document.core_properties.title = f"{config.TITLE} · file {md_path.name}"
    document.save(output_path)
    print(f"[done] {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
