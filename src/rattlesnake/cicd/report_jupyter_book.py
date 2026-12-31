#!/usr/bin/env python3
"""
Jupyter Book Metadata Generator

This module updates the Jupyter Book configuration file (myst.yml) with
CI/CD metadata (timestamp, branch, commit hash). It writes the metadata in
two places: a block in the primary sidebar footer, and a one-line footer at
the bottom of every page.
"""

import argparse
import html

from rattlesnake.cicd.utilities import (
    ReportMetadata,
    add_common_args,
    get_multiline_timestamp,
    report_cli_entrypoint,
)


def generate_footer(metadata: ReportMetadata) -> str:
    """
    Construct the metadata block for myst.yml.

    Args:
        metadata: CI/CD metadata

    Returns:
        Formatted HTML/Markdown string for the footer
    """
    github_url = f"https://github.com/{metadata.github_repo}"
    run_url = f"{github_url}/actions/runs/{metadata.run_id}"
    commit_url = f"{github_url}/commit/{metadata.github_sha}"

    ts_lines = get_multiline_timestamp(metadata.timestamp)
    indent = "      "

    return (
        f'{indent}<div style="font-size: 0.7em;">\n'
        f"{indent}{ts_lines[0]}<br>\n"
        f"{indent}&nbsp;&nbsp;{ts_lines[1]}<br>\n"
        f"{indent}&nbsp;&nbsp;{ts_lines[2]}<br>\n"
        f"{indent}&nbsp;&nbsp;{ts_lines[3]}<br>\n"
        f"{indent}&nbsp;&nbsp;{ts_lines[4]}<br>\n"
        f'{indent}Run ID: <a href="{run_url}">{metadata.run_id}</a><br>\n'
        # Branch is deliberately plain text, not a link to .../tree/{ref_name}.
        # A feature branch is often deleted right after its PR merges, and
        # docs_ui_generate alone takes ~25 minutes, so the strict build's own
        # link checker can lose that race and fail on a now-dead branch URL.
        # main/dev persist, but the footer has no way to tell which case it's
        # in, so treat every branch as ephemeral. The commit link below is
        # stable: GitHub keeps a commit's page reachable by SHA independent
        # of whether the branch that pointed to it still exists.
        f"{indent}Branch: {metadata.ref_name}<br>\n"
        f'{indent}Commit: <a href="{commit_url}">{metadata.github_sha[:7]}</a><br>\n'
        f"{indent}</div>\n"
        f"\n"
    )


def page_footer_generate(*, metadata: ReportMetadata) -> str:
    """
    Construct the page footer for the ``footer`` part of myst.yml.

    The footer reads "Generated <time> from <branch> at commit <sha>." It
    matches the build footer of the dictk user guide and API docs. The
    branch is plain text, not a link, for the reason given in
    `generate_footer`.

    Parameters
    ----------
    metadata : ReportMetadata
        CI/CD metadata.

    Returns
    -------
    str
        The footer as one HTML line, indented for the ``footer: |`` block.
    """
    commit_url = (
        f"https://github.com/{metadata.github_repo}/commit/{metadata.github_sha}"
    )
    utc = get_multiline_timestamp(metadata.timestamp)[1]
    return (
        '      <div style="font-size: 0.9em; opacity: 0.75;">'
        f"Generated {utc} from <code>{html.escape(metadata.ref_name)}</code>"
        f' at commit <a href="{html.escape(commit_url)}">'
        f"<code>{html.escape(metadata.github_sha[:7])}</code></a>.</div>\n"
    )


def page_footer_write(*, myst_file: str, footer: str) -> None:
    """
    Replace the body of the ``footer: |`` part in myst.yml.

    The committed body is a placeholder that reads "Local build." This
    replaces every line of that body with ``footer``.

    Parameters
    ----------
    myst_file : str
        Path to myst.yml.
    footer : str
        The new body, indented for the ``footer: |`` block.
    """
    with open(myst_file, "r", encoding="utf-8") as f:
        lines = f.readlines()

    new_lines: list[str] = []
    in_footer = False
    footer_updated = False

    for line in lines:
        if in_footer:
            if line.startswith("      ") or not line.strip():
                continue
            in_footer = False
        if line.strip() == "footer: |":
            new_lines.append(line)
            new_lines.append(footer)
            in_footer = True
            footer_updated = True
            continue
        new_lines.append(line)

    if not footer_updated:
        print("Warning: 'footer: |' not found in myst.yml")
        return

    with open(myst_file, "w", encoding="utf-8") as f:
        f.writelines(new_lines)
    print("[OK] Successfully updated Jupyter Book page footer")


def update_myst_file(myst_file: str, footer_md: str, debug: bool = False) -> None:
    """
    Read myst.yml and inject the footer.
    """
    with open(myst_file, "r", encoding="utf-8") as f:
        lines = f.readlines()

    new_lines = []
    in_footer = False
    footer_updated = False

    for line in lines:
        if "primary_sidebar_footer: |" in line:
            new_lines.append(line)
            new_lines.append(footer_md)
            footer_updated = True
            in_footer = True
            continue

        if in_footer:
            if line.strip() and not line.startswith("    "):
                in_footer = False
            # else:
            #     continue  # was discarding existing footer lines (static links),
            #                # causing CI metadata to replace rather than prepend them

        new_lines.append(line)

    if not footer_updated:
        print("Warning: 'primary_sidebar_footer: |' not found in myst.yml")
    else:
        with open(myst_file, "w", encoding="utf-8") as f:
            f.writelines(new_lines)
        print("[OK] Successfully updated Jupyter Book metadata")
        if debug:
            print("--- myst.yml new_lines (debug) ---")
            for line in new_lines:
                print(repr(line))
            print("--- end new_lines ---")


def generate_report(args: argparse.Namespace, metadata: ReportMetadata) -> None:
    """
    Orchestrate report generation.
    """
    footer_md = generate_footer(metadata)
    extended_debug: bool = False
    # Suppress injection to see primary_sidebar_footer in myst.yml for testing
    update_myst_file(args.myst_file, footer_md, debug=extended_debug)
    page_footer_write(
        myst_file=args.myst_file,
        footer=page_footer_generate(metadata=metadata),
    )


def parse_arguments() -> argparse.Namespace:
    """
    Parse command line arguments.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        description="Update Jupyter Book metadata."
    )
    parser.add_argument(
        "--myst_file", required=True, help="Path to myst.yml configuration file"
    )
    add_common_args(parser)
    return parser.parse_args()


def main() -> int:
    """Main entry point."""
    return report_cli_entrypoint(parse_arguments, generate_report, exit_on_error=False)


if __name__ == "__main__":
    main()
