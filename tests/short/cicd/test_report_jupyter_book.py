"""
Tests for the Jupyter Book metadata reporter.

Unit Tests
----------
test_generate_footer
test_generate_footer_does_not_link_the_branch
test_update_myst_file_success
test_update_myst_file_no_footer
test_main_success
test_main_error
test_page_footer_generate
test_page_footer_generate_does_not_link_the_branch
test_page_footer_write_replaces_placeholder
test_page_footer_write_no_footer
test_functions_require_keyword_arguments
"""

import types
from pathlib import Path

import pytest

# import pytest  # unused import

from rattlesnake.cicd.report_jupyter_book import (
    generate_footer,
    main,
    page_footer_generate,
    page_footer_write,
    update_myst_file,
)
from rattlesnake.cicd.utilities import ReportMetadata


def test_generate_footer():
    """Test the generation of the Markdown footer."""
    metadata = ReportMetadata(
        timestamp="20240324_120000_UTC",
        run_id="12345678",
        ref_name="main",
        github_sha="abc123456789",
        github_repo="owner/repo",
    )

    footer = generate_footer(metadata)

    assert '<div style="font-size: 0.7em;">' in footer
    assert "Generated:<br>" in footer
    assert "&nbsp;&nbsp;2024-03-24 12:00:00 UTC<br>" in footer
    assert "&nbsp;&nbsp;2024-03-24 08:00:00 EST<br>" in footer
    assert "&nbsp;&nbsp;2024-03-24 06:00:00 MST<br>" in footer
    assert 'Run ID: <a href="https://github.com/owner/repo/actions/runs/12345678">12345678</a><br>' in footer
    assert "Branch: main<br>" in footer
    assert 'Commit: <a href="https://github.com/owner/repo/commit/abc123456789">abc1234</a><br>' in footer
    assert "owner/repo" in footer
    assert "Repository:" not in footer


def test_generate_footer_does_not_link_the_branch():
    """
    The branch line is plain text, not a link to .../tree/{ref_name}.

    A feature branch is commonly deleted right after its PR merges, and
    docs_ui_generate alone takes ~25 minutes. If the branch is linked, the
    strict build's own link checker can lose that race against the deletion
    and fail the job on a now-dead URL, even though the merge succeeded.
    """
    metadata = ReportMetadata(
        timestamp="20240324_120000_UTC",
        run_id="12345678",
        ref_name="dev-preflight",
        github_sha="abc123456789",
        github_repo="owner/repo",
    )

    footer = generate_footer(metadata)

    assert "https://github.com/owner/repo/tree/dev-preflight" not in footer
    assert "Branch: dev-preflight<br>" in footer


def test_update_myst_file_success(tmp_path):
    """Test updating a myst.yml file."""
    myst_content = """
site:
  parts:
    primary_sidebar_footer: |
      [Link](https://example.com)
"""
    myst_file = tmp_path / "myst.yml"
    myst_file.write_text(myst_content)

    footer_md = "      ---\n      <div style=\"font-size: 0.7em;\">Generated: 2024-03-24</div>"
    update_myst_file(str(myst_file), footer_md)

    updated_content = myst_file.read_text()
    assert "---" in updated_content
    assert '<div style="font-size: 0.7em;">Generated: 2024-03-24</div>' in updated_content


def test_update_myst_file_no_footer(tmp_path, capsys):
    """Test update when primary_sidebar_footer is missing."""
    myst_content = "site: {}"
    myst_file = tmp_path / "myst.yml"
    myst_file.write_text(myst_content)

    update_myst_file(str(myst_file), "footer")
    
    captured = capsys.readouterr()
    assert "Warning: 'primary_sidebar_footer: |' not found" in captured.out


def test_main_success(monkeypatch, capsys, tmp_path):
    """Test the main function for a successful run."""
    myst_content = """
site:
  parts:
    footer: |
      <div>Local build.</div>
    primary_sidebar_footer: |
      [Link](https://example.com)
"""
    myst_file = tmp_path / "myst.yml"
    myst_file.write_text(myst_content)

    mock_args = types.SimpleNamespace(
        myst_file=str(myst_file),
        timestamp="20240324_120000_UTC",
        run_id="123",
        ref_name="main",
        github_sha="abc123456",
        github_repo="owner/repo",
    )

    monkeypatch.setattr("argparse.ArgumentParser.parse_args", lambda self: mock_args)

    exit_code = main()
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "[OK] Successfully updated Jupyter Book metadata" in captured.out
    
    updated_content = myst_file.read_text()
    assert "Generated:<br>" in updated_content
    assert "&nbsp;&nbsp;2024-03-24 12:00:00 UTC<br>" in updated_content
    assert (
        "Generated 2024-03-24 12:00:00 UTC from <code>main</code>" in updated_content
    )
    assert "Local build." not in updated_content


def test_main_error(monkeypatch, capsys):
    """Test the main function when an error occurs."""
    mock_args = types.SimpleNamespace(
        myst_file="non_existent.yml",
        timestamp="20240324_120000_UTC",
        run_id="123",
        ref_name="main",
        github_sha="abc123456",
        github_repo="owner/repo",
    )

    monkeypatch.setattr("argparse.ArgumentParser.parse_args", lambda self: mock_args)

    exit_code = main()
    assert exit_code == 1
    captured = capsys.readouterr()
    assert "[X] File Error:" in captured.out


PAGE_FOOTER_METADATA = ReportMetadata(
    timestamp="20240324_120000_UTC",
    run_id="12345678",
    ref_name="dev-preflight",
    github_sha="abc123456789",
    github_repo="owner/repo",
)


def test_page_footer_generate() -> None:
    """The page footer reads "Generated <time> from <branch> at commit <sha>."."""
    footer = page_footer_generate(metadata=PAGE_FOOTER_METADATA)

    assert footer.startswith("      <div ")
    assert footer.endswith("</div>\n")
    assert "font-size: 0.9em;" in footer
    assert (
        "Generated 2024-03-24 12:00:00 UTC from <code>dev-preflight</code>"
        ' at commit <a href="https://github.com/owner/repo/commit/abc123456789">'
        "<code>abc12345</code></a>." in footer
    )


def test_page_footer_generate_does_not_link_the_branch() -> None:
    """The branch is plain text, for the reason in the sidebar footer test."""
    footer = page_footer_generate(metadata=PAGE_FOOTER_METADATA)

    assert "/tree/" not in footer


def test_page_footer_write_replaces_placeholder(tmp_path: Path) -> None:
    """Only the footer body changes. The sidebar footer and comments stay."""
    myst_content = """site:
  parts:
    # A comment above the footer.
    footer: |
      <div>Local build.</div>

    primary_sidebar_footer: |
      [Link](https://example.com)
"""
    myst_file = tmp_path / "myst.yml"
    myst_file.write_text(myst_content)

    page_footer_write(myst_file=str(myst_file), footer="      <div>CI build.</div>\n")

    assert myst_file.read_text() == """site:
  parts:
    # A comment above the footer.
    footer: |
      <div>CI build.</div>
    primary_sidebar_footer: |
      [Link](https://example.com)
"""


def test_page_footer_write_no_footer(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A myst.yml without a footer part is left unchanged, with a warning."""
    myst_content = """site:
  parts:
    primary_sidebar_footer: |
      [Link](https://example.com)
"""
    myst_file = tmp_path / "myst.yml"
    myst_file.write_text(myst_content)

    page_footer_write(myst_file=str(myst_file), footer="      <div>CI build.</div>\n")

    assert myst_file.read_text() == myst_content
    assert "Warning: 'footer: |' not found" in capsys.readouterr().out


def test_functions_require_keyword_arguments(tmp_path: Path) -> None:
    """The page footer functions reject positional arguments."""
    with pytest.raises(TypeError):
        page_footer_generate(PAGE_FOOTER_METADATA)  # type: ignore[misc]
    with pytest.raises(TypeError):
        page_footer_write(str(tmp_path / "myst.yml"), "")  # type: ignore[misc]
