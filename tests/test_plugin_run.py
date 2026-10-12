"""Tests for plugin.py's run(): which work each ``transcribe`` input leads to.

The sandbox is a stand-in that records what it is asked to do, the same way
the base plugin's tests/test_plugin_run.py does.
"""

import argparse
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.errors import CLIError
from src.runtime.plugin_loader import load_plugins

_PLUGINS_DIR = Path(__file__).resolve().parents[2]
load_plugins(_PLUGINS_DIR)
plugin = sys.modules["pu_plugin.transcription-ea.plugin"].plugin


@pytest.fixture
def sandbox(monkeypatch):
    """The SandboxProcessor run() builds, replaced by a recording stand-in."""
    fake = MagicMock()
    fake._resolve_output_path.return_value = "/out/result.txt"
    monkeypatch.setattr("src.runtime.sandbox_processor.SandboxProcessor",
                        MagicMock(return_value=fake))
    return fake


def _transcribe(input_file, **flags):
    defaults = dict(command="transcribe", language_code="Japanese", input_file=input_file,
                    notes=False, dry_run=False, workers=1, vertical=False, spread=False,
                    passes=1, kanbun=False, kanbun_main=False, preserve_tables=False)
    plugin.run(argparse.Namespace(**(defaults | flags)), "heller", None, None, None, None)


def test_a_pdf_of_scans_is_read_page_by_page(sandbox, tmp_path):
    pdf = tmp_path / "scans.pdf"
    pdf.write_bytes(b"%PDF")
    sandbox._detect_and_validate_file.return_value = "pdf"
    _transcribe(str(pdf), vertical=True, spread=True, passes=2, workers=3)
    sandbox.process_scanned_pdf.assert_called_once_with(
        str(pdf), "Japanese", "/out/result.txt", vertical=True, spread=True, passes=2, workers=3)


def test_a_picture_is_read(sandbox, tmp_path):
    picture = tmp_path / "page.png"
    picture.write_bytes(b"x")
    sandbox._detect_and_validate_file.return_value = "image"
    _transcribe(str(picture), vertical=True)
    sandbox.process_image.assert_called_once_with(
        str(picture), "Japanese", "/out/result.txt", vertical=True, spread=False, passes=1)


def test_a_document_that_is_not_a_picture_is_refused_by_name(sandbox, tmp_path):
    letter = tmp_path / "letter.docx"
    letter.write_bytes(b"x")
    sandbox._detect_and_validate_file.return_value = "docx"
    with pytest.raises(CLIError, match="'letter.docx' is docx"):
        _transcribe(str(letter))
