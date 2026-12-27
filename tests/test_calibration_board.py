from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from scripts.make_calibration_board import SQUARES, write_board


def test_the_printed_squares_have_the_size_that_was_asked_for(tmp_path: Path) -> None:
    pytest.importorskip("reportlab")
    pdfium = pytest.importorskip("pypdfium2")
    path = tmp_path / "board.pdf"
    assert write_board(path, "A1", 75.0) == (45.5, 34.5)
    page = pdfium.PdfDocument(str(path))[0]
    assert [side / 72 * 25.4 for side in page.get_size()] == pytest.approx([841.0, 594.0], abs=0.01)
    image = np.array(page.render(scale=0.7).to_pil().convert("L"))
    inner = SQUARES[0] - 1, SQUARES[1] - 1
    found, corners = cv2.findChessboardCornersSB(image, inner)
    assert found
    corners = corners.reshape(inner[1], inner[0], 2) / 0.7 / 72 * 25.4
    assert np.linalg.norm(corners[0, -1] - corners[0, 0]) == pytest.approx(8 * 75.0, rel=0.002)
    assert np.linalg.norm(corners[-1, 0] - corners[0, 0]) == pytest.approx(5 * 75.0, rel=0.002)


def test_squares_without_white_around_them_are_refused(tmp_path: Path) -> None:
    pytest.importorskip("reportlab")
    with pytest.raises(ValueError, match="too little white on A1; the largest that fit are 76 mm"):
        write_board(tmp_path / "board.pdf", "A1", 80.0)
    assert write_board(tmp_path / "board.pdf", "A1", 76.0)
