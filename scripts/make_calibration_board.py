"""Print-ready checkerboard (10 x 7 squares, 9 x 6 inner corners) for the phone alignment.

The PDF is in real size and must be printed at 100 %. The square that goes into
``align_cameras.py --square-size-m`` is the one measured on the print, not the one asked for here.
"""

from __future__ import annotations

import argparse
from pathlib import Path

PAPERS_MM = {"A0": (1189.0, 841.0), "A1": (841.0, 594.0), "A2": (594.0, 420.0), "A3": (420.0, 297.0)}
SQUARES = (10, 7)
# The finder needs white around the outer squares; printers also leave out the very edge.
MIN_MARGIN_MM = 25.0
MIN_MARGIN_SQUARES = 0.4


def write_board(path: Path, paper: str = "A1", square_mm: float = 75.0) -> tuple[float, float]:
    """Write the board and return the white margins (left/right, top/bottom) in millimetres."""
    from reportlab.lib.units import mm
    from reportlab.pdfgen import canvas

    width, height = PAPERS_MM[paper]
    columns, rows = SQUARES
    margins = (width - columns * square_mm) / 2.0, (height - rows * square_mm) / 2.0
    needed = max(MIN_MARGIN_MM, MIN_MARGIN_SQUARES * square_mm)
    if square_mm <= 0 or min(margins) < needed:
        largest = min(
            min(width - 2 * MIN_MARGIN_MM, height * columns / rows) / columns,
            (height - 2 * MIN_MARGIN_MM) / rows,
            width / (columns + 2 * MIN_MARGIN_SQUARES),
            height / (rows + 2 * MIN_MARGIN_SQUARES),
        )
        raise ValueError(f"{square_mm:g} mm squares leave too little white on {paper}; the largest that fit are {largest:.0f} mm")

    page = canvas.Canvas(str(path), pagesize=(width * mm, height * mm))
    page.setTitle(f"TK3D board {paper} {square_mm:g} mm")
    page.setViewerPreference("PrintScaling", "None")
    page.setFillGray(0)
    # One path for all squares: no hairlines and no overlap where corners meet.
    squares = page.beginPath()
    for row in range(rows):
        for column in range(columns):
            if (row + column) % 2 == 0:
                squares.rect(
                    (margins[0] + column * square_mm) * mm, (margins[1] + row * square_mm) * mm, square_mm * mm, square_mm * mm
                )
    page.drawPath(squares, stroke=0, fill=1)
    page.setFillGray(0.45)
    page.setFont("Helvetica", 11)
    page.drawString(
        margins[0] * mm, 9 * mm, f"TK3D   {paper}   100 %   10 x 7   kare = {square_mm:g} mm   10 kare = {columns * square_mm:g} mm"
    )
    page.save()
    return margins


def main() -> None:
    parser = argparse.ArgumentParser(description="Write a print-ready checkerboard PDF for the phone alignment.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--paper", choices=sorted(PAPERS_MM), default="A1")
    parser.add_argument("--square-mm", type=float, default=75.0)
    args = parser.parse_args()
    path = Path(args.output)
    if path.exists():
        parser.error(f"{path} exists; choose another name")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        margins = write_board(path, args.paper, args.square_mm)
    except ValueError as exc:
        parser.error(str(exc))
    print(f"saved: {path} ({args.paper}, {args.square_mm:g} mm squares, white margins {margins[0]:.1f} and {margins[1]:.1f} mm)")


if __name__ == "__main__":
    main()
