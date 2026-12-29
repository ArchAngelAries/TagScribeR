"""The picture wall of the Studio layout: every picture in its own shape, in rows that fill the width exactly.

`rows()` is the arithmetic; `Wall` keeps the result for a grid's current rows and hands out sizes to the delegate.
"""
from __future__ import annotations

PAD = 8                        # the space a card keeps around its picture (4 px on each side)
NARROW, WIDE = 0.45, 3.2       # a strip or a panorama is drawn as if it were no more extreme than this
STRETCH = 1.45                 # a row may grow this much to fill the width; the last one stays as it is


def rows(aspects, width: int, height: int) -> list[tuple[int, int]]:
    """(card width, picture height) for each picture, in order. Every full row's cards add up to `width`."""
    out: list[tuple[int, int]] = []
    start, total, n = 0, 0.0, len(aspects)
    shapes = [min(WIDE, max(NARROW, a or 1.0)) for a in aspects]

    def close(end: int, h: float, fill: bool) -> None:
        x, left = 0.0, 0
        for i in range(start, end):
            x += shapes[i] * h + PAD
            right = round(x) if i < end - 1 or not fill else width
            out.append((min(width, max(PAD + 8, right - left)), max(8, round(h))))
            left = right
    i = 0
    while i < n:
        total += shapes[i]
        i += 1
        h = (width - PAD * (i - start)) / total
        if h <= height:                     # full: with this picture, or without it, whichever is nearer the size asked
            if i - start > 1:
                before = total - shapes[i - 1]
                taller = (width - PAD * (i - 1 - start)) / before
                if taller - height < height - h and taller <= height * STRETCH:
                    i, h = i - 1, taller
            close(i, h, True)
            start, total = i, 0.0
    if start < n:
        close(n, min(height, (width - PAD * (n - start)) / total), False)
    return out


class Wall:
    def __init__(self, view, entry_role):
        self.view, self.role = view, entry_role
        self.height = 220
        self._key, self._sizes = None, []
        self.stale = True

    def size(self, row: int) -> tuple[int, int]:
        if row == 0 or self.stale or row >= len(self._sizes):
            self._update()
        return self._sizes[row] if row < len(self._sizes) else (self.height, self.height)

    def _update(self) -> None:
        model = self.view.model()
        width = max(120, self.view.viewport().width() - 1)
        key = (width, self.height, model.rowCount())
        if not self.stale and key == self._key:
            return
        self._key, self.stale = key, False
        shapes = []
        for r in range(key[2]):
            e = model.index(r, 0).data(self.role)
            shapes.append(e.width / e.height if e is not None and e.width and e.height else 1.0)
        self._sizes = rows(shapes, width, self.height)
