"""Paints dataset cards in the grid (no per-image widgets, so thousands scroll smoothly)."""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRect, QRectF, QSize, Qt
from PySide6.QtGui import (QBrush, QColor, QFont, QFontMetrics, QLinearGradient, QPainter, QPainterPath, QPen,
                           QTransform)
from PySide6.QtWidgets import QStyle, QStyledItemDelegate

from tabs import theme
from tabs.workspace.model import ENTRY_ROLE
from tabs.workspace.wall import PAD

# The marks on a picture. Under a qt_material theme they are the filled pills they always were. Under a token theme a mark is
# a dark pill whose text carries the meaning, bright enough for that pill in the light themes too, so a wall of pictures
# is not a wall of coloured labels.
PILL = QColor(20, 20, 20, 205)
MARKS = {"missing": QColor("#f0c35a"), "failed": QColor("#ff8471"), "working": QColor("#93d5ec"),
         "review": QColor("#93d5ec"), "queued": QColor("#d0d0d0"), "flag": QColor("#f3f3f3")}
LEGACY_MARKS = {"missing": QColor("#d63031"), "failed": QColor("#d63031"), "working": QColor("#b7791f"),
                "review": QColor("#00897b"), "queued": QColor(60, 60, 60, 220), "flag": QColor(155, 89, 182, 220)}


class CardDelegate(QStyledItemDelegate):
    _colors_of = None
    gliding = False          # the grid is zooming: texts keep the cut they have until it arrives (settle)
    view = None              # the list view the cards are drawn in (its font family is the cards' too)
    TEXT_LINES = 3
    wall = None              # tabs.workspace.wall.Wall in the Studio layout: every picture in its own shape
    hover = (None, 0.0)      # (persistent index under the pointer, how far its picture has come forward: 0 to 1)

    def __init__(self, loader, parent=None, job_state: dict | None = None):
        super().__init__(parent)
        self.loader = loader
        self.job_state = job_state if job_state is not None else {}
        self.card_width = 220
        self.show_captions = True
        self._font = QFont()
        self._font.setPointSizeF(8.5)
        self._small = QFont()
        self._small.setPointSizeF(7.5)
        # What painting would otherwise recompute for every card on every repaint: the font metrics, the elided texts
        # and the width of the small badges. Each is valid for one pair of fonts and one card width (see _metrics).
        self._fm = self._fm_small = None
        self._fm_key = None
        self._elided: dict[str, tuple] = {}        # row key -> (caption text, width, elided caption)
        self._elided_names: dict[str, tuple] = {}  # row key -> (file name, width, elided name)
        self._adv: dict[str, int] = {}             # badge text -> advance in the small font
        self.cache_hits = self.cache_misses = 0    # for tests

    def _metrics(self):
        """(QFontMetrics of the caption font, of the small font), rebuilt when a font or the card width changed."""
        if self.view is not None:            # measure in the family the view draws with (the theme's), not the default
            family = self.view.font().family()
            if self._font.family() != family:
                self._font.setFamily(family)
                self._small.setFamily(family)
        key = (self._font.key(), self._small.key(), self.card_width)
        if key != self._fm_key:
            self._fm_key = key
            self._fm, self._fm_small = QFontMetrics(self._font), QFontMetrics(self._small)
            if not self.gliding:
                self._elided.clear()
                self._elided_names.clear()
                self._adv.clear()
        return self._fm, self._fm_small

    def settle(self) -> None:
        """The zoom has arrived: cut every text to the final size."""
        self.gliding = False
        self._fm_key = None

    def _advance(self, text: str) -> int:
        fm_small = self._metrics()[1]
        w = self._adv.get(text)
        if w is None:
            if len(self._adv) > 2048:
                self._adv.clear()
            w = self._adv[text] = fm_small.horizontalAdvance(text)
        return w

    def set_card_width(self, w: int) -> None:
        self.card_width = w
        # Text grows gently with the card (readability when zoomed in) but is
        # bounded so every card keeps the same, predictable layout.
        scale = max(1.0, min(1.6, (w / 220) ** 0.5))
        self._font.setPointSizeF(8.5 * scale)
        self._small.setPointSizeF(7.5 * scale)

    def text_height(self) -> int:
        fm, fm_small = self._metrics()
        if not self.show_captions:
            return fm_small.height() + 8
        return fm.lineSpacing() * self.TEXT_LINES + fm_small.height() + 14

    def sizeHint(self, option, index) -> QSize:
        if self.wall is not None:
            w, h = self.wall.size(index.row())
            return QSize(w, h + PAD + self.wall_text_height())
        return QSize(self.card_width, self.card_width + self.text_height())

    def wall_text_height(self) -> int:
        return self.text_height() if self.show_captions else 0

    def paint(self, painter: QPainter, option, index) -> None:
        e = index.data(ENTRY_ROLE)
        if e is None:
            return
        if self.wall is not None:
            self._paint_wall(painter, option, index, e)
            return
        fm, fm_small = self._metrics()
        card_bg, card_hover, well, accent, unsaved, missing, text_color, subtle = self._card_colors()
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        r = option.rect.adjusted(4, 4, -4, -4)
        selected = bool(option.state & QStyle.State_Selected)
        hover = bool(option.state & QStyle.State_MouseOver)

        path = QPainterPath()
        path.addRoundedRect(QRectF(r), 8, 8)
        modern = not theme.is_legacy()
        if not modern:
            painter.fillPath(path, card_hover if hover and not selected else card_bg)
        elif selected or hover:              # one tile, not a box in a box: at rest the picture stands on its own
            painter.fillPath(path, theme.qcolor("accent_subtle") if selected else card_hover)
        job = self.job_state.get(e.key)
        job_color = unsaved if job == "working" else missing if job == "failed" else None
        if selected:
            # selection outline on the card edge; a job outline (red when failed) sits just inside it,
            # so a failed and selected card shows both
            painter.setPen(QPen(accent, 2.5))
            painter.drawPath(path)
            if job_color is not None:
                inner = QPainterPath()
                inner.addRoundedRect(QRectF(r.adjusted(3, 3, -3, -3)), 6, 6)
                painter.setPen(QPen(job_color, 2.5))
                painter.drawPath(inner)
        elif job_color is not None:
            painter.setPen(QPen(job_color, 2.5))
            painter.drawPath(path)

        # Thumbnail
        side = r.width() - 10
        thumb_rect = QRect(r.left() + 5, r.top() + 5, side, side)
        if modern:
            rounded = QPainterPath()
            rounded.addRoundedRect(QRectF(thumb_rect), 6, 6)
            painter.fillPath(rounded, well)
        else:
            painter.fillRect(thumb_rect, well)
        dpr = painter.device().devicePixelRatioF() if painter.device() else 1.0
        pm = self.loader.pixmap(e.key, e.mtime, e.file_size, int(side * dpr))
        if pm is not None:
            inset = max(4, side // 16) if modern and selected else 0         # a picked picture steps back a little
            scaled = pm.size().scaled(thumb_rect.size() - QSize(2 * inset, 2 * inset), Qt.KeepAspectRatio)
            target = QRect(0, 0, scaled.width(), scaled.height())
            target.moveCenter(thumb_rect.center())
            painter.drawPixmap(target, pm)
        else:
            painter.setPen(subtle)
            painter.setFont(self._small)
            label = "Unreadable image" if self.loader.is_failed(e.key) else "…"
            painter.drawText(thumb_rect, Qt.AlignCenter, label)

        if modern and selected:
            self._tick(painter, thumb_rect, accent)

        # Badges
        painter.setFont(self._small)
        if e.dirty:
            painter.setBrush(unsaved)
            painter.setPen(Qt.NoPen)
            painter.drawEllipse(thumb_rect.left() + 6, thumb_rect.top() + 6, 10, 10)
        if not e.has_caption:
            self._mark(painter, "NO CAPTION", "missing", thumb_rect.left() + (22 if e.dirty else 6), thumb_rect.top() + 4)
        if getattr(e, "flags", None):
            names = {"duplicate": "DUPLICATE", "similar": "SIMILAR", "blurry": "BLURRY", "lowres": "LOW-RES",
                     "crop": "CROP"}
            # pills sit on the row above the size badge and wrap upwards, so they never overlap it or each other
            row = fm_small.height() + 8
            x, y = thumb_rect.left() + 4, thumb_rect.bottom() - 2 * row + 2
            for f in sorted(e.flags):
                label = names.get(f, f.upper())
                w = self._advance(label) + 14
                if x + w > thumb_rect.right() - 2 and x > thumb_rect.left() + 4:
                    x, y = thumb_rect.left() + 4, y - row
                self._mark(painter, label, "flag", x, y)
                x += w
        if job:
            label = {"working": "AI WORKING…", "queued": "QUEUED", "failed": "FAILED",
                     "review": "REVIEW"}.get(job, job.upper())
            self._mark(painter, label, job, thumb_rect.right() - self._advance(label) - 14, thumb_rect.top() + 4)
        if e.width:
            dims = f"{e.width}×{e.height}"
            self._pill(painter, dims, QColor(0, 0, 0, 150), thumb_rect.right() - self._advance(dims) - 14,
                       thumb_rect.bottom() - fm_small.height() - 6)

        # Text
        y = thumb_rect.bottom() + 6
        painter.setPen(subtle)
        painter.drawText(QRect(r.left() + 6, y, r.width() - 12, fm_small.height()), Qt.AlignLeft | Qt.AlignVCenter,
                         self._elided_name(e, fm_small, r.width() - 12))
        if self.show_captions:
            y += fm_small.height() + 2
            painter.setFont(self._font)
            painter.setPen(text_color if e.has_caption else subtle)
            text_rect = QRect(r.left() + 6, y, r.width() - 12, fm.lineSpacing() * self.TEXT_LINES)
            painter.drawText(text_rect, Qt.TextWordWrap | Qt.AlignTop | Qt.AlignLeft,
                             self._elided_caption(e, fm, text_rect.width()))
        painter.restore()

    def _paint_wall(self, p: QPainter, option, index, e) -> None:
        """A picture edge to edge in rounded corners. What else there is to say about it appears when you point at it."""
        fm, fm_small = self._metrics()
        _bg, _hover, well, accent, unsaved, missing, text_color, subtle = self._card_colors()
        cell = option.rect.adjusted(PAD // 2, PAD // 2, -PAD // 2, -PAD // 2)
        pic = QRectF(cell.left(), cell.top(), cell.width(), cell.height() - self.wall_text_height())
        selected = bool(option.state & QStyle.State_Selected)
        near = self.hover[1] if self.hover[0] is not None and self.hover[0] == index else 0.0
        p.save()
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        job = self.job_state.get(e.key)
        ring = None
        if selected:
            sweep = QLinearGradient(pic.topLeft(), pic.bottomRight())
            sweep.setColorAt(0, accent)
            sweep.setColorAt(1, theme.qcolor("accent_2"))
            ring = QBrush(sweep)
        elif job in ("working", "failed"):
            ring = QBrush(unsaved if job == "working" else missing)
        shown = pic
        if ring is not None:
            p.setPen(QPen(ring, 3))
            p.setBrush(Qt.NoBrush)
            p.drawRoundedRect(pic.adjusted(1.5, 1.5, -1.5, -1.5), 14, 14)
            shown = pic.adjusted(6, 6, -6, -6)          # a picked picture steps back inside its ring
        if selected and job == "failed":
            p.setPen(QPen(missing, 2.5))
            p.drawRoundedRect(pic.adjusted(5, 5, -5, -5), 11, 11)
        radius = 9 if ring is not None else 13
        dpr = p.device().devicePixelRatioF() if p.device() else 1.0
        pm = self.loader.pixmap(e.key, e.mtime, e.file_size, int(max(pic.width(), pic.height()) * dpr))
        p.setPen(Qt.NoPen)
        if pm is not None and shown.width() > 0 and shown.height() > 0:
            # cover the card: the shapes match, so only the rounding (and a very long strip) is ever cut
            scale = max(shown.width() / pm.width(), shown.height() / pm.height()) * (1 + 0.05 * near)
            tx = shown.center().x() - pm.width() * scale / 2
            ty = shown.center().y() - pm.height() * scale / 2
            brush = QBrush(pm)
            brush.setTransform(QTransform(scale, 0, 0, scale, tx, ty))
            p.setBrush(brush)
            p.drawRoundedRect(shown, radius, radius)
        else:
            p.setBrush(theme.qcolor("text_primary", 16))
            p.drawRoundedRect(shown, radius, radius)
            p.setPen(subtle)
            p.setFont(self._small)
            p.drawText(shown, Qt.AlignCenter, "Unreadable image" if self.loader.is_failed(e.key) else "")
        p.setFont(self._small)
        if near > 0.01:
            shade = QLinearGradient(shown.topLeft(), shown.bottomLeft())
            shade.setColorAt(0.45, QColor(0, 0, 0, 0))
            shade.setColorAt(1.0, QColor(0, 0, 0, round(190 * near)))
            p.setPen(Qt.NoPen)
            p.setBrush(shade)
            p.drawRoundedRect(shown, radius, radius)
            p.setPen(QColor(255, 255, 255, round(240 * near)))
            left = shown.left() + (34 if selected else 11)
            line = QRectF(left, shown.bottom() - fm_small.height() - 9, shown.right() - left - 9, fm_small.height())
            dims = f"{e.width}×{e.height}" if e.width else ""
            wide = self._advance(dims) + 12 if dims else 0
            if line.width() > wide + 40:
                p.drawText(line, Qt.AlignRight | Qt.AlignVCenter, dims)
                line.setWidth(line.width() - wide)
            p.drawText(line, Qt.AlignLeft | Qt.AlignVCenter, fm_small.elidedText(e.name, Qt.ElideMiddle, int(line.width())))
        if selected:
            self._tick(p, shown.toRect(), accent)
            p.setFont(self._small)
        x = shown.left() + 8
        if e.dirty:
            p.setBrush(unsaved)
            p.setPen(QPen(QColor(0, 0, 0, 120), 1.5))
            p.drawEllipse(QRectF(x, shown.top() + 9, 11, 11))
            x += 17
        marks = [("no caption", "missing")] if not e.has_caption else []
        names = {"lowres": "low-res"}
        marks += [(names.get(f, f), "flag") for f in sorted(getattr(e, "flags", None) or ())]
        if job:
            marks.append(({"working": "writing…", "review": "to review"}.get(job, job), job))
        y = shown.top() + 7
        for label, kind in marks:                         # wrapped, so no mark covers another or leaves the picture
            w = self._advance(label) + 18
            if x + w > shown.right() - 6 and x > shown.left() + 8:
                x, y = shown.left() + 8, y + fm_small.height() + 9
            self._badge(p, label, kind, x, y)
            x += w + 5
        if self.show_captions:
            top = round(pic.bottom()) + 5
            left, width = cell.left() + 3, cell.width() - 6
            p.setPen(subtle)
            p.setFont(self._small)
            p.drawText(QRect(left, top, width, fm_small.height()), Qt.AlignLeft | Qt.AlignVCenter,
                       self._elided_name(e, fm_small, width))
            p.setFont(self._font)
            p.setPen(text_color if e.has_caption else subtle)
            p.drawText(QRect(left, top + fm_small.height() + 2, width, fm.lineSpacing() * self.TEXT_LINES),
                       Qt.TextWordWrap | Qt.AlignTop | Qt.AlignLeft, self._elided_caption(e, fm, width))
        p.restore()

    def _badge(self, p: QPainter, text: str, kind: str, x: float, y: float) -> None:
        r = QRectF(x, y, self._advance(text) + 16, self._metrics()[1].height() + 5)
        p.setPen(Qt.NoPen)
        p.setBrush(PILL)
        p.drawRoundedRect(r, r.height() / 2, r.height() / 2)
        p.setPen(MARKS.get(kind, MARKS["queued"]))
        p.drawText(r, Qt.AlignCenter, text)

    @staticmethod
    def _tick(painter: QPainter, thumb: QRect, accent: QColor) -> None:
        """The mark of a picked picture, so a selection can be counted at any size."""
        d = max(14, min(24, thumb.width() // 7))
        box = QRectF(thumb.left() + 5, thumb.bottom() - d - 4, d, d)
        painter.setPen(Qt.NoPen)
        painter.setBrush(accent)
        painter.drawEllipse(box)
        painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(theme.qcolor("text_on_accent"), max(1.6, d / 10), Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        painter.drawPolyline([box.topLeft() + QPointF(d * x, d * y) for x, y in ((.28, .53), (.44, .68), (.73, .35))])

    def _card_colors(self) -> tuple:
        """The theme's card colours, looked up once per theme: this runs for every card on every repaint."""
        now = theme.tokens()
        if self._colors_of is not now:
            self._colors_of = now
            self._colors = tuple(theme.qcolor(f"card_{k}") for k in (
                "bg", "hover", "well", "select", "unsaved", "missing", "text", "subtle"))
        return self._colors

    def _elided_caption(self, e, fm: QFontMetrics, width: int) -> str:
        """The caption cut to the card, from the cache while the text, the card width and the fonts are unchanged."""
        hit = self._elided.get(e.key)
        if hit is not None and (hit[1] == width or self.gliding) and (hit[0] is e.text or hit[0] == e.text):
            self.cache_hits += 1
            return hit[2]
        self.cache_misses += 1
        if len(self._elided) > 8192:
            self._elided.clear()
        out = self._elide_lines(e.text.strip() or "—", fm, width)
        self._elided[e.key] = (e.text, width, out)
        return out

    def _elided_name(self, e, fm_small: QFontMetrics, width: int) -> str:
        hit = self._elided_names.get(e.key)
        if hit is not None and (hit[1] == width or self.gliding) and hit[0] == e.name:
            return hit[2]
        if len(self._elided_names) > 8192:
            self._elided_names.clear()
        out = fm_small.elidedText(e.name, Qt.ElideMiddle, width)
        self._elided_names[e.key] = (e.name, width, out)
        return out

    def _mark(self, painter: QPainter, text: str, kind: str, x: int, y: int) -> None:
        if theme.is_legacy():
            self._pill(painter, text, LEGACY_MARKS.get(kind, theme.qcolor("card_subtle")), x, y)
        else:
            self._pill(painter, text, PILL, x, y, MARKS.get(kind, MARKS["queued"]))

    def _pill(self, painter: QPainter, text: str, color: QColor, x: int, y: int, ink=Qt.white) -> None:
        fm = self._metrics()[1]
        rect = QRectF(x, y, self._advance(text) + 10, fm.height() + 2)
        p = QPainterPath()
        p.addRoundedRect(rect, 4, 4)
        painter.fillPath(p, color)
        painter.setPen(ink)
        painter.drawText(rect, Qt.AlignCenter, text)

    def _elide_lines(self, text: str, fm: QFontMetrics, width: int) -> str:
        """Cheap multi-line elision: cut the text to what fits in TEXT_LINES lines."""
        text = " ".join(text.split())
        budget = width * self.TEXT_LINES
        if fm.horizontalAdvance(text) <= budget * 0.92:
            return text
        lo, hi = 0, len(text)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if fm.horizontalAdvance(text[:mid]) <= budget * 0.88:
                lo = mid
            else:
                hi = mid - 1
        return text[:lo].rstrip() + "…"
