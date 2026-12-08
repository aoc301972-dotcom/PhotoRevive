"""
لوحة عرض الصورة: تكبير وتحريك، مقارنة قبل/بعد بشريط منزلق، فرشاة تحديد، قص، ونقاط المنظور.
"""
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QCursor, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QWidget

from i18n import T

ACCENT = QColor("#d9a441")


def to_qimage(img):
    """numpy (BGR أو BGRA أو رمادي) ← QImage مستقلة عن ذاكرة المصفوفة."""
    if img is None:
        return QImage()
    img = np.ascontiguousarray(img)
    h, w = img.shape[:2]
    if img.ndim == 2:
        q = QImage(img.data, w, h, img.strides[0], QImage.Format_Grayscale8)
    elif img.shape[2] == 4:
        q = QImage(img.data, w, h, img.strides[0], QImage.Format_ARGB32)
    else:
        q = QImage(img.data, w, h, img.strides[0], QImage.Format_BGR888)
    return q.copy()


def checker_brush():
    pm = QPixmap(16, 16)
    pm.fill(QColor(70, 70, 70))
    p = QPainter(pm)
    p.fillRect(0, 0, 8, 8, QColor(95, 95, 95))
    p.fillRect(8, 8, 8, 8, QColor(95, 95, 95))
    p.end()
    return QBrush(pm)


class ImageCanvas(QWidget):
    zoomChanged = Signal(float)
    maskChanged = Signal()
    cropChanged = Signal()
    pointsChanged = Signal()
    hoverInfo = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumSize(300, 240)
        self.setAcceptDrops(False)
        self.pix = None          # الصورة الحالية (أو المعاينة)
        self.before = None       # الصورة للمقارنة
        self.img_w = self.img_h = 0
        self.zoom = 1.0
        self.offset = QPointF(0, 0)
        self.fit_mode = True
        self.compare = False
        self.show_before = False
        self.split = 0.5
        self.mode = "view"       # view | brush | crop | points
        self.mask = None         # numpy uint8
        self._mask_img = None
        self.brush = 30
        self.erase = False
        self.crop_rect = None    # QRectF بإحداثيات الصورة
        self.crop_ratio = None   # عرض/ارتفاع أو None
        self.points = []
        self._drag = None
        self._last = None
        self._mouse = None
        self._checker = checker_brush()
        self.empty_text = ""

    # ------------------------------------------------------------------ الصورة
    def set_image(self, img, keep_view=False):
        if img is None:
            self.pix = None
            self.img_w = self.img_h = 0
            self.update()
            return
        h, w = img.shape[:2]
        changed = (w, h) != (self.img_w, self.img_h)
        self.pix = QPixmap.fromImage(to_qimage(img))
        self.img_w, self.img_h = w, h
        if changed:
            self.mask = None
            self._mask_img = None
            self.crop_rect = None
            self.points = []
        if changed or not keep_view:
            if changed or self.fit_mode:
                self.fit()
        self.update()

    def set_preview(self, img):
        """عرض معاينة (قد تكون أصغر) ممدودة على حجم الصورة الحقيقي."""
        if img is None:
            return
        self.pix = QPixmap.fromImage(to_qimage(img))
        self.update()

    def set_before(self, img):
        self.before = QPixmap.fromImage(to_qimage(img)) if img is not None else None
        self.update()

    # ------------------------------------------------------------------ العرض
    def fit(self):
        if not self.img_w:
            return
        m = 16
        z = min((self.width() - m) / self.img_w, (self.height() - m) / self.img_h)
        self.zoom = max(0.01, min(z, 8.0))
        self.offset = QPointF((self.width() - self.img_w * self.zoom) / 2, (self.height() - self.img_h * self.zoom) / 2)
        self.fit_mode = True
        self.zoomChanged.emit(self.zoom)
        self.update()

    def set_zoom(self, z, anchor=None):
        if not self.img_w:
            return
        z = max(0.02, min(z, 16.0))
        if anchor is None:
            anchor = QPointF(self.width() / 2, self.height() / 2)
        ip = self.to_image(anchor)
        self.zoom = z
        self.offset = anchor - QPointF(ip.x() * z, ip.y() * z)
        self.fit_mode = False
        self.zoomChanged.emit(self.zoom)
        self.update()

    def resizeEvent(self, e):
        if self.fit_mode:
            self.fit()
        super().resizeEvent(e)

    def to_image(self, p):
        return QPointF((p.x() - self.offset.x()) / self.zoom, (p.y() - self.offset.y()) / self.zoom)

    def to_widget(self, p):
        return QPointF(p.x() * self.zoom + self.offset.x(), p.y() * self.zoom + self.offset.y())

    def image_rect(self):
        return QRectF(self.offset.x(), self.offset.y(), self.img_w * self.zoom, self.img_h * self.zoom)

    # ------------------------------------------------------------------ الأوضاع
    def set_mode(self, mode):
        self.mode = mode
        if mode == "brush":
            self.setCursor(Qt.BlankCursor)
        elif mode in ("crop", "points"):
            self.setCursor(Qt.CrossCursor)
        else:
            self.setCursor(Qt.ArrowCursor)
        if mode == "crop" and self.crop_rect is None and self.img_w:
            self.reset_crop()
        self.update()

    def reset_crop(self):
        w, h = self.img_w, self.img_h
        if self.crop_ratio:
            r = self.crop_ratio
            cw, ch = (w, w / r) if w / r <= h else (h * r, h)
        else:
            cw, ch = w * 0.9, h * 0.9
        self.crop_rect = QRectF((w - cw) / 2, (h - ch) / 2, cw, ch)
        self.cropChanged.emit()
        self.update()

    def set_crop_ratio(self, r):
        self.crop_ratio = r
        if self.img_w:
            self.reset_crop()

    def ensure_mask(self):
        if self.mask is None or self.mask.shape != (self.img_h, self.img_w):
            self.mask = np.zeros((self.img_h, self.img_w), np.uint8)
        return self.mask

    def set_mask(self, m):
        self.mask = m.copy() if m is not None else None
        self._refresh_mask()
        self.maskChanged.emit()

    def clear_mask(self):
        self.mask = None
        self._mask_img = None
        self.maskChanged.emit()
        self.update()

    def has_mask(self):
        return self.mask is not None and bool(self.mask.any())

    def _refresh_mask(self):
        if self.mask is None:
            self._mask_img = None
        else:
            h, w = self.mask.shape
            rgba = np.zeros((h, w, 4), np.uint8)
            rgba[..., 2] = 255   # أحمر
            rgba[..., 1] = 40
            rgba[..., 3] = (self.mask > 0).astype(np.uint8) * 140
            self._mask_img = to_qimage(rgba)
        self.update()

    def _paint_at(self, p0, p1):
        import cv2
        m = self.ensure_mask()
        a, b = self.to_image(p0), self.to_image(p1)
        r = max(1, int(self.brush / 2))
        val = 0 if self.erase else 255
        cv2.line(m, (int(a.x()), int(a.y())), (int(b.x()), int(b.y())), val, r * 2)
        cv2.circle(m, (int(b.x()), int(b.y())), r, val, -1)
        # نرسم نفس الخط على الطبقة الحمراء مباشرة بدل إعادة بنائها كلها (أسرع بكثير)
        if self._mask_img is None or self._mask_img.width() != self.img_w:
            self._mask_img = QImage(self.img_w, self.img_h, QImage.Format_ARGB32_Premultiplied)
            self._mask_img.fill(Qt.transparent)
        qp = QPainter(self._mask_img)
        qp.setCompositionMode(QPainter.CompositionMode_Source)
        col = QColor(0, 0, 0, 0) if self.erase else QColor(255, 40, 0, 140)
        qp.setPen(QPen(col, r * 2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        qp.drawLine(QPointF(int(a.x()), int(a.y())), QPointF(int(b.x()), int(b.y())))
        qp.end()
        self.update()

    # ------------------------------------------------------------------ الرسم
    def paintEvent(self, e):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(30, 30, 32))
        if not self.pix:
            p.setPen(QColor(150, 150, 150))
            f = p.font()
            f.setPointSize(13)
            p.setFont(f)
            p.drawText(self.rect(), Qt.AlignCenter | Qt.TextWordWrap, self.empty_text)
            return
        p.setRenderHint(QPainter.SmoothPixmapTransform, self.zoom < 2.0)
        r = self.image_rect()
        p.fillRect(r, self._checker)
        if self.show_before and self.before:
            p.drawPixmap(r, self.before, QRectF(self.before.rect()))
            self._badge(p, r.topLeft() + QPointF(10, 10), T("الأصل"))
        else:
            p.drawPixmap(r, self.pix, QRectF(self.pix.rect()))
            if self.compare and self.before and self.mode == "view":
                sx = r.left() + r.width() * self.split
                p.save()
                p.setClipRect(QRectF(r.left(), r.top(), sx - r.left(), r.height()))
                p.fillRect(r, self._checker)
                p.drawPixmap(r, self.before, QRectF(self.before.rect()))
                p.restore()
                p.setPen(QPen(QColor(255, 255, 255), 2))
                p.drawLine(QPointF(sx, r.top()), QPointF(sx, r.bottom()))
                cy = min(max(r.center().y(), 30), self.height() - 30)
                p.setBrush(ACCENT)
                p.setPen(QPen(QColor(255, 255, 255), 2))
                p.drawEllipse(QPointF(sx, cy), 13, 13)
                p.setPen(QColor(20, 20, 20))
                p.drawText(QRectF(sx - 13, cy - 13, 26, 26), Qt.AlignCenter, "⇔")
                self._badge(p, QPointF(max(r.left(), 0) + 10, max(r.top(), 0) + 10), T("قبل"))
                self._badge(p, QPointF(min(r.right(), self.width()) - 70, max(r.top(), 0) + 10), T("بعد"))
        if self._mask_img is not None and self.mode in ("brush", "view"):
            p.drawImage(r, self._mask_img)
        if self.mode == "brush" and self._mouse is not None:
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor(255, 255, 255), 1.5))
            rad = self.brush / 2 * self.zoom
            p.drawEllipse(self._mouse, rad, rad)
            p.setPen(QPen(QColor(0, 0, 0), 1))
            p.drawEllipse(self._mouse, rad + 1.5, rad + 1.5)
        if self.mode == "crop" and self.crop_rect is not None:
            self._paint_crop(p, r)
        if self.mode == "points":
            self._paint_points(p)

    def _badge(self, p, pt, text):
        p.save()
        fm = p.fontMetrics()
        w = fm.horizontalAdvance(text) + 16
        rr = QRectF(pt.x(), pt.y(), w, fm.height() + 8)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(0, 0, 0, 150))
        p.drawRoundedRect(rr, 6, 6)
        p.setPen(QColor(255, 255, 255))
        p.drawText(rr, Qt.AlignCenter, text)
        p.restore()

    def _paint_crop(self, p, r):
        c = QRectF(self.to_widget(self.crop_rect.topLeft()), self.to_widget(self.crop_rect.bottomRight()))
        path = QPainterPath()
        path.addRect(r)
        inner = QPainterPath()
        inner.addRect(c)
        p.fillPath(path.subtracted(inner), QColor(0, 0, 0, 150))
        p.setPen(QPen(ACCENT, 2))
        p.setBrush(Qt.NoBrush)
        p.drawRect(c)
        p.setPen(QPen(QColor(255, 255, 255, 90), 1))
        for i in (1, 2):
            x = c.left() + c.width() * i / 3
            y = c.top() + c.height() * i / 3
            p.drawLine(QPointF(x, c.top()), QPointF(x, c.bottom()))
            p.drawLine(QPointF(c.left(), y), QPointF(c.right(), y))
        p.setBrush(ACCENT)
        p.setPen(Qt.NoPen)
        for pt in (c.topLeft(), c.topRight(), c.bottomLeft(), c.bottomRight()):
            p.drawRect(QRectF(pt.x() - 6, pt.y() - 6, 12, 12))
        self._badge(p, c.topLeft() + QPointF(6, 6), f"{int(self.crop_rect.width())} × {int(self.crop_rect.height())}")

    def _paint_points(self, p):
        pts = [self.to_widget(QPointF(*pt)) for pt in self.points]
        if len(pts) >= 2:
            p.setPen(QPen(ACCENT, 2, Qt.DashLine))
            for i in range(len(pts) - (0 if len(pts) == 4 else 1)):
                p.drawLine(pts[i], pts[(i + 1) % len(pts)])
        for i, pt in enumerate(pts):
            p.setBrush(ACCENT)
            p.setPen(QPen(QColor(255, 255, 255), 2))
            p.drawEllipse(pt, 9, 9)
            p.setPen(QColor(20, 20, 20))
            p.drawText(QRectF(pt.x() - 9, pt.y() - 9, 18, 18), Qt.AlignCenter, str(i + 1))

    # ------------------------------------------------------------------ الفأرة
    def _near_split(self, pos):
        if not (self.compare and self.before and self.pix) or self.mode != "view":
            return False
        r = self.image_rect()
        sx = r.left() + r.width() * self.split
        return abs(pos.x() - sx) < 14

    def _crop_hit(self, pos):
        if self.crop_rect is None:
            return None
        c = QRectF(self.to_widget(self.crop_rect.topLeft()), self.to_widget(self.crop_rect.bottomRight()))
        corners = {"tl": c.topLeft(), "tr": c.topRight(), "bl": c.bottomLeft(), "br": c.bottomRight()}
        for k, pt in corners.items():
            if abs(pos.x() - pt.x()) < 12 and abs(pos.y() - pt.y()) < 12:
                return k
        if c.contains(pos):
            return "move"
        return None

    def mousePressEvent(self, e):
        pos = e.position()
        self._last = pos
        if not self.pix:
            return
        if e.button() == Qt.MiddleButton or (e.button() == Qt.LeftButton and e.modifiers() & Qt.ShiftModifier and self.mode != "view"):
            self._drag = "pan"
            self.setCursor(Qt.ClosedHandCursor)
            return
        if self._near_split(pos) and e.button() == Qt.LeftButton:
            self._drag = "split"
            return
        if self.mode == "brush" and e.button() in (Qt.LeftButton, Qt.RightButton):
            self._erase_tmp = e.button() == Qt.RightButton
            if self._erase_tmp:
                self.erase, self._prev_erase = True, self.erase
            self._drag = "paint"
            self._paint_at(pos, pos)
            return
        if self.mode == "crop" and e.button() == Qt.LeftButton:
            hit = self._crop_hit(pos)
            if hit:
                self._drag = "crop_" + hit
                self._crop_start = QRectF(self.crop_rect)
                self._press_img = self.to_image(pos)
            else:
                ip = self.to_image(pos)
                self.crop_rect = QRectF(ip, ip)
                self._drag = "crop_br"
                self._crop_start = QRectF(self.crop_rect)
                self._press_img = ip
            return
        if self.mode == "points" and e.button() == Qt.LeftButton:
            ip = self.to_image(pos)
            for i, pt in enumerate(self.points):
                if (self.to_widget(QPointF(*pt)) - pos).manhattanLength() < 16:
                    self._drag = ("point", i)
                    return
            if len(self.points) < 4:
                self.points.append((self._clampx(ip.x()), self._clampy(ip.y())))
                self.pointsChanged.emit()
                self.update()
            return
        if e.button() == Qt.LeftButton:
            if self.compare and self.before and self.mode == "view":
                self._drag = "split"
                self._set_split(pos)
            else:
                self._drag = "pan"
                self.setCursor(Qt.ClosedHandCursor)

    def _clampx(self, x):
        return float(min(max(x, 0), self.img_w - 1))

    def _clampy(self, y):
        return float(min(max(y, 0), self.img_h - 1))

    def _set_split(self, pos):
        r = self.image_rect()
        if r.width() > 0:
            self.split = min(max((pos.x() - r.left()) / r.width(), 0.0), 1.0)
            self.update()

    def mouseMoveEvent(self, e):
        pos = e.position()
        self._mouse = pos
        if self.pix:
            ip = self.to_image(pos)
            if 0 <= ip.x() < self.img_w and 0 <= ip.y() < self.img_h:
                self.hoverInfo.emit(f"x={int(ip.x())}  y={int(ip.y())}")
        d = self._drag
        if d == "pan":
            self.offset += pos - self._last
            self.fit_mode = False
            self.update()
        elif d == "split":
            self._set_split(pos)
        elif d == "paint":
            self._paint_at(self._last, pos)
        elif isinstance(d, str) and d.startswith("crop_"):
            self._drag_crop(d[5:], self.to_image(pos))
        elif isinstance(d, tuple) and d[0] == "point":
            ip = self.to_image(pos)
            self.points[d[1]] = (self._clampx(ip.x()), self._clampy(ip.y()))
            self.pointsChanged.emit()
            self.update()
        elif self.mode == "view" and not d:
            self.setCursor(Qt.SizeHorCursor if self._near_split(pos) else Qt.ArrowCursor)
        elif self.mode == "brush":
            self.update()
        self._last = pos

    def _drag_crop(self, kind, ip):
        s = self._crop_start
        r = QRectF(s)
        if kind == "move":
            dx, dy = ip.x() - self._press_img.x(), ip.y() - self._press_img.y()
            r.translate(dx, dy)
            r.moveLeft(min(max(r.left(), 0), self.img_w - r.width()))
            r.moveTop(min(max(r.top(), 0), self.img_h - r.height()))
        else:
            x = self._clampx(ip.x())
            y = self._clampy(ip.y())
            if "l" in kind:
                r.setLeft(x)
            else:
                r.setRight(x)
            if "t" in kind:
                r.setTop(y)
            else:
                r.setBottom(y)
            r = r.normalized()
            if self.crop_ratio:
                w = r.width()
                h = w / self.crop_ratio
                if "t" in kind:
                    r.setTop(r.bottom() - h)
                else:
                    r.setHeight(h)
                if r.top() < 0 or r.bottom() > self.img_h:
                    r = QRectF(s)
        self.crop_rect = r
        self.cropChanged.emit()
        self.update()

    def mouseReleaseEvent(self, e):
        if self._drag == "paint":
            if getattr(self, "_erase_tmp", False):
                self.erase = self._prev_erase
                self._erase_tmp = False
            self.maskChanged.emit()
        self._drag = None
        if self.mode == "view":
            self.setCursor(Qt.ArrowCursor)
        elif self.mode == "brush":
            self.setCursor(Qt.BlankCursor)
        else:
            self.setCursor(Qt.CrossCursor)

    def leaveEvent(self, e):
        self._mouse = None
        self.update()

    def wheelEvent(self, e):
        if not self.pix:
            return
        if self.mode == "brush" and e.modifiers() & Qt.ControlModifier:
            self.brush = int(max(2, min(500, self.brush * (1.15 if e.angleDelta().y() > 0 else 1 / 1.15))))
            self.update()
            return
        f = 1.2 if e.angleDelta().y() > 0 else 1 / 1.2
        self.set_zoom(self.zoom * f, e.position())

    def mouseDoubleClickEvent(self, e):
        if self.mode == "view":
            if self.fit_mode:
                self.set_zoom(1.0, e.position())
            else:
                self.fit()


def cursor_pos(widget):
    return widget.mapFromGlobal(QCursor.pos())
