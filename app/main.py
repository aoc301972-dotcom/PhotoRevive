"""
PhotoRevive — إحياء الصور: ترميم الصور القديمة وتعديلها وتحويلها إلى أشكال فنية وكرتونية.
"""
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
from PySide6.QtCore import QSize, QThread, QTimer, Qt, Signal  # noqa: E402
from PySide6.QtGui import QAction, QColor, QIcon, QImage, QKeySequence, QPalette, QPixmap  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QAbstractItemView, QApplication, QCheckBox, QColorDialog, QComboBox, QDialog, QDialogButtonBox,
    QFileDialog, QFormLayout, QFrame, QGridLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel,
    QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QProgressBar, QPushButton, QScrollArea,
    QSlider, QSpinBox, QSplitter, QStyle, QTableWidget, QTableWidgetItem, QTabWidget, QTextBrowser,
    QToolButton, QVBoxLayout, QWidget,
)

import ai  # noqa: E402
import effects  # noqa: E402
import i18n  # noqa: E402
import ops  # noqa: E402
import pipeline  # noqa: E402
import settings  # noqa: E402
from canvas import ImageCanvas, to_qimage  # noqa: E402
from i18n import T  # noqa: E402

APP = "PhotoRevive"
VERSION = "1.0"
ACCENT = "#d9a441"
OPEN_FILTER = "Images (*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp *.jfif)"


def resource(name):
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, name)


# ======================================================================= العمل في الخلفية
class Worker(QThread):
    prog = Signal(float, str)
    ok = Signal(object)
    fail = Signal(str)

    def __init__(self, fn):
        super().__init__()
        self.fn = fn
        self.cancelled = False

    def run(self):
        try:
            res = self.fn(self._progress, lambda: self.cancelled)
            self.ok.emit(res)
        except ai.Cancelled:
            self.fail.emit("__cancelled__")
        except MemoryError:
            self.fail.emit(T("الذاكرة لا تكفي لهذه العملية. جرّب صورة أصغر أو أغلق برامج أخرى."))
        except Exception as e:
            traceback.print_exc()
            self.fail.emit(str(e) or e.__class__.__name__)

    def _progress(self, f, text=None):
        self.prog.emit(float(f), text or "")


# ======================================================================= المستند
class Doc:
    MAX_STEPS = 30
    MAX_BYTES = 1_500_000_000

    def __init__(self, img, path=None, name=None):
        self.path = path
        self.name = name or (os.path.basename(path) if path else T("صورة جديدة"))
        self.exif = ops.read_exif(path) if path else None
        self.original = img
        self.history = [(T("الأصل"), img)]
        self.idx = 0
        self.saved_idx = 0
        self.saved_path = None
        self.seg_cache = None

    @property
    def img(self):
        return self.history[self.idx][1]

    def push(self, img, label):
        self.history = self.history[:self.idx + 1]
        self.history.append((label, img))
        self.idx = len(self.history) - 1
        # حد للذاكرة: نحذف أقدم الخطوات (مع الاحتفاظ بالأصل دائماً)
        while len(self.history) > self.MAX_STEPS or (
                len(self.history) > 3 and sum(h[1].nbytes for h in self.history) > self.MAX_BYTES):
            self.history.pop(1)
            self.idx -= 1
            self.saved_idx -= 1

    def undo(self):
        if self.idx > 0:
            self.idx -= 1
            return True
        return False

    def redo(self):
        if self.idx < len(self.history) - 1:
            self.idx += 1
            return True
        return False

    @property
    def dirty(self):
        return self.idx != self.saved_idx

    def compare_base(self):
        """للمقارنة: الأصل إذا كان بنفس الأبعاد النسبية، وإلا الخطوة السابقة."""
        cur = self.img
        o = self.original
        ra = cur.shape[1] / cur.shape[0]
        rb = o.shape[1] / o.shape[0]
        if abs(ra - rb) / ra < 0.01:
            return o
        if self.idx > 0:
            p = self.history[self.idx - 1][1]
            if abs(p.shape[1] / p.shape[0] - ra) / ra < 0.01:
                return p
        return None


# ======================================================================= عناصر مساعدة
class SliderRow(QWidget):
    changed = Signal(int)

    def __init__(self, label, lo, hi, val=0, suffix="", scale=1.0, tip=None):
        super().__init__()
        self.default = val
        self.scale = scale
        self.suffix = suffix
        lay = QGridLayout(self)
        lay.setContentsMargins(0, 2, 0, 2)
        lay.setVerticalSpacing(0)
        self.lab = QLabel(T(label))
        self.val = QLabel()
        self.val.setAlignment(Qt.AlignRight | Qt.AlignVCenter if not i18n.is_rtl() else Qt.AlignLeft | Qt.AlignVCenter)
        self.val.setStyleSheet("color:#bbb")
        self.s = QSlider(Qt.Horizontal)
        self.s.setRange(lo, hi)
        self.s.setValue(val)
        self.s.valueChanged.connect(self._on)
        self.s.mouseDoubleClickEvent = lambda e: self.reset()
        lay.addWidget(self.lab, 0, 0)
        lay.addWidget(self.val, 0, 1)
        lay.addWidget(self.s, 1, 0, 1, 2)
        if tip:
            self.setToolTip(T(tip))
        self._on(val)

    def _on(self, v):
        shown = v * self.scale
        txt = f"{shown:.1f}" if self.scale != 1 else str(v)
        self.val.setText(txt + self.suffix)
        self.changed.emit(v)

    def value(self):
        return self.s.value()

    def fvalue(self):
        return self.s.value() * self.scale

    def setValue(self, v):
        self.s.setValue(v)

    def reset(self):
        self.s.setValue(self.default)


def group(title, *widgets, hint=None):
    g = QGroupBox(T(title))
    lay = QVBoxLayout(g)
    lay.setSpacing(6)
    if hint:
        h = QLabel(T(hint))
        h.setWordWrap(True)
        h.setStyleSheet("color:#9a9a9a; font-size:11px")
        lay.addWidget(h)
    for w in widgets:
        if isinstance(w, (list, tuple)):
            row = QHBoxLayout()
            for x in w:
                row.addWidget(x)
            lay.addLayout(row)
        else:
            lay.addWidget(w)
    return g


def button(text, slot=None, tip=None, primary=False, checkable=False):
    b = QPushButton(T(text))
    if slot:
        b.clicked.connect(slot)
    if tip:
        b.setToolTip(T(tip))
    if primary:
        b.setProperty("primary", True)
    b.setCheckable(checkable)
    return b


def scroll(widget):
    sa = QScrollArea()
    sa.setWidgetResizable(True)
    sa.setFrameShape(QFrame.NoFrame)
    sa.setWidget(widget)
    return sa


def combo(items):
    """items: [(key, label), ...]"""
    c = QComboBox()
    for k, lab in items:
        c.addItem(T(lab), k)
    return c


def combo_select(c, key):
    i = c.findData(key)
    if i >= 0:
        c.setCurrentIndex(i)


class ColorButton(QPushButton):
    def __init__(self, color=(255, 255, 255)):
        super().__init__()
        self.bgr = color
        self.setFixedWidth(48)
        self.clicked.connect(self.pick)
        self._paint()

    def _paint(self):
        b, g, r = self.bgr
        self.setStyleSheet(f"background:rgb({r},{g},{b}); border:1px solid #666; min-height:22px")

    def pick(self):
        b, g, r = self.bgr
        c = QColorDialog.getColor(QColor(r, g, b), self, T("اختر اللون"))
        if c.isValid():
            self.bgr = (c.blue(), c.green(), c.red())
            self._paint()


# ======================================================================= النافذة الرئيسية
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"{APP} — {T('إحياء الصور')}")
        self.setWindowIcon(QIcon(resource("icon.ico")))
        self.resize(1400, 880)
        self.setAcceptDrops(True)
        self.docs = []
        self.doc = None
        self.worker = None
        self.preview_worker = None
        self.preview_pending = None
        self.preview_kind = None
        self.preview_src = None
        self.fx_cache = {}

        self.canvas = ImageCanvas()
        self.canvas.empty_text = T("اسحب صورة إلى هنا أو اضغط «فتح»\n\nيدعم: JPG و PNG و TIFF و WEBP و BMP")
        self.canvas.hoverInfo.connect(lambda t: self.pos_label.setText(t))
        self.canvas.pointsChanged.connect(self._points_changed)
        self.canvas.maskChanged.connect(self._mask_changed)

        self.doc_list = QListWidget()
        self.doc_list.setViewMode(QListWidget.IconMode)
        self.doc_list.setIconSize(QSize(96, 72))
        self.doc_list.setMovement(QListWidget.Static)
        self.doc_list.setFlow(QListWidget.TopToBottom)
        self.doc_list.setWrapping(False)
        self.doc_list.setSpacing(4)
        self.doc_list.setFixedWidth(128)
        self.doc_list.setWordWrap(True)
        self.doc_list.currentRowChanged.connect(self._select_doc)
        self.doc_list.setContextMenuPolicy(Qt.ActionsContextMenu)
        a = QAction(T("إغلاق الصورة"), self.doc_list)
        a.triggered.connect(self.close_doc)
        self.doc_list.addAction(a)

        self.tabs = QTabWidget()
        self.tabs.setMinimumWidth(330)
        self.tabs.setMaximumWidth(430)
        self.tabs.addTab(scroll(self._restore_tab()), T("ترميم"))
        self.tabs.addTab(scroll(self._adjust_tab()), T("ضبط"))
        self.tabs.addTab(scroll(self._crop_tab()), T("قص وتدوير"))
        self.tabs.addTab(scroll(self._art_tab()), T("فن وكرتون"))
        self.tabs.addTab(scroll(self._bg_tab()), T("خلفية وإطار"))
        self.tabs.currentChanged.connect(self._tab_changed)
        self._last_tab = 0

        split = QSplitter()
        split.addWidget(self.doc_list)
        split.addWidget(self.canvas)
        split.addWidget(self.tabs)
        split.setStretchFactor(1, 1)
        split.setCollapsible(1, False)
        self.setCentralWidget(split)

        self._build_actions()
        self._build_status()
        self._update_ui()

    # ------------------------------------------------------------------ القوائم وشريط الأدوات
    def _act(self, text, slot, shortcut=None, icon=None, checkable=False):
        a = QAction(T(text), self)
        if shortcut:
            a.setShortcut(QKeySequence(shortcut))
        if icon is not None:
            a.setIcon(self.style().standardIcon(icon))
        a.setCheckable(checkable)
        a.triggered.connect(slot)
        return a

    def _build_actions(self):
        S = QStyle
        self.a_open = self._act("فتح…", self.open_files, QKeySequence.Open, S.SP_DialogOpenButton)
        self.a_open_dir = self._act("فتح مجلد…", self.open_folder)
        self.a_save = self._act("حفظ", self.save, QKeySequence.Save, S.SP_DialogSaveButton)
        self.a_save_as = self._act("حفظ باسم…", self.save_as, "Ctrl+Shift+S")
        self.a_export = self._act("حفظ كل الصور المفتوحة…", self.export_all)
        self.a_batch = self._act("معالجة دفعة من الصور…", self.batch_dialog, "Ctrl+B")
        self.a_close = self._act("إغلاق الصورة", self.close_doc, "Ctrl+W")
        self.a_undo = self._act("تراجع", self.undo, QKeySequence.Undo, S.SP_ArrowBack)
        self.a_redo = self._act("إعادة", self.redo, QKeySequence.Redo, S.SP_ArrowForward)
        self.a_redo.setShortcuts([QKeySequence.Redo, QKeySequence("Ctrl+Y")])
        self.a_revert = self._act("العودة إلى الأصل", self.revert)
        self.a_copy = self._act("نسخ الصورة", self.copy_image, QKeySequence.Copy)
        self.a_paste = self._act("لصق صورة", self.paste_image, QKeySequence.Paste)
        self.a_compare = self._act("مقارنة قبل/بعد", self.toggle_compare, "C", checkable=True)
        self.a_fit = self._act("ملاءمة الشاشة", lambda: self.canvas.fit(), "Ctrl+0")
        self.a_100 = self._act("الحجم الفعلي 100%", lambda: self.canvas.set_zoom(1.0), "Ctrl+1")
        self.a_zin = self._act("تكبير", lambda: self.canvas.set_zoom(self.canvas.zoom * 1.25), QKeySequence.ZoomIn)
        self.a_zout = self._act("تصغير", lambda: self.canvas.set_zoom(self.canvas.zoom / 1.25), QKeySequence.ZoomOut)
        self.a_models = self._act("إدارة نماذج الذكاء الاصطناعي…", self.models_dialog)
        self.a_settings = self._act("الإعدادات…", self.settings_dialog)
        self.a_help = self._act("دليل سريع", self.help_dialog, "F1")
        self.a_about = self._act("حول البرنامج", self.about_dialog)

        mb = self.menuBar()
        m = mb.addMenu(T("ملف"))
        for a in (self.a_open, self.a_open_dir, self.a_paste, None, self.a_save, self.a_save_as, self.a_export,
                  None, self.a_batch, None, self.a_close):
            m.addSeparator() if a is None else m.addAction(a)
        m.addSeparator()
        m.addAction(self._act("خروج", self.close, QKeySequence.Quit))
        m = mb.addMenu(T("تحرير"))
        for a in (self.a_undo, self.a_redo, self.a_revert, None, self.a_copy):
            m.addSeparator() if a is None else m.addAction(a)
        self.hist_menu = m.addMenu(T("سجل الخطوات"))
        self.hist_menu.aboutToShow.connect(self._fill_history_menu)
        m = mb.addMenu(T("عرض"))
        for a in (self.a_compare, None, self.a_fit, self.a_100, self.a_zin, self.a_zout):
            m.addSeparator() if a is None else m.addAction(a)
        m = mb.addMenu(T("أدوات"))
        m.addAction(self.a_models)
        m.addAction(self.a_settings)
        m = mb.addMenu(T("مساعدة"))
        m.addAction(self.a_help)
        m.addAction(self.a_about)

        tb = self.addToolBar(T("الأدوات"))
        tb.setMovable(False)
        tb.setIconSize(QSize(18, 18))
        tb.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        for a in (self.a_open, self.a_save, None, self.a_undo, self.a_redo, None):
            tb.addSeparator() if a is None else tb.addAction(a)
        tb.addAction(self.a_compare)
        self.hold_btn = QToolButton()
        self.hold_btn.setText(T("اضغط مطولاً لرؤية الأصل"))
        self.hold_btn.pressed.connect(lambda: self._show_before(True))
        self.hold_btn.released.connect(lambda: self._show_before(False))
        tb.addWidget(self.hold_btn)
        tb.addSeparator()
        tb.addAction(self.a_fit)
        tb.addAction(self.a_100)
        tb.addSeparator()
        auto = QToolButton()
        auto.setText("✦ " + T("ترميم شامل بنقرة"))
        auto.setStyleSheet(f"QToolButton{{background:{ACCENT}; color:#1b1b1b; font-weight:bold;"
                           " padding:4px 10px; border-radius:5px}}")
        auto.clicked.connect(self.auto_restore_dialog)
        tb.addWidget(auto)
        tb.addSeparator()
        tb.addAction(self.a_batch)

    def _build_status(self):
        sb = self.statusBar()
        self.msg = QLabel()
        self.prog = QProgressBar()
        self.prog.setFixedWidth(240)
        self.prog.setRange(0, 1000)
        self.prog.setTextVisible(False)
        self.prog.hide()
        self.cancel_btn = QPushButton(T("إلغاء"))
        self.cancel_btn.clicked.connect(self.cancel_task)
        self.cancel_btn.hide()
        self.size_label = QLabel()
        self.pos_label = QLabel()
        self.zoom_label = QLabel()
        self.dev_label = QLabel()
        self.canvas.zoomChanged.connect(lambda z: self.zoom_label.setText(f"{z * 100:.0f}%"))
        sb.addWidget(self.msg, 1)
        sb.addPermanentWidget(self.prog)
        sb.addPermanentWidget(self.cancel_btn)
        sb.addPermanentWidget(self.pos_label)
        sb.addPermanentWidget(self.size_label)
        sb.addPermanentWidget(self.zoom_label)
        sb.addPermanentWidget(self.dev_label)
        QTimer.singleShot(400, lambda: self.dev_label.setText("⚙ " + ai.device_name()))

    def status(self, text, ms=6000):
        self.statusBar().showMessage(text, ms)

    # ------------------------------------------------------------------ التبويبات
    def _restore_tab(self):
        w = QWidget()
        lay = QVBoxLayout(w)

        b = button("✦ ترميم شامل بنقرة واحدة…", self.auto_restore_dialog, primary=True,
                   tip="خدوش، بهتان، تشويش، وجوه، تلوين ورفع دقة… كل ذلك بالترتيب الصحيح")
        lay.addWidget(group("بنقرة واحدة", b, hint="يختار البرنامج أفضل الخطوات لصورتك القديمة، ويمكنك تعديل الاختيار."))

        self.scr_sens = SliderRow("حساسية الكشف", 1, 100, 50)
        lay.addWidget(group(
            "الخدوش والبقع والغبار", self.scr_sens,
            [button("كشف وتحديد", self.detect_scratches, "يحدد الخدوش باللون الأحمر لتراجعها قبل الإصلاح"),
             button("إزالة مباشرة", self.remove_scratches_now)],
            hint="«كشف وتحديد» يلوّن الخدوش بالأحمر لتراجعها بالفرشاة، ثم اضغط «إصلاح المنطقة المحددة»."))

        self.brush_btn = button("🖌 فرشاة التحديد", lambda c: self.set_mode("brush" if c else "view"), checkable=True)
        self.brush_size = SliderRow("حجم الفرشاة", 2, 300, 30)
        self.brush_size.changed.connect(lambda v: setattr(self.canvas, "brush", v))
        self.repair_method = combo([("lama", "ذكي (LaMa) — للتمزق والمناطق الكبيرة"), ("fast", "سريع — للخدوش الرفيعة")])
        self.repair_btn = button("إصلاح المنطقة المحددة", self.repair_selection, primary=True)
        lay.addWidget(group(
            "إصلاح يدوي وحذف العناصر", self.brush_btn, self.brush_size, self.repair_method,
            [self.repair_btn, button("مسح التحديد", lambda: self.canvas.clear_mask())],
            hint="لوّن التمزق أو البقعة أو أي شيء تريد حذفه. الزر الأيمن للمسح، Ctrl + العجلة لتغيير الحجم."))

        self.face_model = combo([("gfpgan", "GFPGAN — طبيعي ومتوازن"), ("codeformer", "CodeFormer — للوجوه شديدة التلف")])
        combo_select(self.face_model, settings.get("face_model"))
        self.face_strength = SliderRow("قوة الاستعادة", 10, 100, 80, "%", tip="أقل = أقرب لملامح الأصل")
        self.face_fidelity = SliderRow("الأمانة للأصل (CodeFormer)", 0, 100, 60, "%")
        self.face_model.currentIndexChanged.connect(self._face_model_changed)
        self._face_model_changed()
        lay.addWidget(group("الوجوه", self.face_model, self.face_strength, self.face_fidelity,
                            [button("استعادة الوجوه", self.restore_faces, primary=True),
                             button("إزالة احمرار العين", self.red_eye)]))

        self.color_model = combo([("deoldify", "DeOldify — ألوان حيوية (255 MB)"),
                                  ("ddcolor", "DDColor — الأكثر واقعية (980 MB)")])
        combo_select(self.color_model, settings.get("color_model"))
        self.color_sat = SliderRow("تشبع الألوان", 30, 200, 100, "%")
        self.color_amount = SliderRow("قوة التلوين", 10, 100, 100, "%")
        lay.addWidget(group("تلوين الصور الأبيض والأسود", self.color_model, self.color_sat, self.color_amount,
                            [button("تلوين الصورة", self.colorize, primary=True),
                             button("إزالة الاصفرار (أبيض وأسود نظيف)", lambda: self.quick(ops.remove_color_cast_sepia, "أبيض وأسود نظيف"))]))

        self.dn_strength = SliderRow("قوة إزالة التشويش", 2, 30, 8)
        lay.addWidget(group("الألوان والوضوح", [
            button("إصلاح البهتان", lambda: self.quick(ops.auto_enhance, "إصلاح البهتان")),
            button("توازن الأبيض", lambda: self.quick(ops.auto_white_balance, "توازن الأبيض"))],
            [button("تباين محلي", lambda: self.quick(lambda i: ops.auto_contrast(i, 2.0), "تباين محلي")),
             button("زيادة الحدة", lambda: self.quick(lambda i: ops.unsharp(i, 0.8, 1.4, 3), "زيادة الحدة"))],
            self.dn_strength,
            button("إزالة التشويش والحبيبات", lambda: self.quick(lambda i: ops.denoise(i, self.dn_strength.value()), "إزالة التشويش"))))

        self.up_model = combo([("esrgan_x2", "×2 — Real-ESRGAN"), ("esrgan_x4", "×4 — Real-ESRGAN"),
                               ("clear_x4", "×4 — سريع وخفيف")])
        lay.addWidget(group("رفع الدقة (تكبير ذكي)", self.up_model, button("رفع الدقة", self.upscale, primary=True),
                            hint="يكبّر الصورة ويضيف تفاصيل حقيقية بدل التمويه. مناسب قبل الطباعة."))
        lay.addStretch(1)
        return w

    def _adjust_tab(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.addWidget(group("تلقائي", [
            button("تحسين تلقائي", lambda: self.quick(ops.auto_enhance, "تحسين تلقائي")),
            button("مستويات تلقائية", lambda: self.quick(ops.auto_levels, "مستويات تلقائية"))],
            [button("توازن الأبيض", lambda: self.quick(ops.auto_white_balance, "توازن الأبيض")),
             button("تباين محلي", lambda: self.quick(lambda i: ops.auto_contrast(i, 2.0), "تباين محلي"))]))
        specs = [
            ("exposure", "التعريض", -100, 100, 0), ("brightness", "السطوع", -100, 100, 0),
            ("contrast", "التباين", -100, 100, 0), ("highlights", "الإضاءات العالية", -100, 100, 0),
            ("shadows", "الظلال", -100, 100, 0), ("saturation", "التشبع", -100, 100, 0),
            ("vibrance", "الحيوية", -100, 100, 0), ("warmth", "الدفء", -100, 100, 0),
            ("tint", "الصبغة", -100, 100, 0), ("clarity", "الوضوح", -100, 100, 0),
            ("sharpness", "الحدة", -100, 100, 0), ("vignette", "التعتيم الجانبي", -100, 100, 0),
            ("grain", "حبيبات الفيلم", 0, 100, 0), ("fade", "بهتان قديم", 0, 100, 0),
        ]
        self.adj = {}
        box = QGroupBox(T("ضبط يدوي"))
        bl = QVBoxLayout(box)
        hint = QLabel(T("انقر مرتين على أي شريط لإرجاعه للصفر."))
        hint.setStyleSheet("color:#9a9a9a; font-size:11px")
        bl.addWidget(hint)
        for key, lab, lo, hi, v in specs:
            s = SliderRow(lab, lo, hi, v)
            s.changed.connect(lambda _v: self.request_preview("adjust"))
            self.adj[key] = s
            bl.addWidget(s)
        row = QHBoxLayout()
        row.addWidget(button("تطبيق", self.apply_adjust, primary=True))
        row.addWidget(button("إعادة ضبط", self.reset_adjust))
        bl.addLayout(row)
        lay.addWidget(box)
        lay.addStretch(1)
        return w

    def _crop_tab(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.addWidget(group("تدوير وقلب", [
            button("↺ 90°", lambda: self.quick(lambda i: ops.rotate90(i, False), "تدوير")),
            button("↻ 90°", lambda: self.quick(lambda i: ops.rotate90(i, True), "تدوير"))],
            [button("قلب أفقي", lambda: self.quick(lambda i: ops.flip(i, True), "قلب أفقي")),
             button("قلب رأسي", lambda: self.quick(lambda i: ops.flip(i, False), "قلب رأسي"))]))

        self.straight = SliderRow("تعديل الميلان", -150, 150, 0, "°", scale=0.1)
        self.straight.changed.connect(lambda _v: self.request_preview("straighten"))
        lay.addWidget(group("استقامة الصورة", self.straight, button("تطبيق الاستقامة", self.apply_straighten),
                            hint="حرّك الشريط حتى يستقيم الأفق أو حافة الإطار. تُقص الحواف الفارغة تلقائياً."))

        self.crop_ratio = combo([(0, "حر"), (-1, "نسبة الصورة الأصلية"), (1.0, "مربع 1:1"),
                                 (1.5, "صورة 15×10 (3:2)"), (2 / 3, "صورة 10×15 (2:3)"), (4 / 3, "4:3"),
                                 (3 / 4, "3:4"), (16 / 9, "16:9 شاشة"), (9 / 16, "9:16 جوال"),
                                 (35 / 45, "صورة شخصية 3.5×4.5")])
        self.crop_ratio.currentIndexChanged.connect(self._crop_ratio_changed)
        self.crop_btn = button("بدء القص", lambda c: self.set_mode("crop" if c else "view"), checkable=True)
        lay.addWidget(group("القص", self.crop_ratio, [self.crop_btn, button("تطبيق القص", self.apply_crop, primary=True)],
                            hint="اسحب المستطيل أو زواياه، ثم اضغط «تطبيق القص»."))

        self.persp_btn = button("تحديد 4 زوايا", lambda c: self.set_mode("points" if c else "view"), checkable=True)
        self.persp_apply = button("تطبيق التصحيح", self.apply_perspective, primary=True)
        self.persp_apply.setEnabled(False)
        lay.addWidget(group("تصحيح المنظور", [self.persp_btn, self.persp_apply],
                            button("مسح النقاط", lambda: (self.canvas.points.clear(), self.canvas.update(), self._points_changed())),
                            hint="إذا صوّرت صورة قديمة بالجوال بزاوية مائلة: انقر على زواياها الأربع ثم «تطبيق التصحيح»."))

        lay.addWidget(group("الصور الممسوحة ضوئياً", button("قص وتعديل تلقائي للمسح", lambda: self.quick(ops.auto_deskew, "قص المسح")),
                            button("فصل عدة صور من مسح واحد", self.split_scan),
                            hint="إذا وضعت عدة صور على زجاج الماسح معاً، يفصلها البرنامج ويفتح كل واحدة على حدة."))
        lay.addWidget(group("الحجم", button("تغيير أبعاد الصورة…", self.resize_dialog)))
        lay.addStretch(1)
        return w

    def _art_tab(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        self.fx_list = QListWidget()
        self.fx_list.setMinimumHeight(360)
        it = QListWidgetItem(T("— بدون تأثير —"))
        it.setData(Qt.UserRole, None)
        self.fx_list.addItem(it)
        for key in ("anime_hayao", "anime_shinkai"):
            it = QListWidgetItem("✦ " + T(ai.MODELS[key]["title"]))
            it.setData(Qt.UserRole, key)
            it.setToolTip(T("ذكاء اصطناعي — يُحمّل النموذج (4 MB) عند أول استخدام"))
            self.fx_list.addItem(it)
        for key, (name, _) in effects.EFFECTS.items():
            it = QListWidgetItem(T(name))
            it.setData(Qt.UserRole, key)
            self.fx_list.addItem(it)
        self.fx_list.setCurrentRow(0)
        self.fx_list.currentRowChanged.connect(lambda _r: self.request_preview("effect"))
        self.fx_strength = SliderRow("قوة التأثير", 0, 100, 100, "%")
        self.fx_strength.changed.connect(lambda _v: self.request_preview("effect"))
        lay.addWidget(group("الأساليب", self.fx_list, self.fx_strength,
                            [button("تطبيق التأثير", self.apply_effect, primary=True),
                             button("إلغاء المعاينة", lambda: self.fx_list.setCurrentRow(0))],
                            hint="اختر أسلوباً لترى معاينة فورية. ✦ = ذكاء اصطناعي."))
        lay.addStretch(1)
        return w

    def _bg_tab(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        self.bg_mode = combo([("blur", "تمويه الخلفية (بورتريه)"), ("transparent", "خلفية شفافة (PNG)"),
                              ("color", "لون ثابت"), ("gray", "خلفية رمادية والشخص ملوّن"),
                              ("image", "صورة أخرى")])
        self.bg_color = ColorButton((255, 255, 255))
        self.bg_blur = SliderRow("قوة التمويه", 3, 80, 25)
        self.bg_image = None
        self.bg_image_btn = button("اختيار صورة الخلفية…", self.pick_bg_image)
        row = QWidget()
        rl = QHBoxLayout(row)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.addWidget(QLabel(T("اللون:")))
        rl.addWidget(self.bg_color)
        rl.addStretch(1)
        lay.addWidget(group("الخلفية", self.bg_mode, row, self.bg_blur, self.bg_image_btn,
                            button("تطبيق على الخلفية", self.apply_background, primary=True),
                            hint="يفصل الذكاء الاصطناعي الشخص أو العنصر الرئيسي عن الخلفية (U²-Net، 168 MB عند أول استخدام)."))

        self.frame_style = combo([("white", "إطار أبيض بسيط"), ("polaroid", "بولارويد"), ("double", "إطار مزدوج"),
                                  ("vintage", "إطار عتيق"), ("rounded", "زوايا دائرية")])
        self.frame_color = ColorButton((255, 255, 255))
        self.frame_size = SliderRow("سُمك الإطار", 1, 20, 5, "%")
        row2 = QWidget()
        r2 = QHBoxLayout(row2)
        r2.setContentsMargins(0, 0, 0, 0)
        r2.addWidget(QLabel(T("اللون:")))
        r2.addWidget(self.frame_color)
        r2.addStretch(1)
        lay.addWidget(group("إطار", self.frame_style, row2, self.frame_size,
                            button("إضافة الإطار", lambda: self.quick(
                                lambda i: ops.add_frame(i, self.frame_style.currentData(), self.frame_color.bgr,
                                                        self.frame_size.value()), "إطار"))))
        lay.addStretch(1)
        return w

    # ------------------------------------------------------------------ المستندات
    def add_doc(self, img, path=None, name=None, select=True):
        d = Doc(img, path, name)
        self.docs.append(d)
        it = QListWidgetItem(d.name)
        it.setIcon(self._thumb(img))
        it.setToolTip(path or d.name)
        self.doc_list.addItem(it)
        if select:
            self.doc_list.setCurrentRow(len(self.docs) - 1)
        return d

    def _thumb(self, img):
        small, _ = ops.resize_max(img, 160)
        return QIcon(QPixmap.fromImage(to_qimage(ops.flatten_alpha(small))))

    def _select_doc(self, row):
        self._end_preview(discard=True)
        if 0 <= row < len(self.docs):
            self.doc = self.docs[row]
            self.canvas.set_image(self.doc.img)
            self.canvas.fit()
            self.fx_cache.clear()
        else:
            self.doc = None
            self.canvas.set_image(None)
        self._refresh_compare()
        self._update_ui()

    def close_doc(self):
        if not self.doc:
            return
        if self.doc.dirty and not self._confirm(T("الصورة فيها تعديلات غير محفوظة. إغلاقها؟")):
            return
        row = self.docs.index(self.doc)
        self.docs.pop(row)
        self.doc_list.takeItem(row)
        if not self.docs:
            self._select_doc(-1)

    def open_paths(self, paths):
        bad = []
        for p in paths:
            if os.path.isdir(p):
                self.open_paths(pipeline.list_images(p))
                continue
            try:
                self.add_doc(ops.imread(p), p)
                settings.set("last_dir", os.path.dirname(p))
            except Exception as e:
                bad.append(f"{os.path.basename(p)}: {e}")
        if bad:
            QMessageBox.warning(self, APP, T("تعذّر فتح بعض الملفات:") + "\n" + "\n".join(bad[:10]))

    def open_files(self):
        files, _ = QFileDialog.getOpenFileNames(self, T("فتح صور"), settings.get("last_dir") or "", OPEN_FILTER)
        if files:
            self.open_paths(files)

    def open_folder(self):
        d = QFileDialog.getExistingDirectory(self, T("فتح مجلد صور"), settings.get("last_dir") or "")
        if d:
            files = pipeline.list_images(d)
            if not files:
                QMessageBox.information(self, APP, T("لا توجد صور في هذا المجلد."))
            elif len(files) > 40 and not self._confirm(T("في المجلد {n} صورة. فتحها كلها؟").format(n=len(files))):
                return
            else:
                self.open_paths(files)

    def _suggest_name(self, d, ext=".jpg"):
        base = os.path.splitext(d.name)[0]
        folder = os.path.dirname(d.path) if d.path else (settings.get("last_dir") or os.path.expanduser("~"))
        if d.img.shape[2] == 4:
            ext = ".png"
        return os.path.join(folder, base + "_restored" + ext)

    def save(self):
        if not self.doc:
            return
        if self.doc.saved_path:
            self._write(self.doc, self.doc.saved_path)
        else:
            self.save_as()

    def save_as(self):
        if not self.doc:
            return
        path, flt = QFileDialog.getSaveFileName(
            self, T("حفظ الصورة"), self._suggest_name(self.doc),
            "JPEG (*.jpg);;PNG (*.png);;WEBP (*.webp);;TIFF (*.tif);;BMP (*.bmp)")
        if not path:
            return
        if not os.path.splitext(path)[1]:
            path += ".jpg"
        if self.doc.img.shape[2] == 4 and os.path.splitext(path)[1].lower() in (".jpg", ".jpeg", ".bmp"):
            if not self._confirm(T("الصورة فيها خلفية شفافة، وصيغة JPG لا تدعم الشفافية فستصبح الخلفية بيضاء. متابعة؟")):
                return
        self._write(self.doc, path)

    def _write(self, d, path):
        try:
            exif = d.exif if settings.get("keep_exif") else None
            ops.imwrite(path, d.img, settings.get("jpeg_quality"), exif)
            d.saved_idx = d.idx
            d.saved_path = path
            settings.set("last_dir", os.path.dirname(path))
            self.status(T("حُفظت: ") + path)
        except Exception as e:
            QMessageBox.critical(self, APP, T("تعذّر الحفظ:") + f"\n{e}")
        self._update_ui()

    def export_all(self):
        if not self.docs:
            return
        d = QFileDialog.getExistingDirectory(self, T("اختر مجلد الحفظ"), settings.get("last_dir") or "")
        if not d:
            return
        n = 0
        for doc in self.docs:
            name = os.path.splitext(doc.name)[0] + "_restored" + (".png" if doc.img.shape[2] == 4 else ".jpg")
            path = os.path.join(d, name)
            ops.imwrite(path, doc.img, settings.get("jpeg_quality"), doc.exif if settings.get("keep_exif") else None)
            doc.saved_idx = doc.idx
            n += 1
        self.status(T("حُفظت {n} صورة في: ").format(n=n) + d)
        self._update_ui()

    def copy_image(self):
        if self.doc:
            QApplication.clipboard().setImage(to_qimage(self.doc.img))
            self.status(T("نُسخت الصورة"))

    def paste_image(self):
        q = QApplication.clipboard().image()
        if q.isNull():
            self.status(T("لا توجد صورة في الحافظة"))
            return
        q = q.convertToFormat(QImage.Format_RGBA8888)
        w, h = q.width(), q.height()
        arr = np.frombuffer(q.constBits(), np.uint8, q.sizeInBytes()).reshape(h, q.bytesPerLine())[:, :w * 4]
        arr = arr.reshape(h, w, 4)
        import cv2
        img = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR) if (arr[:, :, 3] == 255).all() else cv2.cvtColor(arr, cv2.COLOR_RGBA2BGRA)
        self.add_doc(img.copy(), None, T("صورة ملصقة"))

    # ------------------------------------------------------------------ السجل
    def commit(self, img, label, doc=None):
        d = doc or self.doc
        if d is None or img is None:
            return
        d.push(img, T(label))
        d.seg_cache = None
        if d is self.doc:
            self.canvas.set_image(d.img, keep_view=True)
            self.fx_cache.clear()
            self._refresh_compare()
        row = self.docs.index(d)
        self.doc_list.item(row).setIcon(self._thumb(d.img))
        self._update_ui()
        self.status(T("تم: ") + T(label))

    def undo(self):
        if self.doc and self.doc.undo():
            self._after_history()

    def redo(self):
        if self.doc and self.doc.redo():
            self._after_history()

    def revert(self):
        if self.doc and self.doc.idx > 0:
            self.doc.push(self.doc.original, T("العودة إلى الأصل"))
            self._after_history()

    def _after_history(self):
        self._end_preview(discard=True)
        self.canvas.set_image(self.doc.img, keep_view=True)
        self.fx_cache.clear()
        self._refresh_compare()
        self._update_ui()
        self.status(T("الخطوة الحالية: ") + self.doc.history[self.doc.idx][0])

    def _fill_history_menu(self):
        self.hist_menu.clear()
        if not self.doc:
            return
        for i, (label, _) in enumerate(self.doc.history):
            a = self.hist_menu.addAction(f"{i}. {label}")
            a.setCheckable(True)
            a.setChecked(i == self.doc.idx)
            a.triggered.connect(lambda _c=False, k=i: self._goto(k))

    def _goto(self, k):
        self.doc.idx = k
        self._after_history()

    def _update_ui(self):
        has = self.doc is not None
        busy = self.worker is not None
        for a in (self.a_save, self.a_save_as, self.a_close, self.a_copy, self.a_compare, self.a_fit, self.a_100,
                  self.a_revert, self.a_zin, self.a_zout):
            a.setEnabled(has)
        self.a_export.setEnabled(bool(self.docs))
        self.a_undo.setEnabled(has and self.doc.idx > 0 and not busy)
        self.a_redo.setEnabled(has and self.doc.idx < len(self.doc.history) - 1 and not busy)
        self.tabs.setEnabled(has and not busy)
        self.hold_btn.setEnabled(has)
        if has:
            h, w = self.doc.img.shape[:2]
            self.size_label.setText(f"{w} × {h}")
            star = " •" if self.doc.dirty else ""
            self.setWindowTitle(f"{self.doc.name}{star} — {APP}")
        else:
            self.size_label.setText("")
            self.setWindowTitle(f"{APP} — {T('إحياء الصور')}")

    # ------------------------------------------------------------------ المقارنة
    def _refresh_compare(self):
        if self.doc:
            self.canvas.set_before(self.doc.compare_base())
        else:
            self.canvas.set_before(None)

    def toggle_compare(self, on):
        self.canvas.compare = bool(on)
        self.canvas.update()

    def _show_before(self, on):
        self.canvas.show_before = on
        self.canvas.update()

    # ------------------------------------------------------------------ الأوضاع
    def set_mode(self, mode):
        self.canvas.set_mode(mode)
        self.brush_btn.setChecked(mode == "brush")
        self.crop_btn.setChecked(mode == "crop")
        self.persp_btn.setChecked(mode == "points")
        if mode == "brush":
            self.canvas.brush = self.brush_size.value()
            self.status(T("ارسم على المنطقة التالفة. الزر الأيمن يمسح."), 10000)
        elif mode == "points":
            self.status(T("انقر على زوايا الصورة الأربع."), 10000)

    def _tab_changed(self, i):
        prev = self._last_tab
        self._last_tab = i
        # تعديلات غير مطبقة في تبويب الضبط أو الاستقامة أو المعاينة الفنية
        if prev == 1 and self._adjust_dirty():
            if self._confirm(T("تطبيق تعديلات الضبط قبل المتابعة؟")):
                self.apply_adjust()
            else:
                self.reset_adjust()
        if prev == 2:
            if self.straight.value() != 0:
                self.straight.reset()
            if self.canvas.mode in ("crop", "points"):
                self.set_mode("view")
        if prev == 3 and self.fx_list.currentRow() > 0:
            self.fx_list.setCurrentRow(0)
        if i != 0 and self.canvas.mode == "brush":
            self.set_mode("view")
        self._end_preview(discard=True)

    def _crop_ratio_changed(self):
        r = self.crop_ratio.currentData()
        if r == -1 and self.doc:
            o = self.doc.original
            r = o.shape[1] / o.shape[0]
        self.canvas.set_crop_ratio(r or None)
        if not self.crop_btn.isChecked():
            self.set_mode("crop")

    def _points_changed(self):
        self.persp_apply.setEnabled(len(self.canvas.points) == 4)

    def _mask_changed(self):
        pass

    # ------------------------------------------------------------------ المهام الطويلة
    def run_task(self, title, fn, done=None, need=None):
        """fn(progress, cancel) → نتيجة. done(نتيجة). need: نماذج يلزم تحميلها."""
        if self.worker is not None:
            self.status(T("انتظر حتى تنتهي العملية الحالية"))
            return
        if need and not self._ensure_models(need):
            return
        self._end_preview(discard=True)
        self.worker = Worker(fn)
        self.worker.prog.connect(self._on_prog)
        self.worker.ok.connect(lambda r: self._task_done(r, done))
        self.worker.fail.connect(self._task_fail)
        self.msg.setText(T(title) + "…")
        self.prog.setValue(0)
        self.prog.show()
        self.cancel_btn.show()
        QApplication.setOverrideCursor(Qt.BusyCursor)
        self._update_ui()
        self.worker.start()

    def _on_prog(self, f, text):
        self.prog.setValue(int(f * 1000))
        if text:
            self.msg.setText(T(text))

    def _finish_task(self):
        w = self.worker
        self.worker = None
        if w is not None:
            w.wait(2000)
        QApplication.restoreOverrideCursor()
        self.prog.hide()
        self.cancel_btn.hide()
        self.msg.setText("")
        self._update_ui()

    def _task_done(self, res, done):
        self._finish_task()
        if done:
            try:
                done(res)
            except Exception as e:
                traceback.print_exc()
                QMessageBox.critical(self, APP, str(e))

    def _task_fail(self, err):
        self._finish_task()
        if err == "__cancelled__":
            self.status(T("أُلغيت العملية"))
            return
        QMessageBox.warning(self, APP, T("حدث خطأ:") + f"\n{err}")

    def cancel_task(self):
        if self.worker:
            self.worker.cancelled = True
            self.msg.setText(T("جارٍ الإلغاء…"))

    def _ensure_models(self, keys):
        missing = [k for k in dict.fromkeys(keys) if not ai.is_ready(k)]
        if not missing:
            return True
        mb = sum(ai.MODELS[k]["mb"] for k in missing)
        names = "\n".join("• " + T(ai.MODELS[k]["title"]) + f" ({ai.MODELS[k]['mb']:.0f} MB)" for k in missing)
        return self._confirm(T("تحتاج هذه الميزة إلى تحميل النماذج التالية مرة واحدة فقط (المجموع {mb} MB):").format(
            mb=f"{mb:.0f}") + "\n\n" + names + "\n\n" + T("بعد ذلك تعمل دون إنترنت. متابعة التحميل؟"))

    def op(self, title, fn, need=None, label=None):
        """تشغيل عملية على الصورة الحالية وإضافتها للسجل. fn(img, progress, cancel)."""
        if not self.doc:
            return
        d = self.doc
        src = d.img
        self.run_task(title, lambda p, c: fn(src, p, c), lambda r: self.commit(r, label or title, d), need)

    def quick(self, fn, label):
        self.op(label, lambda img, p, c: fn(img))

    # ------------------------------------------------------------------ أوامر الترميم
    def detect_scratches(self):
        if not self.doc:
            return
        src = self.doc.img
        sens = self.scr_sens.value()

        def done(mask):
            self.canvas.set_mask(mask)
            self.set_mode("brush")
            pct = (mask > 0).mean() * 100
            self.status(T("حُدد {p}% من الصورة. راجع التحديد ثم اضغط «إصلاح المنطقة المحددة».").format(p=f"{pct:.1f}"), 15000)
        self.run_task("كشف الخدوش", lambda p, c: ops.detect_scratches(src, sens), done)

    def remove_scratches_now(self):
        sens = self.scr_sens.value()
        self.op("إزالة الخدوش", lambda img, p, c: ops.remove_scratches(img, sens))

    def repair_selection(self):
        if not self.canvas.has_mask():
            QMessageBox.information(self, APP, T("حدّد المنطقة أولاً بالفرشاة أو بزر «كشف وتحديد»."))
            return
        mask = self.canvas.mask.copy()
        method = self.repair_method.currentData()
        if method == "lama":
            fn = lambda img, p, c: ai.inpaint(img, mask, p, c)  # noqa: E731
            need = ["lama"]
        else:
            fn = lambda img, p, c: ops.inpaint_fast(img, mask)  # noqa: E731
            need = None
        d = self.doc
        src = d.img

        def done(r):
            self.commit(r, "إصلاح المنطقة المحددة", d)
            self.canvas.clear_mask()
        self.run_task("إصلاح المنطقة المحددة", lambda p, c: fn(src, p, c), done, need)

    def _face_model_changed(self):
        self.face_fidelity.setVisible(self.face_model.currentData() == "codeformer")
        settings.set("face_model", self.face_model.currentData())

    def restore_faces(self):
        model = self.face_model.currentData()
        st = self.face_strength.value() / 100.0
        fid = self.face_fidelity.value() / 100.0
        d = self.doc
        src = d.img

        def done(res):
            img, n = res
            if n == 0:
                QMessageBox.information(self, APP, T("لم يُعثر على وجوه واضحة في الصورة."))
                return
            self.commit(img, "استعادة الوجوه", d)
            self.status(T("استُعيد {n} وجه").format(n=n))
        self.run_task("استعادة الوجوه", lambda p, c: ai.restore_faces(src, model, st, fid, p, c), done,
                      ["yunet", model])

    def red_eye(self):
        d = self.doc
        src = d.img

        def done(res):
            img, n = res
            if n == 0:
                QMessageBox.information(self, APP, T("لم يُعثر على وجوه واضحة في الصورة."))
                return
            self.commit(img, "إزالة احمرار العين", d)
        self.run_task("إزالة احمرار العين", lambda p, c: ai.red_eye(src, p, c), done, ["yunet"])

    def colorize(self):
        model = self.color_model.currentData()
        settings.set("color_model", model)
        sat = self.color_sat.value() / 100.0
        amt = self.color_amount.value() / 100.0
        self.op("تلوين الصورة", lambda img, p, c: ai.colorize(img, model, amt, sat, progress=p, cancel=c), [model])

    def upscale(self):
        model = self.up_model.currentData()
        h, w = self.doc.img.shape[:2]
        sc = 2 if model == "esrgan_x2" else 4
        if max(h, w) * sc > 16000:
            QMessageBox.warning(self, APP, T("الصورة كبيرة جداً لهذا التكبير. صغّرها أولاً أو اختر ×2."))
            return
        if h * w > 4_000_000 and not self._confirm(T("الصورة كبيرة وقد يستغرق التكبير عدة دقائق على المعالج. متابعة؟")):
            return
        self.op("رفع الدقة", lambda img, p, c: ai.upscale(img, model, progress=p, cancel=c), [model])

    def auto_restore_dialog(self):
        if not self.doc:
            QMessageBox.information(self, APP, T("افتح صورة أولاً."))
            return
        dlg = QDialog(self)
        dlg.setWindowTitle(T("ترميم شامل بنقرة واحدة"))
        lay = QVBoxLayout(dlg)
        info = QLabel(T("اختر الخطوات. ستُطبَّق بالترتيب الأنسب للصور القديمة:"))
        info.setWordWrap(True)
        lay.addWidget(info)
        gray = ops.is_grayscale(self.doc.img)
        checks = {}
        for key, name, needs_ai, default in pipeline.STEPS:
            cb = QCheckBox(T(name) + ("  ✦" if needs_ai else ""))
            on = default or (key == "colorize" and gray)
            if key == "upscale2":
                h, w = self.doc.img.shape[:2]
                on = max(h, w) < 1200
            cb.setChecked(on)
            checks[key] = cb
            lay.addWidget(cb)
        note = QLabel(T("✦ = ذكاء اصطناعي (يُحمَّل النموذج مرة واحدة عند أول استخدام)."))
        note.setStyleSheet("color:#9a9a9a; font-size:11px")
        lay.addWidget(note)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText(T("ابدأ الترميم"))
        bb.button(QDialogButtonBox.Cancel).setText(T("إلغاء"))
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        lay.addWidget(bb)
        if dlg.exec() != QDialog.Accepted:
            return
        steps = {k for k, cb in checks.items() if cb.isChecked()}
        if "upscale4" in steps:
            steps.discard("upscale2")
        if not steps:
            return
        self.op("ترميم شامل", lambda img, p, c: pipeline.run(img, steps, progress=p, cancel=c),
                pipeline.required_models(steps))

    # ------------------------------------------------------------------ القص والتدوير
    def apply_crop(self):
        r = self.canvas.crop_rect
        if not self.doc or r is None or self.canvas.mode != "crop":
            self.set_mode("crop")
            return
        x, y, w, h = r.x(), r.y(), r.width(), r.height()
        self.set_mode("view")
        self.canvas.crop_rect = None
        self.quick(lambda i: ops.crop(i, x, y, w, h), "قص")

    def apply_straighten(self):
        a = self.straight.fvalue()
        if abs(a) < 0.05:
            return
        self.straight.s.blockSignals(True)
        self.straight.reset()
        self.straight.s.blockSignals(False)
        self.straight._on(0)
        self.quick(lambda i: ops.straighten(i, a), "استقامة")

    def apply_perspective(self):
        pts = list(self.canvas.points)
        if len(pts) != 4:
            return
        self.canvas.points = []
        self.set_mode("view")
        self._points_changed()
        self.quick(lambda i: ops.warp_quad(i, pts), "تصحيح المنظور")

    def split_scan(self):
        if not self.doc:
            return
        src = self.doc.img
        base = os.path.splitext(self.doc.name)[0]

        def done(parts):
            if len(parts) < 2:
                QMessageBox.information(self, APP, T("لم يُعثر على أكثر من صورة واحدة في المسح. جرّب «قص وتعديل تلقائي»."))
                return
            for i, p in enumerate(parts):
                self.add_doc(p, None, f"{base}_{i + 1}", select=(i == 0))
            self.status(T("فُصلت {n} صور").format(n=len(parts)))
        self.run_task("فصل الصور", lambda p, c: ops.split_scan(src), done)

    def resize_dialog(self):
        if not self.doc:
            return
        h, w = self.doc.img.shape[:2]
        dlg = QDialog(self)
        dlg.setWindowTitle(T("تغيير أبعاد الصورة"))
        f = QFormLayout(dlg)
        sw, sh = QSpinBox(), QSpinBox()
        for s in (sw, sh):
            s.setRange(8, 30000)
        sw.setValue(w)
        sh.setValue(h)
        lock = QCheckBox(T("الحفاظ على النسبة"))
        lock.setChecked(True)
        pct = QSpinBox()
        pct.setRange(1, 800)
        pct.setValue(100)
        pct.setSuffix("%")
        busy = [False]

        def from_w(v):
            if lock.isChecked() and not busy[0]:
                busy[0] = True
                sh.setValue(max(8, round(v * h / w)))
                busy[0] = False

        def from_h(v):
            if lock.isChecked() and not busy[0]:
                busy[0] = True
                sw.setValue(max(8, round(v * w / h)))
                busy[0] = False

        def from_p(v):
            busy[0] = True
            sw.setValue(max(8, round(w * v / 100)))
            sh.setValue(max(8, round(h * v / 100)))
            busy[0] = False
        sw.valueChanged.connect(from_w)
        sh.valueChanged.connect(from_h)
        pct.valueChanged.connect(from_p)
        f.addRow(T("النسبة:"), pct)
        f.addRow(T("العرض:"), sw)
        f.addRow(T("الارتفاع:"), sh)
        f.addRow(lock)
        tip = QLabel(T("للتكبير بجودة عالية استخدم «رفع الدقة» في تبويب الترميم."))
        tip.setWordWrap(True)
        tip.setStyleSheet("color:#9a9a9a")
        f.addRow(tip)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        f.addRow(bb)
        if dlg.exec() != QDialog.Accepted:
            return
        nw, nh = sw.value(), sh.value()
        import cv2
        self.quick(lambda i: cv2.resize(i, (nw, nh), interpolation=cv2.INTER_AREA if nw < w else cv2.INTER_CUBIC),
                   "تغيير الأبعاد")

    # ------------------------------------------------------------------ المعاينة الحية
    def _preview_source(self):
        if self.preview_src is None or self.preview_src[0] is not self.doc.img:
            target = max(900, int(max(self.canvas.width(), self.canvas.height()) * self.devicePixelRatioF()))
            small, _ = ops.resize_max(self.doc.img, min(target, 1600))
            self.preview_src = (self.doc.img, small)
        return self.preview_src[1]

    def request_preview(self, kind):
        if not self.doc or self.worker is not None:
            return
        self.preview_kind = kind
        if not hasattr(self, "_pv_timer"):
            self._pv_timer = QTimer(self)
            self._pv_timer.setSingleShot(True)
            self._pv_timer.timeout.connect(self._start_preview)
        self._pv_timer.start(60)

    def _preview_fn(self, kind):
        src = self._preview_source()
        if kind == "adjust":
            params = self._adjust_params()
            if not any(v != (1.0 if k == "gamma" else 0) for k, v in params.items()):
                return None
            return lambda p, c: ops.adjust(src, **params)
        if kind == "straighten":
            a = self.straight.fvalue()
            if abs(a) < 0.05:
                return None
            return lambda p, c: ops.straighten(src, a)
        if kind == "effect":
            key = self.fx_list.currentItem().data(Qt.UserRole) if self.fx_list.currentItem() else None
            if not key:
                return None
            amt = self.fx_strength.value() / 100.0
            cached = self.fx_cache.get(key)
            if cached is not None:
                return lambda p, c: ops.blend(src, cached, amt) if src.shape == cached.shape else cached
            if key.startswith("anime"):
                if not ai.is_ready(key):
                    return "need"
                fn = lambda p, c: ai.anime(src, key)  # noqa: E731
            else:
                fn = lambda p, c: effects.EFFECTS[key][1](src)  # noqa: E731

            def run(p, c):
                r = fn(p, c)
                self.fx_cache[key] = r
                return ops.blend(src, r, amt) if src.shape == r.shape else r
            return run
        return None

    def _start_preview(self):
        if self.preview_worker is not None:
            self.preview_pending = True
            return
        kind = self.preview_kind
        fn = self._preview_fn(kind)
        if fn is None:
            self._end_preview(discard=True)
            return
        if fn == "need":
            key = self.fx_list.currentItem().data(Qt.UserRole)
            self.run_task("تحميل النموذج", lambda p, c: ai.download(key, p, c),
                          lambda _r: self.request_preview("effect"), [key])
            return
        self.preview_pending = False
        w = Worker(fn)
        w.gen = getattr(self, "_pv_gen", 0)
        self.preview_worker = w
        w.ok.connect(self._preview_ready)
        w.fail.connect(lambda e: (self._preview_ready(None), self.status(e)))
        self.msg.setText(T("معاينة…"))
        w.start()

    def _preview_ready(self, img):
        w = self.preview_worker
        self.preview_worker = None
        if w:
            w.wait(1000)
        self.msg.setText("")
        if self.preview_pending:
            self.preview_pending = False
            self._start_preview()
            return
        stale = w is not None and w.gen != getattr(self, "_pv_gen", 0)
        if img is not None and self.doc is not None and not stale:
            self.canvas.set_preview(img)
            self.canvas.set_before(self._preview_source())

    def _end_preview(self, discard=True):
        if hasattr(self, "_pv_timer"):
            self._pv_timer.stop()
        self.preview_pending = False
        self._pv_gen = getattr(self, "_pv_gen", 0) + 1   # أي معاينة قيد التنفيذ تصبح قديمة وتُهمل
        if self.doc is not None and discard:
            self.canvas.set_preview(self.doc.img)
            self._refresh_compare()

    # ------------------------------------------------------------------ الضبط
    def _adjust_params(self):
        return {k: s.value() for k, s in self.adj.items()}

    def _adjust_dirty(self):
        return any(s.value() != s.default for s in self.adj.values())

    def reset_adjust(self):
        for s in self.adj.values():
            s.s.blockSignals(True)
            s.reset()
            s.s.blockSignals(False)
            s._on(s.value())
        self._end_preview(discard=True)

    def apply_adjust(self):
        if not self._adjust_dirty():
            return
        params = self._adjust_params()
        for s in self.adj.values():
            s.s.blockSignals(True)
            s.reset()
            s.s.blockSignals(False)
            s.val.setText(str(s.default))
        self.op("ضبط الألوان", lambda img, p, c: ops.adjust(img, **params))

    # ------------------------------------------------------------------ الفن
    def apply_effect(self):
        it = self.fx_list.currentItem()
        key = it.data(Qt.UserRole) if it else None
        if not key:
            return
        amt = self.fx_strength.value() / 100.0
        name = it.text().replace("✦ ", "")
        self.fx_list.blockSignals(True)
        self.fx_list.setCurrentRow(0)
        self.fx_list.blockSignals(False)
        if key.startswith("anime"):
            self.op(name, lambda img, p, c: ai.anime(img, key, amt, progress=p, cancel=c), [key], label=name)
        else:
            fn = effects.EFFECTS[key][1]

            def run(img, p, c):
                r = fn(img)
                return ops.blend(img, r, amt) if r.shape == img.shape else r
            self.op(name, run, label=name)

    # ------------------------------------------------------------------ الخلفية
    def pick_bg_image(self):
        f, _ = QFileDialog.getOpenFileName(self, T("اختيار صورة الخلفية"), settings.get("last_dir") or "", OPEN_FILTER)
        if f:
            try:
                self.bg_image = ops.imread(f)
                combo_select(self.bg_mode, "image")
                self.bg_image_btn.setText(T("الخلفية: ") + os.path.basename(f))
            except Exception as e:
                QMessageBox.warning(self, APP, str(e))

    def apply_background(self):
        mode = self.bg_mode.currentData()
        if mode == "image" and self.bg_image is None:
            self.pick_bg_image()
            if self.bg_image is None:
                return
        color = self.bg_color.bgr
        blur = self.bg_blur.value()
        bg_img = self.bg_image
        d = self.doc
        cache = d.seg_cache if d.seg_cache and d.seg_cache[0] is d.img else None

        def run(img, p, c):
            mask = cache[1] if cache else ai.segment(img, p, c)
            d.seg_cache = (img, mask)
            return ops.apply_background(img, mask, mode, color, blur, bg_img)
        self.op("تغيير الخلفية", run, None if cache else ["u2net"])

    # ------------------------------------------------------------------ دفعة
    def batch_dialog(self):
        dlg = BatchDialog(self)
        if dlg.exec() != QDialog.Accepted:
            return
        files, out, steps, eff, amt, fmt, suffix = dlg.result_values()
        if not files:
            return
        need = pipeline.required_models(steps, eff)
        log = []

        def run(p, c):
            return pipeline.batch(files, out, steps, eff, amt, fmt, suffix, settings.get("jpeg_quality"), p, c, log.append)

        def done(res):
            ok, errors = res
            msg = T("انتهت المعالجة: {ok} من {n} صورة.").format(ok=ok, n=len(files))
            if errors:
                msg += "\n\n" + T("أخطاء:") + "\n" + "\n".join(errors[:15])
            box = QMessageBox(QMessageBox.Information, APP, msg, parent=self)
            openb = box.addButton(T("فتح المجلد"), QMessageBox.ActionRole)
            box.addButton(QMessageBox.Ok)
            box.exec()
            if box.clickedButton() is openb:
                os.startfile(out) if hasattr(os, "startfile") else None
        self.run_task("معالجة دفعة", run, done, need)

    # ------------------------------------------------------------------ النوافذ المساعدة
    def models_dialog(self):
        ModelsDialog(self).exec()

    def settings_dialog(self):
        dlg = QDialog(self)
        dlg.setWindowTitle(T("الإعدادات"))
        f = QFormLayout(dlg)
        lang = combo([("ar", "العربية"), ("en", "English")])
        combo_select(lang, settings.get("lang"))
        dev = combo([("auto", "تلقائي (كرت الشاشة إن وُجد)"), ("cpu", "المعالج فقط")])
        combo_select(dev, settings.get("device"))
        q = QSpinBox()
        q.setRange(50, 100)
        q.setValue(int(settings.get("jpeg_quality")))
        ex = QCheckBox(T("الاحتفاظ ببيانات الصورة (التاريخ والكاميرا)"))
        ex.setChecked(bool(settings.get("keep_exif")))
        f.addRow(T("اللغة:"), lang)
        f.addRow(T("المعالجة:"), dev)
        f.addRow(T("المعالج المستخدم الآن:"), QLabel(ai.device_name()))
        f.addRow(T("جودة JPG:"), q)
        f.addRow(ex)
        md = QLabel(settings.models_dir())
        md.setTextInteractionFlags(Qt.TextSelectableByMouse)
        md.setWordWrap(True)
        f.addRow(T("مجلد النماذج:"), md)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        f.addRow(bb)
        if dlg.exec() != QDialog.Accepted:
            return
        old_lang = settings.get("lang")
        settings.set("jpeg_quality", q.value())
        settings.set("keep_exif", ex.isChecked())
        if dev.currentData() != settings.get("device"):
            settings.set("device", dev.currentData())
            ai.unload()
            self.dev_label.setText("⚙ " + ai.device_name())
        if lang.currentData() != old_lang:
            settings.set("lang", lang.currentData())
            QMessageBox.information(self, APP, T("ستتغير اللغة عند إعادة تشغيل البرنامج."))

    def help_dialog(self):
        dlg = QDialog(self)
        dlg.setWindowTitle(T("دليل سريع"))
        dlg.resize(620, 560)
        lay = QVBoxLayout(dlg)
        tb = QTextBrowser()
        tb.setOpenExternalLinks(True)
        tb.setHtml(HELP_HTML if i18n.is_rtl() else HELP_HTML_EN)
        lay.addWidget(tb)
        bb = QDialogButtonBox(QDialogButtonBox.Close)
        bb.rejected.connect(dlg.reject)
        lay.addWidget(bb)
        dlg.exec()

    def about_dialog(self):
        QMessageBox.about(self, T("حول البرنامج"), f"<h3>{APP} {VERSION}</h3>" + (ABOUT_HTML if i18n.is_rtl() else ABOUT_HTML_EN))

    # ------------------------------------------------------------------ متفرقات
    def _confirm(self, text):
        b = QMessageBox.question(self, APP, text, QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes)
        return b == QMessageBox.Yes

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        paths = [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
        self.open_paths(paths)

    def closeEvent(self, e):
        dirty = [d for d in self.docs if d.dirty]
        if dirty and not self._confirm(T("هناك {n} صورة بتعديلات غير محفوظة. الخروج على أي حال؟").format(n=len(dirty))):
            e.ignore()
            return
        if self.worker:
            self.worker.cancelled = True
            self.worker.wait(3000)
        e.accept()


# ======================================================================= نافذة المعالجة الدفعية
class BatchDialog(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle(T("معالجة دفعة من الصور"))
        self.resize(640, 640)
        lay = QVBoxLayout(self)
        self.files = QListWidget()
        self.files.setSelectionMode(QAbstractItemView.ExtendedSelection)
        row = QHBoxLayout()
        row.addWidget(button("إضافة صور…", self.add_files))
        row.addWidget(button("إضافة مجلد…", self.add_folder))
        row.addWidget(button("إزالة المحدد", lambda: [self.files.takeItem(self.files.row(i)) for i in self.files.selectedItems()]))
        lay.addWidget(QLabel(T("الصور:")))
        lay.addWidget(self.files, 1)
        lay.addLayout(row)

        g = QGroupBox(T("الخطوات"))
        gl = QVBoxLayout(g)
        self.checks = {}
        for key, name, needs_ai, default in pipeline.STEPS:
            cb = QCheckBox(T(name) + ("  ✦" if needs_ai else ""))
            cb.setChecked(default and key != "faces")
            self.checks[key] = cb
            gl.addWidget(cb)
        self.effect = QComboBox()
        self.effect.addItem(T("بدون تأثير فني"), None)
        for key in ("anime_hayao", "anime_shinkai"):
            self.effect.addItem("✦ " + T(ai.MODELS[key]["title"]), key)
        for key, (name, _) in effects.EFFECTS.items():
            self.effect.addItem(T(name), key)
        self.amount = SliderRow("قوة التأثير", 0, 100, 100, "%")
        gl.addWidget(QLabel(T("تأثير فني في النهاية (اختياري):")))
        gl.addWidget(self.effect)
        gl.addWidget(self.amount)
        lay.addWidget(g)

        f = QFormLayout()
        self.out = QLabel(settings.get("last_dir") or os.path.expanduser("~"))
        self.out.setWordWrap(True)
        ob = button("اختيار…", self.pick_out)
        orow = QHBoxLayout()
        orow.addWidget(self.out, 1)
        orow.addWidget(ob)
        f.addRow(T("مجلد الحفظ:"), orow)
        self.fmt = combo([(".jpg", "JPG"), (".png", "PNG"), (".webp", "WEBP"), (".tif", "TIFF")])
        f.addRow(T("الصيغة:"), self.fmt)
        from PySide6.QtWidgets import QLineEdit
        self.suffix = QLineEdit("_restored")
        f.addRow(T("لاحقة اسم الملف:"), self.suffix)
        lay.addLayout(f)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText(T("ابدأ"))
        bb.button(QDialogButtonBox.Cancel).setText(T("إلغاء"))
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def add_files(self):
        fs, _ = QFileDialog.getOpenFileNames(self, T("إضافة صور"), settings.get("last_dir") or "", OPEN_FILTER)
        for f in fs:
            self.files.addItem(f)

    def add_folder(self):
        d = QFileDialog.getExistingDirectory(self, T("إضافة مجلد"), settings.get("last_dir") or "")
        if d:
            for f in pipeline.list_images(d, recursive=True):
                self.files.addItem(f)
            self.out.setText(os.path.join(d, "PhotoRevive"))

    def pick_out(self):
        d = QFileDialog.getExistingDirectory(self, T("مجلد الحفظ"), self.out.text())
        if d:
            self.out.setText(d)

    def _accept(self):
        if self.files.count() == 0:
            QMessageBox.information(self, APP, T("أضف صوراً أولاً."))
            return
        self.accept()

    def result_values(self):
        files = [self.files.item(i).text() for i in range(self.files.count())]
        steps = {k for k, cb in self.checks.items() if cb.isChecked()}
        if "upscale4" in steps:
            steps.discard("upscale2")
        return (files, self.out.text(), steps, self.effect.currentData(), self.amount.value() / 100.0,
                self.fmt.currentData(), self.suffix.text())


# ======================================================================= نافذة النماذج
class ModelsDialog(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.main = parent
        self.setWindowTitle(T("نماذج الذكاء الاصطناعي"))
        self.resize(760, 520)
        lay = QVBoxLayout(self)
        info = QLabel(T("النماذج تُحمَّل مرة واحدة وتعمل بعدها دون إنترنت. يمكنك تحميلها مسبقاً أو حذف ما لا تحتاجه."))
        info.setWordWrap(True)
        lay.addWidget(info)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels([T("النموذج"), T("الحجم"), T("الحالة")])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().hide()
        lay.addWidget(self.table, 1)
        row = QHBoxLayout()
        row.addWidget(button("تحميل المحدد", self.download_selected, primary=True))
        row.addWidget(button("تحميل الأساسيات", self.download_basic,
                             tip="كاشف الوجوه، GFPGAN، DeOldify، رفع الدقة ×2، LaMa، أنمي"))
        row.addWidget(button("حذف المحدد", self.delete_selected))
        row.addWidget(button("فتح المجلد", lambda: os.startfile(settings.models_dir()) if hasattr(os, "startfile") else None))
        row.addStretch(1)
        lay.addLayout(row)
        self.total = QLabel()
        lay.addWidget(self.total)
        bb = QDialogButtonBox(QDialogButtonBox.Close)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self.refresh()

    def refresh(self):
        keys = list(ai.MODELS)
        self.table.setRowCount(len(keys))
        used = 0
        for r, k in enumerate(keys):
            m = ai.MODELS[k]
            ready = ai.is_ready(k)
            if ready:
                used += os.path.getsize(ai.model_path(k))
            it = QTableWidgetItem(T(m["title"]))
            it.setData(Qt.UserRole, k)
            self.table.setItem(r, 0, it)
            self.table.setItem(r, 1, QTableWidgetItem(f"{m['mb']:.0f} MB" if m["mb"] >= 1 else "<1 MB"))
            st = QTableWidgetItem("✔ " + T("جاهز") if ready else T("غير محمّل"))
            st.setForeground(QColor("#7ac77a") if ready else QColor("#aaaaaa"))
            self.table.setItem(r, 2, st)
        self.total.setText(T("المساحة المستخدمة: {mb} MB").format(mb=f"{used / 1e6:.0f}"))

    def _selected(self):
        return [self.table.item(i.row(), 0).data(Qt.UserRole) for i in self.table.selectionModel().selectedRows()]

    def _download(self, keys):
        keys = [k for k in keys if not ai.is_ready(k)]
        if not keys:
            return

        def run(p, c):
            for i, k in enumerate(keys):
                ai.download(k, ai._sub(p, i / len(keys), (i + 1) / len(keys)), c)
        self.main.run_task("تحميل النماذج", run, lambda _r: self.refresh())
        self.accept()

    def download_selected(self):
        self._download(self._selected())

    def download_basic(self):
        self._download(["yunet", "gfpgan", "deoldify", "esrgan_x2", "lama", "anime_hayao", "anime_shinkai"])

    def delete_selected(self):
        for k in self._selected():
            ai.delete(k)
        self.refresh()


HELP_HTML = """
<h3>البداية</h3>
<p>افتح صورة (أو اسحبها إلى النافذة)، ثم جرّب زر <b>✦ ترميم شامل بنقرة</b> في الأعلى. يمكنك المقارنة بين قبل وبعد
بزر <b>مقارنة قبل/بعد</b> (أو حرف C) وسحب الخط في منتصف الصورة.</p>
<h3>ترتيب الترميم المقترح للصور القديمة</h3>
<ol>
<li>قص الصورة وتعديل ميلانها (تبويب «قص وتدوير»).</li>
<li>إزالة الخدوش والبقع، ثم إصلاح التمزقات بالفرشاة والملء الذكي.</li>
<li>إصلاح البهتان والألوان، ثم إزالة التشويش.</li>
<li>استعادة الوجوه.</li>
<li>التلوين (للصور الأبيض والأسود).</li>
<li>رفع الدقة في النهاية.</li>
</ol>
<h3>اختصارات</h3>
<ul>
<li>Ctrl+Z تراجع، Ctrl+Y إعادة، Ctrl+S حفظ، Ctrl+B معالجة دفعة.</li>
<li>عجلة الفأرة للتكبير، والسحب لتحريك الصورة، ونقرتان للتبديل بين الملاءمة و100%.</li>
<li>في وضع الفرشاة: الزر الأيمن يمسح، وCtrl + العجلة يغيّر حجم الفرشاة، وShift + السحب يحرك الصورة.</li>
<li>Ctrl+V للصق صورة من الحافظة، وCtrl+C لنسخ الصورة الحالية.</li>
</ul>
<h3>الخصوصية</h3>
<p>كل المعالجة تتم على جهازك. الإنترنت يُستخدم فقط لتحميل نماذج الذكاء الاصطناعي مرة واحدة.</p>
"""

ABOUT_HTML = """
<p>ترميم الصور القديمة وتعديلها وتحويلها إلى أشكال فنية وكرتونية.</p>
<p>نماذج مفتوحة المصدر مستخدمة: GFPGAN وCodeFormer (استعادة الوجوه)، Real-ESRGAN (رفع الدقة)،
DeOldify وDDColor (التلوين)، LaMa (الملء الذكي)، U²-Net (فصل الخلفية)، AnimeGANv3 (أنمي)، YuNet (كشف الوجوه).
بعض هذه النماذج مرخصة للاستخدام الشخصي وغير التجاري فقط.</p>
"""

HELP_HTML_EN = """
<h3>Getting started</h3>
<p>Open a photo (or drag it onto the window), then try <b>✦ One-click restore</b> at the top. Compare before and after
with <b>Before/After</b> (or the C key) and drag the line across the photo.</p>
<h3>Suggested order for old photos</h3>
<ol>
<li>Crop and straighten (Crop &amp; Rotate tab).</li>
<li>Remove scratches and spots, then repair tears with the brush and smart fill.</li>
<li>Fix fading and colors, then remove noise.</li>
<li>Restore faces.</li>
<li>Colorize (for black &amp; white photos).</li>
<li>Upscale last.</li>
</ol>
<h3>Shortcuts</h3>
<ul>
<li>Ctrl+Z undo, Ctrl+Y redo, Ctrl+S save, Ctrl+B batch.</li>
<li>Mouse wheel zooms, drag to pan, double-click toggles fit / 100%.</li>
<li>Brush mode: right button erases, Ctrl + wheel changes brush size, Shift + drag pans.</li>
<li>Ctrl+V pastes an image from the clipboard, Ctrl+C copies the current image.</li>
</ul>
<h3>Privacy</h3>
<p>All processing happens on your computer. The internet is only used to download the AI models once.</p>
"""

ABOUT_HTML_EN = """
<p>Restore, edit and turn old photos into art and cartoons.</p>
<p>Open-source models used: GFPGAN and CodeFormer (faces), Real-ESRGAN (upscaling), DeOldify and DDColor (colorization),
LaMa (smart fill), U²-Net (background), AnimeGANv3 (anime), YuNet (face detection).
Some of these models are licensed for personal, non-commercial use only.</p>
"""


# ======================================================================= التشغيل
def apply_theme(app):
    app.setStyle("Fusion")
    pal = QPalette()
    bg = QColor(37, 37, 40)
    base = QColor(28, 28, 30)
    text = QColor(232, 232, 232)
    pal.setColor(QPalette.Window, bg)
    pal.setColor(QPalette.WindowText, text)
    pal.setColor(QPalette.Base, base)
    pal.setColor(QPalette.AlternateBase, bg)
    pal.setColor(QPalette.ToolTipBase, QColor(50, 50, 54))
    pal.setColor(QPalette.ToolTipText, text)
    pal.setColor(QPalette.Text, text)
    pal.setColor(QPalette.Button, QColor(52, 52, 56))
    pal.setColor(QPalette.ButtonText, text)
    pal.setColor(QPalette.Highlight, QColor(ACCENT))
    pal.setColor(QPalette.HighlightedText, QColor(20, 20, 20))
    pal.setColor(QPalette.Disabled, QPalette.Text, QColor(120, 120, 120))
    pal.setColor(QPalette.Disabled, QPalette.ButtonText, QColor(120, 120, 120))
    pal.setColor(QPalette.Disabled, QPalette.WindowText, QColor(120, 120, 120))
    app.setPalette(pal)
    app.setStyleSheet(f"""
        QGroupBox {{ border:1px solid #3c3c42; border-radius:8px; margin-top:14px; padding:8px 6px 6px 6px; }}
        QGroupBox::title {{ subcontrol-origin: margin; subcontrol-position: top right; padding:0 6px; color:{ACCENT};
                           font-weight:bold; }}
        QPushButton {{ background:#3a3a40; border:1px solid #4a4a52; border-radius:5px; padding:5px 10px; }}
        QPushButton:hover {{ background:#45454c; }}
        QPushButton:checked {{ background:#5a4a28; border-color:{ACCENT}; }}
        QPushButton[primary="true"] {{ background:{ACCENT}; color:#1b1b1b; font-weight:bold; border:none; }}
        QPushButton[primary="true"]:hover {{ background:#e6b75c; }}
        QPushButton:disabled {{ background:#2e2e32; color:#777; }}
        QTabBar::tab {{ padding:7px 12px; }}
        QTabBar::tab:selected {{ color:{ACCENT}; }}
        QListWidget {{ border:1px solid #3c3c42; border-radius:6px; }}
        QListWidget::item {{ padding:4px; }}
        QSlider::groove:horizontal {{ height:4px; background:#4a4a50; border-radius:2px; }}
        QSlider::handle:horizontal {{ background:{ACCENT}; width:14px; margin:-6px 0; border-radius:7px; }}
        QSlider::sub-page:horizontal {{ background:#8a6a2c; border-radius:2px; }}
        QToolBar {{ spacing:4px; padding:3px; border:none; }}
        QStatusBar QLabel {{ padding:0 6px; }}
    """)
    if not i18n.is_rtl():
        app.setStyleSheet(app.styleSheet().replace("subcontrol-position: top right", "subcontrol-position: top left"))


def selftest(out_path):
    """فحص سريع للنسخة المبنية: هل كل المكتبات موجودة وتعمل؟"""
    lines = []
    try:
        import cv2
        lines.append(f"cv2 {cv2.__version__}")
        lines.append(f"providers {ai.ort().get_available_providers()}")
        img = np.zeros((64, 64, 3), np.uint8)
        effects.cartoon_classic(img)
        lines.append("OK")
    except Exception as e:
        lines.append(f"ERROR {e!r}")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--selftest":
        selftest(sys.argv[2])
        return
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("PhotoRevive.App")
        except Exception:
            pass
    app = QApplication(sys.argv)
    app.setApplicationName(APP)
    if i18n.is_rtl():
        app.setLayoutDirection(Qt.RightToLeft)
    apply_theme(app)
    w = MainWindow()
    w.show()
    files = [a for a in sys.argv[1:] if os.path.exists(a)]
    if files:
        w.open_paths(files)
    ret = app.exec()
    settings.save()
    ai.unload()
    # الخروج المباشر يتجنب أعطالاً نادرة عند تفكيك Qt وONNX Runtime في نهاية البرنامج
    os._exit(ret)


if __name__ == "__main__":
    main()
