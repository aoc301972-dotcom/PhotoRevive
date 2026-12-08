"""
اختبار شامل سريع: المعالجة الكلاسيكية، ونماذج الذكاء الاصطناعي (اختياري)، والواجهة.

python tests/smoke_test.py                 # المعالجة الكلاسيكية فقط
python tests/smoke_test.py --models        # + تحميل النماذج وتشغيلها فعلياً
python tests/smoke_test.py --gui --shots out   # + الواجهة مع لقطات شاشة
"""
import argparse
import os
import sys
import tempfile
import time
import traceback
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))
os.environ.setdefault("PHOTOREVIVE_HOME", os.path.join(tempfile.gettempdir(), "photorevive_test"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

FAILS = []
SAMPLE_URLS = [
    "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/lena.jpg",
    "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/lena.jpg",
]


def check(name, fn):
    t = time.time()
    try:
        r = fn()
        print(f"  OK   {name}  ({time.time() - t:.1f}s)", flush=True)
        return r
    except Exception:
        print(f"  FAIL {name}", flush=True)
        traceback.print_exc()
        FAILS.append(name)
        return None


def sample_image():
    """صورة فيها وجه: Lena من مستودع OpenCV، وإلا صورة صناعية."""
    for url in SAMPLE_URLS:
        try:
            data = urllib.request.urlopen(url, timeout=30).read()
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                return img, True
        except Exception:
            pass
    h, w = 512, 512
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.dstack([(xx / w * 200), (yy / h * 180), np.full((h, w), 120)]).astype(np.uint8)
    cv2.circle(img, (256, 256), 150, (60, 120, 210), -1)
    return img, False


def make_old(img, seed=3):
    """يصنع «صورة قديمة»: بني، باهت، مخدوش، مشوش."""
    rng = np.random.default_rng(seed)
    import effects
    old = effects.sepia(img)
    old = cv2.addWeighted(old, 0.75, np.full_like(old, (150, 170, 185)), 0.25, 0)
    h, w = old.shape[:2]
    for _ in range(7):
        x0 = int(rng.integers(0, w))
        cv2.line(old, (x0, 0), (x0 + int(rng.integers(-60, 60)), h), (235, 240, 245), 1)
    for _ in range(120):
        cv2.circle(old, (int(rng.integers(0, w)), int(rng.integers(0, h))), int(rng.integers(1, 3)),
                   (30, 30, 30) if rng.random() < 0.5 else (240, 240, 240), -1)
    noise = rng.normal(0, 10, old.shape).astype(np.float32)
    old = np.clip(old.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    old = cv2.GaussianBlur(old, (0, 0), 1.0)
    return old


def test_classic(img, outdir):
    import effects
    import ops
    import pipeline
    print("[classic]")
    old = make_old(img)
    check("detect/remove scratches", lambda: ops.remove_scratches(old, 50))
    check("auto_enhance", lambda: ops.auto_enhance(old))
    check("denoise", lambda: ops.denoise(old, 8))
    check("adjust (all sliders)", lambda: ops.adjust(old, 10, 10, 10, 10, 10, 10, 10, 1.1, -10, 10, 10, 10, 10, 10, 10))
    check("straighten", lambda: ops.straighten(old, 3.5))
    check("perspective", lambda: ops.warp_quad(old, [(10, 12), (400, 5), (420, 480), (5, 470)]))
    check("frames", lambda: [ops.add_frame(old, s) for s in ("white", "polaroid", "double", "vintage", "rounded")])
    check("background modes", lambda: [ops.apply_background(old, np.full(old.shape[:2], 200, np.uint8), m)
                                        for m in ("transparent", "color", "gray", "blur")])
    for key, (_, fn) in effects.EFFECTS.items():
        r = check(f"effect {key}", lambda fn=fn: fn(img))
        if r is not None and outdir:
            ops.imwrite(os.path.join(outdir, f"effect_{key}.jpg"), r)
    scan = np.full((1400, 1000, 3), 245, np.uint8)
    scan[100:100 + 300, 100:100 + 400] = cv2.resize(img, (400, 300))
    scan[700:700 + 450, 500:500 + 350] = cv2.resize(old, (350, 450))
    parts = check("split scan", lambda: ops.split_scan(scan))
    if parts is not None and len(parts) != 2:
        FAILS.append(f"split scan found {len(parts)} parts")
    check("pipeline classic", lambda: pipeline.run(old, {"scratches", "enhance", "denoise"}, "cartoon", 0.8))
    tmp = os.path.join(tempfile.gettempdir(), "اختبار صورة.jpg")
    check("unicode save/load", lambda: (ops.imwrite(tmp, old), ops.imread(tmp).shape))
    if outdir:
        ops.imwrite(os.path.join(outdir, "old_input.jpg"), old)


def test_models(img, outdir, only=None):
    import ai
    import ops
    print("[models]")
    keys = only or list(ai.MODELS)
    for k in keys:
        check(f"download {k}", lambda k=k: ai.download(k, None))
    print("  providers:", ai.ort().get_available_providers(), "->", ai.device_name())
    old = make_old(img)

    def save(name, r):
        if r is not None and outdir:
            ops.imwrite(os.path.join(outdir, name), r if not isinstance(r, tuple) else r[0])
        return r
    faces = check("detect faces", lambda: ai.detect_faces(img))
    if faces is not None:
        print("    faces:", len(faces))
        if not faces:
            FAILS.append("no faces detected in sample")
    for m in ("gfpgan", "codeformer"):
        if m in keys:
            r = check(f"restore faces {m}", lambda m=m: save(f"faces_{m}.jpg", ai.restore_faces(old, m, 0.9)))
            if r is not None and r[1] == 0:
                FAILS.append(f"{m}: 0 faces")
    for m in ("esrgan_x2", "esrgan_x4", "clear_x4"):
        if m in keys:
            small = cv2.resize(old, (160, 160))
            r = check(f"upscale {m}", lambda m=m: save(f"upscale_{m}.jpg", ai.upscale(small, m)))
            if r is not None:
                exp = 2 if m == "esrgan_x2" else 4
                if r.shape[0] != 160 * exp:
                    FAILS.append(f"{m}: wrong size {r.shape}")
    gray = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    for m in ("deoldify", "ddcolor"):
        if m in keys:
            r = check(f"colorize {m}", lambda m=m: save(f"color_{m}.jpg", ai.colorize(gray, m)))
            if r is not None and ops.is_grayscale(r):
                FAILS.append(f"{m}: output still gray")
    if "lama" in keys:
        mask = np.zeros(img.shape[:2], np.uint8)
        cv2.rectangle(mask, (200, 200), (300, 260), 255, -1)
        check("lama small", lambda: save("lama.jpg", ai.inpaint(img, mask)))
        big = cv2.resize(img, (1400, 1100))
        mb = np.zeros(big.shape[:2], np.uint8)
        cv2.line(mb, (0, 500), (1399, 560), 255, 6)
        check("lama tiled", lambda: ai.inpaint(big, mb))
    for m in ("anime_hayao", "anime_shinkai"):
        if m in keys:
            check(f"anime {m}", lambda m=m: save(f"{m}.jpg", ai.anime(img, m)))
    if "u2net" in keys:
        mask = check("segment", lambda: ai.segment(img))
        if mask is not None:
            save("bg_blur.jpg", ops.apply_background(img, mask, "blur"))
    check("red eye", lambda: ai.red_eye(img))


def test_gui(img, outdir, with_ai):
    from PySide6.QtCore import QEventLoop, QTimer
    from PySide6.QtWidgets import QApplication, QMessageBox

    import i18n
    import main as M
    import ops
    print(f"[gui lang={i18n.lang()}]")
    app = QApplication.instance() or QApplication(sys.argv)
    if i18n.is_rtl():
        from PySide6.QtCore import Qt
        app.setLayoutDirection(Qt.RightToLeft)
    M.apply_theme(app)
    # لا نوافذ منبثقة أثناء الاختبار
    M.MainWindow._confirm = lambda self, text: True
    for name in ("information", "warning", "critical"):
        setattr(QMessageBox, name, staticmethod(lambda *a, **k: print("    msg:", a[2] if len(a) > 2 else a)))
    w = M.MainWindow()
    w.resize(1500, 920)
    w.show()
    lang = i18n.lang()

    def pump(ms=50):
        loop = QEventLoop()
        QTimer.singleShot(ms, loop.quit)
        loop.exec()

    def wait_idle(timeout=600):
        t = time.time()
        while (w.worker is not None or w.preview_worker is not None) and time.time() - t < timeout:
            pump(50)
        pump(150)

    def shot(name):
        if outdir:
            pump(200)
            w.grab().save(os.path.join(outdir, f"gui_{lang}_{name}.png"))

    shot("empty")
    old = make_old(img)
    path = os.path.join(tempfile.gettempdir(), "old_photo_test.jpg")
    ops.imwrite(path, old)
    check("open", lambda: w.open_paths([path]))
    pump(300)
    assert w.doc is not None
    shot("opened")

    def compare():
        w.a_compare.setChecked(True)
        w.toggle_compare(True)
    check("detect scratches", lambda: (w.detect_scratches(), wait_idle()))
    shot("scratch_mask")
    check("repair fast", lambda: (w.repair_method.setCurrentIndex(1), w.repair_selection(), wait_idle()))
    check("auto enhance", lambda: (w.quick(ops.auto_enhance, "x"), wait_idle()))
    compare()
    shot("restore_tab")
    check("undo/redo", lambda: (w.undo(), w.redo()))

    w.tabs.setCurrentIndex(1)
    w.adj["warmth"].setValue(40)
    w.adj["contrast"].setValue(25)
    wait_idle()
    shot("adjust_tab")
    check("apply adjust", lambda: (w.apply_adjust(), wait_idle()))

    w.tabs.setCurrentIndex(2)
    w.set_mode("crop")
    w.crop_ratio.setCurrentIndex(2)
    pump(100)
    shot("crop_tab")
    check("apply crop", lambda: (w.apply_crop(), wait_idle()))
    w.straight.setValue(40)
    wait_idle()
    check("apply straighten", lambda: (w.apply_straighten(), wait_idle()))

    w.tabs.setCurrentIndex(3)
    for row in range(3, w.fx_list.count()):
        w.fx_list.setCurrentRow(row)
        wait_idle()
    w.fx_list.setCurrentRow(3)
    wait_idle()
    shot("art_tab")
    check("apply effect", lambda: (w.apply_effect(), wait_idle()))

    w.tabs.setCurrentIndex(4)
    check("frame", lambda: (w.quick(lambda i: ops.add_frame(i, "polaroid"), "frame"), wait_idle()))
    shot("frame_tab")

    if with_ai:
        w.tabs.setCurrentIndex(0)
        check("gui revert", w.revert)
        check("gui restore faces", lambda: (w.restore_faces(), wait_idle()))
        check("gui colorize", lambda: (w.colorize(), wait_idle()))
        shot("ai_result")
        check("gui upscale", lambda: (w.up_model.setCurrentIndex(0), w.upscale(), wait_idle()))
        check("gui one-click pipeline", lambda: (w.op("pipe", lambda im, p, c: M.pipeline.run(
            im, {"scratches", "enhance", "faces"}, progress=p, cancel=c)), wait_idle()))
        w.tabs.setCurrentIndex(4)
        check("gui background", lambda: (w.apply_background(), wait_idle()))
        w.tabs.setCurrentIndex(3)
        w.fx_list.setCurrentRow(1)
        wait_idle()
        shot("anime_preview")

    if w.doc.history and len(w.doc.history) < 3:
        FAILS.append("gui: history did not grow")
    out = os.path.join(tempfile.gettempdir(), "gui_saved.jpg")
    check("save", lambda: w._write(w.doc, out))
    check("help/about dialogs exist", lambda: (M.HELP_HTML, M.HELP_HTML_EN))
    for d in w.docs:
        d.saved_idx = d.idx
    w.close()
    pump(200)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", action="store_true")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--gui", action="store_true")
    ap.add_argument("--gui-ai", action="store_true")
    ap.add_argument("--shots", default="")
    a = ap.parse_args()
    if a.shots:
        os.makedirs(a.shots, exist_ok=True)
    img, real = sample_image()
    print("sample:", img.shape, "(real face photo)" if real else "(synthetic)")
    if a.shots:
        cv2.imwrite(os.path.join(a.shots, "sample.jpg"), img)
    test_classic(img, a.shots)
    if a.models:
        test_models(img, a.shots, a.only)
    if a.gui:
        test_gui(img, a.shots, a.gui_ai)
    print()
    sys.stdout.flush()
    if FAILS:
        print("FAILED:", ", ".join(FAILS), flush=True)
        os._exit(1)
    print("ALL OK", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
