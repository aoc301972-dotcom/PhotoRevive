"""
ميزات الذكاء الاصطناعي: استعادة الوجوه، رفع الدقة، التلوين، الملء الذكي، الأنمي، إزالة الخلفية.
كلها تعمل محلياً عبر ONNX Runtime (DirectML على ويندوز لأي كرت شاشة، وإلا المعالج).
النماذج تُحمَّل مرة واحدة عند أول استخدام إلى مجلد بيانات البرنامج.
"""
import os
import threading
import time
import urllib.request

import cv2
import numpy as np

import ops
import settings
from i18n import T

FF = "https://huggingface.co/facefusion/models-3.0.0/resolve/main/"

# المفتاح: (اسم الملف، روابط التحميل، الحجم التقريبي بالميغابايت، الوصف)
MODELS = {
    "yunet": {
        "file": "face_detection_yunet_2023mar.onnx",
        "urls": ["https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
                 "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"],
        "mb": 0.2, "title": "كاشف الوجوه (YuNet)", "group": "faces",
    },
    "gfpgan": {
        "file": "gfpgan_1.4.onnx", "urls": [FF + "gfpgan_1.4.onnx"],
        "mb": 340, "title": "استعادة الوجوه — GFPGAN 1.4 (طبيعي)", "group": "faces",
    },
    "codeformer": {
        "file": "codeformer.onnx", "urls": [FF + "codeformer.onnx"],
        "mb": 377, "title": "استعادة الوجوه — CodeFormer (للصور شديدة التلف)", "group": "faces",
    },
    "esrgan_x2": {
        "file": "real_esrgan_x2.onnx", "urls": [FF + "real_esrgan_x2.onnx"],
        "mb": 67, "title": "رفع الدقة ×2 — Real-ESRGAN", "group": "upscale",
    },
    "esrgan_x4": {
        "file": "real_esrgan_x4.onnx", "urls": [FF + "real_esrgan_x4.onnx"],
        "mb": 67, "title": "رفع الدقة ×4 — Real-ESRGAN", "group": "upscale",
    },
    "clear_x4": {
        "file": "clear_reality_x4.onnx", "urls": [FF + "clear_reality_x4.onnx"],
        "mb": 2, "title": "رفع الدقة ×4 — سريع وخفيف", "group": "upscale",
    },
    "deoldify": {
        "file": "deoldify_artistic.onnx", "urls": [FF + "deoldify_artistic.onnx"],
        "mb": 255, "title": "التلوين — DeOldify (ألوان دافئة وحيوية)", "group": "color",
    },
    "ddcolor": {
        "file": "ddcolor.onnx", "urls": [FF + "ddcolor.onnx"],
        "mb": 980, "title": "التلوين — DDColor (الأكثر واقعية، حجم كبير)", "group": "color",
    },
    "lama": {
        "file": "lama_fp32.onnx", "urls": ["https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx"],
        "mb": 208, "title": "الملء الذكي — LaMa (إصلاح التمزق وحذف العناصر)", "group": "repair",
    },
    "u2net": {
        "file": "u2net.onnx", "urls": ["https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net.onnx"],
        "mb": 168, "title": "فصل الخلفية — U²-Net", "group": "background",
    },
    "anime_hayao": {
        "file": "AnimeGANv3_Hayao_36.onnx",
        "urls": ["https://github.com/TachibanaYoshino/AnimeGANv3/releases/download/v1.1.0/AnimeGANv3_Hayao_36.onnx"],
        "mb": 4, "title": "أنمي — أسلوب هاياو (ألوان ريفية دافئة)", "short": "أنمي — أسلوب هاياو", "group": "art",
    },
    "anime_shinkai": {
        "file": "AnimeGANv3_Shinkai_37.onnx",
        "urls": ["https://github.com/TachibanaYoshino/AnimeGANv3/releases/download/v1.1.0/AnimeGANv3_Shinkai_37.onnx"],
        "mb": 4, "title": "أنمي — أسلوب شينكاي (سماء وألوان مشرقة)", "short": "أنمي — أسلوب شينكاي", "group": "art",
    },
}


class Cancelled(Exception):
    pass


# ======================================================================= التحميل
def model_path(key):
    return os.path.join(settings.models_dir(), MODELS[key]["file"])


def is_ready(key):
    p = model_path(key)
    return os.path.exists(p) and os.path.getsize(p) > 50_000


def download(key, progress=None, cancel=None):
    """تحميل نموذج إن لم يكن موجوداً. progress(fraction, text)."""
    if is_ready(key):
        return model_path(key)
    info = MODELS[key]
    dest = model_path(key)
    part = dest + ".part"
    last_err = None
    for url in info["urls"]:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "PhotoRevive/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as f:
                total = int(r.headers.get("Content-Length") or 0) or int(info["mb"] * 1024 * 1024)
                done = 0
                t0 = time.time()
                while True:
                    if cancel is not None and cancel():
                        raise Cancelled()
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    done += len(chunk)
                    if progress:
                        speed = done / max(time.time() - t0, 1e-3) / 1e6
                        progress(min(done / total, 0.999),
                                 f"{T(info['title'])}: {done / 1e6:.0f} / {total / 1e6:.0f} MB ({speed:.1f} MB/s)")
            if os.path.getsize(part) < 50_000:
                raise IOError("invalid file")
            os.replace(part, dest)
            return dest
        except Cancelled:
            _rm(part)
            raise
        except Exception as e:  # جرّب الرابط التالي
            last_err = e
            _rm(part)
    raise IOError(T("تعذّر تحميل {name}. تأكد من اتصال الإنترنت.").format(name=T(info["title"])) + f"\n{last_err}")


def delete(key):
    unload(key)
    _rm(model_path(key))


def _rm(p):
    try:
        os.remove(p)
    except OSError:
        pass


# ======================================================================= ONNX Runtime
_sessions = {}
_lock = threading.Lock()
_ort = None


def ort():
    global _ort
    if _ort is None:
        import onnxruntime
        onnxruntime.set_default_logger_severity(3)
        _ort = onnxruntime
    return _ort


def device_name():
    try:
        av = ort().get_available_providers()
    except Exception:
        return "—"
    if settings.get("device") == "cpu":
        return "CPU"
    if "CUDAExecutionProvider" in av:
        return "GPU (CUDA)"
    if "DmlExecutionProvider" in av:
        return "GPU (DirectML)"
    return "CPU"


def _providers(cpu=False):
    av = ort().get_available_providers()
    if cpu or settings.get("device") == "cpu" or os.environ.get("PHOTOREVIVE_CPU"):
        return ["CPUExecutionProvider"]
    out = [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider") if p in av]
    return out + ["CPUExecutionProvider"]


def _make_session(path, cpu=False):
    o = ort()
    so = o.SessionOptions()
    so.graph_optimization_level = o.GraphOptimizationLevel.ORT_ENABLE_ALL
    prov = _providers(cpu)
    if "DmlExecutionProvider" in prov:
        so.enable_mem_pattern = False
        so.execution_mode = o.ExecutionMode.ORT_SEQUENTIAL
    try:
        return o.InferenceSession(path, so, providers=prov)
    except Exception:
        if cpu:
            raise
        return o.InferenceSession(path, o.SessionOptions(), providers=["CPUExecutionProvider"])


def session(key, progress=None, cancel=None):
    with _lock:
        s = _sessions.get(key)
        if s is not None:
            return s
    path = download(key, progress, cancel)
    if progress:
        progress(0.0, T("تحميل النموذج في الذاكرة…"))
    s = _make_session(path)
    with _lock:
        _sessions[key] = s
    return s


def unload(key=None):
    with _lock:
        if key is None:
            _sessions.clear()
        else:
            _sessions.pop(key, None)


def _run(key, feeds):
    s = _sessions[key]
    try:
        return s.run(None, feeds)
    except Exception:
        # إذا فشل كرت الشاشة (نفاد الذاكرة مثلاً) نعيد المحاولة على المعالج
        if s.get_providers()[0] == "CPUExecutionProvider":
            raise
        s = _make_session(model_path(key), cpu=True)
        with _lock:
            _sessions[key] = s
        return s.run(None, feeds)


def _fixed(dim, default):
    return dim if isinstance(dim, int) and dim > 0 else default


def _check(cancel):
    if cancel is not None and cancel():
        raise Cancelled()


def _sub(progress, a, b):
    """تقسيم شريط التقدم: يعيد دالة تقدم تغطي المجال [a,b]."""
    if progress is None:
        return None
    return lambda f, t=None: progress(a + (b - a) * f, t)


# ======================================================================= الوجوه
FFHQ_512 = np.array([[0.37691676, 0.46864664], [0.62285697, 0.46912813], [0.50123859, 0.61331904],
                     [0.39308822, 0.72541100], [0.61150205, 0.72490465]], np.float32)


def detect_faces(img, min_score=0.6, progress=None, cancel=None):
    """يعيد قائمة وجوه: dict(box=(x,y,w,h), lm=مصفوفة 5×2, score)."""
    download("yunet", progress, cancel)
    bgr = ops.flatten_alpha(img)
    h, w = bgr.shape[:2]
    # نكبّر الصور الصغيرة ونصغّر الكبيرة حتى يجد الكاشف الوجوه الصغيرة في الصور الجماعية
    target = 1600
    s = target / max(h, w)
    s = min(s, 3.0)
    work = cv2.resize(bgr, (max(1, int(w * s)), max(1, int(h * s))),
                      interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    det = cv2.FaceDetectorYN.create(model_path("yunet"), "", (work.shape[1], work.shape[0]), min_score, 0.3, 5000)
    _, faces = det.detect(work)
    out = []
    if faces is None:
        return out
    for f in faces:
        box = f[:4] / s
        lm = f[4:14].reshape(5, 2) / s
        # ترتيب النقاط: العين اليسرى في الصورة أولاً، ثم اليمنى، ثم الأنف، ثم طرفا الفم
        eyes = lm[:2][np.argsort(lm[:2, 0])]
        mouth = lm[3:5][np.argsort(lm[3:5, 0])]
        lm = np.vstack([eyes, lm[2:3], mouth]).astype(np.float32)
        out.append({"box": tuple(float(v) for v in box), "lm": lm, "score": float(f[14])})
    out.sort(key=lambda d: d["box"][0])
    return out


def _paste_mask(size):
    m = np.zeros((size, size), np.float32)
    pad = int(size * 0.08)
    m[pad:size - pad, pad:size - pad] = 1.0
    return cv2.GaussianBlur(m, (0, 0), size * 0.05)


def restore_faces(img, model="gfpgan", strength=0.8, fidelity=0.6, progress=None, cancel=None):
    """
    يستعيد تفاصيل الوجوه. strength: نسبة مزج النتيجة مع الأصل (للحفاظ على الشبه).
    fidelity: لـ CodeFormer فقط (أعلى = أقرب للأصل، أقل = ترميم أقوى).
    """
    bgr, alpha = ops.split_alpha(img)
    faces = detect_faces(bgr, progress=_sub(progress, 0, 0.05), cancel=cancel)
    if not faces:
        return img, 0
    sess = session(model, _sub(progress, 0.05, 0.4), cancel)
    inputs = sess.get_inputs()
    size = _fixed(inputs[0].shape[2], 512)
    tmpl = FFHQ_512 * size
    paste = _paste_mask(size)
    out = bgr.astype(np.float32)
    H, W = bgr.shape[:2]
    for i, f in enumerate(faces):
        _check(cancel)
        if progress:
            progress(0.4 + 0.6 * i / len(faces), T("الوجه {i} من {n}").format(i=i + 1, n=len(faces)))
        M, _ = cv2.estimateAffinePartial2D(f["lm"], tmpl, method=cv2.LMEDS)
        if M is None:
            continue
        crop = cv2.warpAffine(bgr, M, (size, size), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
        x = crop[:, :, ::-1].astype(np.float32) / 255.0
        x = (x - 0.5) / 0.5
        x = np.expand_dims(x.transpose(2, 0, 1), 0).astype(np.float32)
        feeds = {inputs[0].name: x}
        for extra in inputs[1:]:
            dtype = np.float64 if "double" in extra.type else np.float32
            feeds[extra.name] = np.array([fidelity], dtype=dtype)
        y = _run(model, feeds)[0][0]
        y = np.clip(y, -1, 1)
        y = ((y + 1) / 2).transpose(1, 2, 0)[:, :, ::-1] * 255.0
        y = cv2.resize(y, (size, size)) if y.shape[0] != size else y
        y = crop.astype(np.float32) * (1 - strength) + y * strength
        inv = cv2.invertAffineTransform(M)
        face_back = cv2.warpAffine(y, inv, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        m = cv2.warpAffine(paste, inv, (W, H), flags=cv2.INTER_LINEAR)[..., None]
        out = out * (1 - m) + face_back * m
    if progress:
        progress(1.0, None)
    res = np.clip(out, 0, 255).astype(np.uint8)
    return ops.merge_alpha(res, alpha), len(faces)


def red_eye(img, progress=None, cancel=None):
    faces = detect_faces(img, progress=progress, cancel=cancel)
    centers = []
    radius = 6
    for f in faces:
        eye_dist = float(np.linalg.norm(f["lm"][0] - f["lm"][1]))
        radius = max(radius, eye_dist * 0.18)
        centers += [tuple(f["lm"][0]), tuple(f["lm"][1])]
    if not centers:
        return img, 0
    return ops.fix_red_eye(img, centers, radius), len(faces)


# ======================================================================= رفع الدقة
def upscale(img, model="esrgan_x4", out_scale=None, progress=None, cancel=None):
    """رفع الدقة بالتجزئة إلى مربعات (يعمل على الصور الكبيرة بذاكرة محدودة)."""
    bgr, alpha = ops.split_alpha(img)
    sess = session(model, _sub(progress, 0, 0.15), cancel)
    inp = sess.get_inputs()[0]
    pad = 16
    window = _fixed(inp.shape[2], 256 if model != "clear_x4" else 192)
    core = window - 2 * pad
    H, W = bgr.shape[:2]
    ph = (core - H % core) % core
    pw = (core - W % core) % core
    padded = cv2.copyMakeBorder(bgr, pad, pad + ph, pad, pad + pw, cv2.BORDER_REFLECT_101)
    rgb = padded[:, :, ::-1].astype(np.float32) / 255.0
    rows = (H + ph) // core
    cols = (W + pw) // core
    total = rows * cols
    result = None
    s = None
    n = 0
    for r in range(rows):
        for c in range(cols):
            _check(cancel)
            y0, x0 = r * core, c * core
            tile = rgb[y0:y0 + window, x0:x0 + window]
            x = np.expand_dims(tile.transpose(2, 0, 1), 0)
            y = _run(model, {inp.name: np.ascontiguousarray(x)})[0][0]
            if s is None:
                s = int(round(y.shape[1] / window))
                result = np.zeros(((H + ph) * s, (W + pw) * s, 3), np.uint8)
            y = np.clip(y.transpose(1, 2, 0), 0, 1)[:, :, ::-1] * 255.0
            y = y[pad * s:(pad + core) * s, pad * s:(pad + core) * s]
            result[y0 * s:(y0 + core) * s, x0 * s:(x0 + core) * s] = (y + 0.5).astype(np.uint8)
            n += 1
            if progress:
                progress(0.15 + 0.85 * n / total, T("رفع الدقة: {i} / {n}").format(i=n, n=total))
    result = result[:H * s, :W * s]
    if out_scale and out_scale != s:
        result = cv2.resize(result, (int(W * out_scale), int(H * out_scale)), interpolation=cv2.INTER_AREA)
    return ops.merge_alpha(result, alpha)


# ======================================================================= التلوين
def colorize(img, model="deoldify", strength=1.0, saturation=1.0, size=None, progress=None, cancel=None):
    bgr, alpha = ops.split_alpha(img)
    sess = session(model, _sub(progress, 0, 0.6), cancel)
    _check(cancel)
    if progress:
        progress(0.7, T("تلوين…"))
    inp = sess.get_inputs()[0]
    sz = _fixed(inp.shape[2], size or 512)
    H, W = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray_rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    is_dd = "ddcolor" in model
    if is_dd:
        f = (gray_rgb / 255.0).astype(np.float32)
        L = cv2.cvtColor(f, cv2.COLOR_RGB2LAB)[:, :, :1]
        f = cv2.cvtColor(np.concatenate([L, np.zeros_like(L), np.zeros_like(L)], -1), cv2.COLOR_LAB2RGB)
        x = cv2.resize(f, (sz, sz), interpolation=cv2.INTER_AREA)
    else:
        x = cv2.resize(gray_rgb, (sz, sz), interpolation=cv2.INTER_AREA).astype(np.float32)
    x = np.expand_dims(x.transpose(2, 0, 1), 0).astype(np.float32)
    y = _run(model, {inp.name: x})[0][0].transpose(1, 2, 0)
    if y.shape[2] == 2:   # DDColor يعطي قناتي اللون (a,b) فقط
        ab = cv2.resize(y.astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
        L = cv2.cvtColor((bgr / 255.0).astype(np.float32), cv2.COLOR_BGR2LAB)[:, :, :1]
        lab = np.concatenate([L, ab], -1)
        lab[:, :, 1:] *= saturation
        out = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR) * 255.0, 0, 255).astype(np.uint8)
    else:                 # DeOldify يعطي صورة ملونة، نأخذ منها اللون ونحتفظ بإضاءة الأصل
        if y.max() <= 1.5:
            y = y * 255.0
        col = cv2.resize(np.clip(y, 0, 255).astype(np.uint8), (W, H), interpolation=cv2.INTER_CUBIC)
        col = cv2.cvtColor(col, cv2.COLOR_RGB2BGR)
        lab_c = cv2.cvtColor(col, cv2.COLOR_BGR2LAB).astype(np.float32)
        lab_o = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        lab_c[:, :, 0] = lab_o[:, :, 0]
        lab_c[:, :, 1:] = 128 + (lab_c[:, :, 1:] - 128) * saturation
        out = cv2.cvtColor(np.clip(lab_c, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    out = ops.blend(bgr, out, strength)
    if progress:
        progress(1.0, None)
    return ops.merge_alpha(out, alpha)


# ======================================================================= الملء الذكي (LaMa)
def _lama_once(rgb_win, mask_win, sess):
    ins = sess.get_inputs()
    if ins[0].shape[1] == 1:
        mi, ii = ins[0], ins[1]
    else:
        ii, mi = ins[0], ins[1]
    x = np.expand_dims(rgb_win.transpose(2, 0, 1), 0).astype(np.float32) / 255.0
    m = (mask_win > 127).astype(np.float32)[None, None]
    y = _run("lama", {ii.name: x, mi.name: m})[0][0].transpose(1, 2, 0)
    if y.max() <= 1.5:
        y = y * 255.0
    return np.clip(y, 0, 255)


def inpaint(img, mask, progress=None, cancel=None):
    """ملء المناطق المحددة بمحتوى منطقي (تمزقات، بقع كبيرة، عناصر غير مرغوبة)."""
    bgr, alpha = ops.split_alpha(img)
    if mask is None or not (mask > 127).any():
        return img
    sess = session("lama", _sub(progress, 0, 0.3), cancel)
    S = _fixed(sess.get_inputs()[0].shape[2], 512)
    H, W = bgr.shape[:2]
    m = (mask > 127).astype(np.uint8) * 255
    m = cv2.dilate(m, np.ones((5, 5), np.uint8))
    rgb = bgr[:, :, ::-1]
    out = bgr.astype(np.float32)
    soft = cv2.GaussianBlur(m, (0, 0), 2).astype(np.float32)[..., None] / 255.0

    if max(H, W) <= S * 1.6:
        # الصورة كلها دفعة واحدة
        win = cv2.resize(rgb, (S, S), interpolation=cv2.INTER_AREA)
        mw = cv2.resize(m, (S, S), interpolation=cv2.INTER_NEAREST)
        y = _lama_once(win, mw, sess)
        y = cv2.resize(y, (W, H), interpolation=cv2.INTER_CUBIC)[:, :, ::-1]
        out = out * (1 - soft) + y * soft
    else:
        # مربعات بدقة الصورة الأصلية، فقط حيث يوجد ضرر
        overlap = S // 8
        core = S - 2 * overlap
        tiles = []
        for y0 in range(0, H, core):
            for x0 in range(0, W, core):
                if m[y0:y0 + core, x0:x0 + core].any():
                    tiles.append((y0, x0))
        rgbp = cv2.copyMakeBorder(np.ascontiguousarray(rgb), overlap, S, overlap, S, cv2.BORDER_REFLECT_101)
        mp = cv2.copyMakeBorder(m, overlap, S, overlap, S, cv2.BORDER_CONSTANT, value=0)
        for i, (y0, x0) in enumerate(tiles):
            _check(cancel)
            win = rgbp[y0:y0 + S, x0:x0 + S]
            mw = mp[y0:y0 + S, x0:x0 + S]
            y = _lama_once(win, mw, sess)[:, :, ::-1]
            cy1, cx1 = min(core, H - y0), min(core, W - x0)
            yc = y[overlap:overlap + cy1, overlap:overlap + cx1]
            sc = soft[y0:y0 + cy1, x0:x0 + cx1]
            out[y0:y0 + cy1, x0:x0 + cx1] = out[y0:y0 + cy1, x0:x0 + cx1] * (1 - sc) + yc * sc
            if progress:
                progress(0.3 + 0.7 * (i + 1) / len(tiles), T("الملء الذكي: {i} / {n}").format(i=i + 1, n=len(tiles)))
    if progress:
        progress(1.0, None)
    return ops.merge_alpha(np.clip(out, 0, 255).astype(np.uint8), alpha)


# ======================================================================= أنمي
def anime(img, model="anime_hayao", strength=1.0, max_side=1280, progress=None, cancel=None):
    bgr, alpha = ops.split_alpha(img)
    sess = session(model, _sub(progress, 0, 0.5), cancel)
    _check(cancel)
    if progress:
        progress(0.6, T("تحويل إلى أنمي…"))
    inp = sess.get_inputs()[0]
    H, W = bgr.shape[:2]
    small, _ = ops.resize_max(bgr, max_side)
    h, w = small.shape[:2]

    def m32(v):
        return 256 if v < 256 else v - v % 32
    nhwc = inp.shape[-1] == 3
    fh = _fixed(inp.shape[1] if nhwc else inp.shape[2], m32(h))
    fw = _fixed(inp.shape[2] if nhwc else inp.shape[3], m32(w))
    x = cv2.resize(small, (fw, fh), interpolation=cv2.INTER_AREA)[:, :, ::-1].astype(np.float32) / 127.5 - 1.0
    x = np.expand_dims(x if nhwc else x.transpose(2, 0, 1), 0)
    y = _run(model, {inp.name: np.ascontiguousarray(x)})[0][0]
    if not nhwc or (y.shape[0] == 3 and y.shape[-1] != 3):
        y = y.transpose(1, 2, 0)
    y = ((np.clip(y, -1, 1) + 1) * 127.5)[:, :, ::-1]
    y = cv2.resize(y, (W, H), interpolation=cv2.INTER_CUBIC)
    out = np.clip(y, 0, 255).astype(np.uint8)
    out = ops.blend(bgr, out, strength)
    if progress:
        progress(1.0, None)
    return ops.merge_alpha(out, alpha)


# ======================================================================= فصل الخلفية
def segment(img, progress=None, cancel=None):
    """يعيد قناع العنصر الرئيسي/الشخص (0..255) بنفس حجم الصورة."""
    bgr = ops.flatten_alpha(img)
    sess = session("u2net", _sub(progress, 0, 0.7), cancel)
    _check(cancel)
    inp = sess.get_inputs()[0]
    S = _fixed(inp.shape[2], 320)
    H, W = bgr.shape[:2]
    x = cv2.resize(bgr[:, :, ::-1], (S, S), interpolation=cv2.INTER_AREA).astype(np.float32)
    x = x / max(float(x.max()), 1e-6)
    x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    x = np.expand_dims(x.transpose(2, 0, 1), 0).astype(np.float32)
    y = _run("u2net", {inp.name: x})[0][0, 0]
    y = (y - y.min()) / max(float(y.max() - y.min()), 1e-6)
    m = cv2.resize((y * 255).astype(np.uint8), (W, H), interpolation=cv2.INTER_CUBIC)
    # تنعيم الحواف بالاستعانة بالصورة الأصلية
    m = cv2.GaussianBlur(m, (0, 0), max(1.0, max(H, W) / 1500.0))
    if progress:
        progress(1.0, None)
    return m
