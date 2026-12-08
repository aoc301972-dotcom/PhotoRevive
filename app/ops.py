"""
عمليات معالجة الصور الكلاسيكية (بدون ذكاء اصطناعي).
كل الصور مصفوفات numpy بصيغة BGR (uint8)، وقد تحمل قناة شفافية رابعة (BGRA).
"""
import os

import cv2
import numpy as np


# ======================================================================= قراءة وحفظ
def imread(path):
    """قراءة صورة من مسار قد يحتوي حروفاً عربية (cv2.imread لا يدعمها على ويندوز)."""
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        # محاولة أخيرة عبر Pillow (HEIC/بعض صيغ TIFF الغريبة)
        from PIL import Image, ImageOps
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            im = im.convert("RGBA" if "A" in im.getbands() else "RGB")
            arr = np.array(im)
        return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGRA if arr.shape[2] == 4 else cv2.COLOR_RGB2BGR)
    img = _apply_exif_rotation(path, img)
    return normalize(img)


def _apply_exif_rotation(path, img):
    try:
        from PIL import Image
        with Image.open(path) as im:
            o = im.getexif().get(0x0112, 1)
    except Exception:
        return img
    if o == 3:
        return cv2.rotate(img, cv2.ROTATE_180)
    if o == 6:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if o == 8:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img


def normalize(img):
    """تحويل أي صورة إلى BGR أو BGRA بعمق 8 بت."""
    if img.dtype == np.uint16:
        img = (img / 257).astype(np.uint8)
    elif img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 1:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img


def read_exif(path):
    try:
        from PIL import Image
        with Image.open(path) as im:
            return im.info.get("exif")
    except Exception:
        return None


def imwrite(path, img, quality=95, exif=None):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".jpg", ".jpeg", ".bmp") and img.ndim == 3 and img.shape[2] == 4:
        img = flatten_alpha(img)
    if exif and ext in (".jpg", ".jpeg", ".webp", ".png", ".tif", ".tiff"):
        try:
            from PIL import Image
            mode = cv2.COLOR_BGRA2RGBA if img.shape[2] == 4 else cv2.COLOR_BGR2RGB
            im = Image.fromarray(cv2.cvtColor(img, mode))
            # الصورة صارت مستقيمة، فنعيد وسم الاتجاه إلى 1 حتى لا تُدار مرتين
            ex = Image.Exif()
            ex.load(exif)
            ex[0x0112] = 1
            kw = {"exif": ex.tobytes()}
            if ext in (".jpg", ".jpeg", ".webp"):
                kw["quality"] = int(quality)
            im.save(path, **kw)
            return
        except Exception:
            pass
    params = []
    if ext in (".jpg", ".jpeg"):
        params = [cv2.IMWRITE_JPEG_QUALITY, int(quality)]
    elif ext == ".webp":
        params = [cv2.IMWRITE_WEBP_QUALITY, int(quality)]
    elif ext == ".png":
        params = [cv2.IMWRITE_PNG_COMPRESSION, 3]
    ok, buf = cv2.imencode(ext if ext else ".png", img, params)
    if not ok:
        raise IOError("تعذّر حفظ الصورة")
    buf.tofile(path)


# ======================================================================= أدوات مساعدة
def split_alpha(img):
    if img.ndim == 3 and img.shape[2] == 4:
        return img[:, :, :3].copy(), img[:, :, 3].copy()
    return img, None


def merge_alpha(bgr, alpha):
    if alpha is None:
        return bgr
    if alpha.shape[:2] != bgr.shape[:2]:
        alpha = cv2.resize(alpha, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
    return np.dstack([bgr, alpha])


def keep_alpha(fn):
    """مزخرف: يطبّق الدالة على قنوات اللون فقط ويحافظ على الشفافية."""
    def wrapper(img, *a, **kw):
        bgr, alpha = split_alpha(img)
        out = fn(bgr, *a, **kw)
        return merge_alpha(out, alpha)
    wrapper.__name__ = fn.__name__
    wrapper.__doc__ = fn.__doc__
    return wrapper


def flatten_alpha(img, color=(255, 255, 255)):
    bgr, alpha = split_alpha(img)
    if alpha is None:
        return bgr
    a = alpha.astype(np.float32)[..., None] / 255.0
    bg = np.empty_like(bgr)
    bg[:] = color
    return (bgr * a + bg * (1 - a)).astype(np.uint8)


def blend(a, b, amount):
    """مزج b فوق a بنسبة amount (0..1)."""
    amount = float(np.clip(amount, 0, 1))
    if amount >= 0.999:
        return b
    if amount <= 0.001:
        return a
    if a.shape != b.shape:
        b = cv2.resize(b, (a.shape[1], a.shape[0]))
    return cv2.addWeighted(a, 1 - amount, b, amount, 0)


def resize_max(img, max_side):
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s >= 1:
        return img, 1.0
    return cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA), s


def is_grayscale(img, tol=6):
    bgr, _ = split_alpha(img)
    small, _ = resize_max(bgr, 400)
    s = small.astype(np.int16)
    d = np.abs(s[:, :, 0] - s[:, :, 1]) + np.abs(s[:, :, 1] - s[:, :, 2])
    return float(np.mean(d)) < tol


def _lut(fn):
    x = np.arange(256, dtype=np.float32) / 255.0
    return np.clip(fn(x) * 255.0, 0, 255).astype(np.uint8)


# ======================================================================= تعديلات أساسية
@keep_alpha
def adjust(img, brightness=0, contrast=0, saturation=0, vibrance=0, warmth=0, tint=0,
           exposure=0, gamma=1.0, highlights=0, shadows=0, clarity=0, sharpness=0,
           vignette=0, grain=0, fade=0):
    """
    كل القيم من -100 إلى 100 (ما عدا gamma)، والصفر يعني بلا تغيير.
    """
    out = img
    f = out.astype(np.float32) / 255.0

    if exposure:
        f = f * (2.0 ** (exposure / 50.0))
    if brightness:
        f = f + brightness / 200.0
    if contrast:
        c = 1.0 + contrast / 100.0 if contrast > 0 else 1.0 + contrast / 130.0
        f = (f - 0.5) * c + 0.5
    if warmth or tint:
        w = warmth / 400.0
        t = tint / 400.0
        f[:, :, 2] += w          # أحمر
        f[:, :, 0] -= w          # أزرق
        f[:, :, 1] -= t          # أخضر (الصبغة)
    f = np.clip(f, 0, 1)

    if highlights or shadows:
        lum = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        lum = cv2.GaussianBlur(lum, (0, 0), 8)[..., None]
        if shadows:
            mask = np.clip(1.0 - lum * 2.0, 0, 1)
            f = f + mask * (shadows / 250.0) * (1.0 - f) if shadows > 0 else f * (1 + mask * shadows / 250.0)
        if highlights:
            mask = np.clip(lum * 2.0 - 1.0, 0, 1)
            f = f + mask * (highlights / 250.0) * f if highlights > 0 else f * (1 + mask * highlights / 200.0)
        f = np.clip(f, 0, 1)

    if gamma and abs(gamma - 1.0) > 1e-3:
        f = np.power(np.clip(f, 0, 1), 1.0 / gamma)

    if saturation or vibrance:
        hls = cv2.cvtColor(f, cv2.COLOR_BGR2HLS)
        s = hls[:, :, 2]
        if saturation:
            s = s * (1.0 + saturation / 100.0)
        if vibrance:
            s = s + (vibrance / 100.0) * (1.0 - s) * s * 1.5
        hls[:, :, 2] = np.clip(s, 0, 1)
        f = cv2.cvtColor(hls, cv2.COLOR_HLS2BGR)

    if fade:
        a = fade / 100.0
        f = f * (1 - 0.25 * a) + 0.12 * a

    out = np.clip(f * 255.0, 0, 255).astype(np.uint8)

    if clarity:
        blur = cv2.GaussianBlur(out, (0, 0), max(out.shape[:2]) / 80.0)
        out = cv2.addWeighted(out, 1 + clarity / 100.0, blur, -clarity / 100.0, 0)
    if sharpness > 0:
        out = unsharp(out, amount=sharpness / 60.0, radius=1.2)
    elif sharpness < 0:
        out = cv2.GaussianBlur(out, (0, 0), -sharpness / 25.0)
    if vignette:
        out = add_vignette(out, vignette / 100.0)
    if grain:
        out = add_grain(out, grain / 100.0)
    return out


def unsharp(img, amount=1.0, radius=1.5, threshold=0):
    blur = cv2.GaussianBlur(img, (0, 0), radius)
    sharp = cv2.addWeighted(img, 1 + amount, blur, -amount, 0)
    if threshold > 0:
        low = np.abs(img.astype(np.int16) - blur.astype(np.int16)).max(axis=2) < threshold
        sharp[low] = img[low]
    return sharp


def add_vignette(img, strength=0.5):
    h, w = img.shape[:2]
    y, x = np.ogrid[:h, :w]
    cx, cy = w / 2, h / 2
    d = np.sqrt(((x - cx) / cx) ** 2 + ((y - cy) / cy) ** 2) / np.sqrt(2)
    if strength >= 0:
        m = 1 - strength * np.clip(d * 1.4 - 0.3, 0, 1) ** 2
        return np.clip(img.astype(np.float32) * m[..., None], 0, 255).astype(np.uint8)
    m = -strength * np.clip(d * 1.4 - 0.3, 0, 1) ** 2
    f = img.astype(np.float32)
    return np.clip(f + (255 - f) * m[..., None], 0, 255).astype(np.uint8)


def add_grain(img, amount=0.3, seed=7):
    rng = np.random.default_rng(seed)
    h, w = img.shape[:2]
    n = rng.normal(0, 1, (h, w)).astype(np.float32)
    n = cv2.GaussianBlur(n, (0, 0), 0.7)
    f = img.astype(np.float32) + n[..., None] * 40 * amount
    return np.clip(f, 0, 255).astype(np.uint8)


# ======================================================================= ترميم تلقائي
@keep_alpha
def auto_levels(img, clip=0.5):
    """مدّ المستويات لكل قناة (يزيل البهتان والضباب)."""
    out = np.empty_like(img)
    for c in range(3):
        ch = img[:, :, c]
        lo, hi = np.percentile(ch, (clip, 100 - clip))
        if hi - lo < 10:
            out[:, :, c] = ch
            continue
        lut = np.clip((np.arange(256) - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)
        out[:, :, c] = cv2.LUT(ch, lut)
    return out


@keep_alpha
def auto_white_balance(img):
    """توازن الأبيض بطريقة «العالم الرمادي» مع حماية من المبالغة: يزيل الاصفرار والاحمرار."""
    f = img.astype(np.float32)
    means = f.reshape(-1, 3).mean(axis=0) + 1e-6
    gray = means.mean()
    gains = np.clip(gray / means, 0.6, 1.6)
    return np.clip(f * gains, 0, 255).astype(np.uint8)


@keep_alpha
def auto_contrast(img, strength=2.0):
    """تحسين التباين المحلي (CLAHE) على قناة الإضاءة فقط."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    tiles = max(4, min(16, max(img.shape[:2]) // 200))
    clahe = cv2.createCLAHE(clipLimit=strength, tileGridSize=(tiles, tiles))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


@keep_alpha
def auto_enhance(img):
    """إصلاح البهتان: توازن أبيض + مستويات + تباين محلي خفيف."""
    out = img
    if not is_grayscale(img):
        out = auto_white_balance(out)
    out = auto_levels(out)
    out = blend(out, auto_contrast(out, 1.6), 0.6)
    return out


@keep_alpha
def denoise(img, strength=10):
    """إزالة التشويش والحبيبات (strength من 1 إلى 30)."""
    h = float(strength)
    if is_grayscale(img):
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        g = cv2.fastNlMeansDenoising(g, None, h, 7, 21)
        return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    return cv2.fastNlMeansDenoisingColored(img, None, h, h, 7, 21)


@keep_alpha
def remove_color_cast_sepia(img):
    """تحويل الصورة البنية/المصفرّة القديمة إلى أبيض وأسود نظيف (مفيد قبل التلوين)."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.normalize(g, None, 0, 255, cv2.NORM_MINMAX)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def detect_scratches(img, sensitivity=50, dust=True, lines=True):
    """
    كشف الخدوش الرفيعة والبقع والغبار. يعيد قناعاً (255 = تالف).
    sensitivity من 1 (أقل) إلى 100 (أكثر).
    الفكرة: الفرق بين الصورة ونسخة «منظّفة» بالمرشح الوسيط يُظهر العيوب الصغيرة الحادة
    (نقاط وخطوط رفيعة)، ثم نُبقي فقط الأشكال التي تشبه الغبار أو الخدوش.
    """
    bgr, _ = split_alpha(img)
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = g.shape
    scale = max(1.0, max(h, w) / 1200.0)
    k = int(7 * scale) | 1
    k = min(k, 31)
    gf = g.astype(np.float32)
    clean = cv2.medianBlur(g, k).astype(np.float32)
    resid = gf - clean
    # مستوى التشويش الطبيعي في الصورة (تقدير قوي بالانحراف المطلق الوسيط)
    noise = float(np.median(np.abs(resid))) * 1.4826 + 1.0
    factor = float(np.interp(sensitivity, [1, 100], [7.0, 2.6]))
    thr = max(12.0, factor * noise)
    # في المناطق كثيرة التفاصيل (شعر، أوراق شجر) نرفع العتبة حتى لا نعدّ التفاصيل الحقيقية خدوشاً
    win = int(25 * scale) | 1
    local = np.sqrt(cv2.blur(resid * resid, (win, win)))
    local_thr = np.maximum(thr, local * np.interp(sensitivity, [1, 100], [3.2, 2.0]))
    cand = (np.abs(resid) > local_thr).astype(np.uint8) * 255
    # وصل أجزاء الخط الواحد المتقطعة
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    n, lab, stats, _ = cv2.connectedComponentsWithStats(cand, 8)
    max_dust = int(80 * scale * scale)
    min_line = 20 * scale
    keep = np.zeros(n, dtype=bool)
    for i in range(1, n):
        x, y, ww, hh, area = stats[i]
        longest = max(ww, hh)
        thick = area / max(longest, 1)
        if dust and 2 <= area <= max_dust and longest <= 12 * scale:
            keep[i] = True
        elif lines and longest >= min_line and thick <= 4 * scale:
            keep[i] = True
    mask = keep[lab].astype(np.uint8) * 255
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1)
    return mask


@keep_alpha
def inpaint_fast(img, mask, radius=None):
    """ملء المناطق المحددة بطريقة OpenCV (سريعة، مناسبة للخدوش الرفيعة)."""
    if mask is None or not mask.any():
        return img
    if radius is None:
        radius = max(3, int(max(img.shape[:2]) / 400))
    m = (mask > 127).astype(np.uint8) * 255
    return cv2.inpaint(img, m, radius, cv2.INPAINT_TELEA)


@keep_alpha
def remove_scratches(img, sensitivity=50):
    return inpaint_fast(img, detect_scratches(img, sensitivity))


# ======================================================================= هندسة
def rotate90(img, clockwise=True):
    return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE if clockwise else cv2.ROTATE_90_COUNTERCLOCKWISE)


def flip(img, horizontal=True):
    return cv2.flip(img, 1 if horizontal else 0)


def straighten(img, angle):
    """تدوير بزاوية صغيرة مع قص الحواف الفارغة."""
    if abs(angle) < 0.01:
        return img
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    rot = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    a = np.radians(abs(angle))
    # أكبر مستطيل بنفس النسبة داخل الصورة المدارة
    cos, sin = np.cos(a), np.sin(a)
    if w <= 0 or h <= 0:
        return rot
    scale = min(w / (w * cos + h * sin), h / (w * sin + h * cos))
    nw, nh = int(w * scale), int(h * scale)
    x0, y0 = (w - nw) // 2, (h - nh) // 2
    return rot[y0:y0 + nh, x0:x0 + nw].copy()


def crop(img, x, y, w, h):
    H, W = img.shape[:2]
    x, y = max(0, int(x)), max(0, int(y))
    w, h = min(int(w), W - x), min(int(h), H - y)
    if w < 2 or h < 2:
        return img
    return img[y:y + h, x:x + w].copy()


def order_quad(pts):
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)


def warp_quad(img, pts):
    """تصحيح المنظور: يحوّل الشكل الرباعي المحدد إلى مستطيل مستقيم."""
    q = order_quad(pts)
    tl, tr, br, bl = q
    w = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
    h = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
    w, h = max(w, 2), max(h, 2)
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(q, dst)
    return cv2.warpPerspective(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def find_photos_in_scan(img, min_area_ratio=0.03):
    """
    يبحث عن الصور الموضوعة على زجاج الماسح الضوئي ويعيد الأشكال الرباعية لكل منها.
    يفترض أن خلفية الماسح فاتحة (بيضاء) أو داكنة متجانسة.
    """
    bgr, _ = split_alpha(img)
    small, s = resize_max(bgr, 1200)
    g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(g, (5, 5), 0)
    # لون الخلفية من الحواف
    border = np.concatenate([g[:4].ravel(), g[-4:].ravel(), g[:, :4].ravel(), g[:, -4:].ravel()])
    bg = float(np.median(border))
    diff = cv2.absdiff(g, np.full_like(g, int(bg)))
    sat = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[:, :, 1]
    fg = ((diff > 18) | (sat > 40)).astype(np.uint8) * 255
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    area_total = small.shape[0] * small.shape[1]
    quads = []
    for c in contours:
        if cv2.contourArea(c) < area_total * min_area_ratio:
            continue
        rect = cv2.minAreaRect(c)
        box = cv2.boxPoints(rect) / s
        quads.append(box)
    # ترتيب من الأعلى إلى الأسفل ثم من اليمين لليسار
    quads.sort(key=lambda q: (round(q[:, 1].min() / (bgr.shape[0] / 6)), q[:, 0].min()))
    return quads


def split_scan(img):
    """يقص كل صورة موجودة في المسح الضوئي ويعدّلها. يعيد قائمة صور."""
    quads = find_photos_in_scan(img)
    # إذا وُجدت صورة واحدة تغطي كل المسح تقريباً فلا داعي للتقسيم
    results = []
    for q in quads:
        out = warp_quad(img, q)
        trim = max(2, int(min(out.shape[:2]) * 0.006))
        out = out[trim:-trim, trim:-trim]
        if out.shape[0] > 20 and out.shape[1] > 20:
            results.append(out.copy())
    return results


def auto_deskew(img):
    """يكتشف ميلان الصورة الممسوحة ويعدّله تلقائياً."""
    quads = find_photos_in_scan(img, 0.25)
    if not quads:
        return img
    q = max(quads, key=lambda b: cv2.contourArea(b.astype(np.float32)))
    return warp_quad(img, q)


# ======================================================================= عين حمراء وإطارات
@keep_alpha
def fix_red_eye(img, centers, radius):
    """يزيل احمرار العين حول مراكز العيون المعطاة [(x,y), ...]."""
    out = img.copy()
    h, w = img.shape[:2]
    r = int(max(4, radius))
    for (cx, cy) in centers:
        x0, y0 = max(0, int(cx - r)), max(0, int(cy - r))
        x1, y1 = min(w, int(cx + r)), min(h, int(cy + r))
        if x1 <= x0 or y1 <= y0:
            continue
        roi = out[y0:y1, x0:x1].astype(np.float32)
        b, g, rr = roi[:, :, 0], roi[:, :, 1], roi[:, :, 2]
        redness = rr - (g + b) / 2
        m = ((redness > 30) & (rr > 70)).astype(np.uint8)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        circle = ((xx - cx) ** 2 + (yy - cy) ** 2) <= r * r
        m = (m.astype(bool) & circle).astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        m = cv2.GaussianBlur(m, (0, 0), 1.2).astype(np.float32)[..., None] / 255.0
        mean_gb = (g + b) / 2
        fixed = roi.copy()
        fixed[:, :, 2] = mean_gb
        fixed[:, :, 1] = mean_gb
        fixed[:, :, 0] = mean_gb
        roi = roi * (1 - m) + fixed * m
        out[y0:y1, x0:x1] = np.clip(roi, 0, 255).astype(np.uint8)
    return out


def add_frame(img, style="white", color=(255, 255, 255), size=5):
    """إطار حول الصورة: white/polaroid/rounded/shadow. size نسبة مئوية من الضلع الأقصر."""
    img = flatten_alpha(img)
    h, w = img.shape[:2]
    b = max(2, int(min(h, w) * size / 100.0))
    col = tuple(int(c) for c in color)
    if style == "polaroid":
        return cv2.copyMakeBorder(img, b, int(b * 3.5), b, b, cv2.BORDER_CONSTANT, value=col)
    if style == "double":
        inner = cv2.copyMakeBorder(img, max(1, b // 6), max(1, b // 6), max(1, b // 6), max(1, b // 6),
                                   cv2.BORDER_CONSTANT, value=(30, 30, 30))
        return cv2.copyMakeBorder(inner, b, b, b, b, cv2.BORDER_CONSTANT, value=col)
    if style == "rounded":
        r = int(min(h, w) * size / 50.0)
        mask = np.zeros((h, w), np.uint8)
        cv2.rectangle(mask, (r, 0), (w - r, h), 255, -1)
        cv2.rectangle(mask, (0, r), (w, h - r), 255, -1)
        for cx, cy in ((r, r), (w - r - 1, r), (r, h - r - 1), (w - r - 1, h - r - 1)):
            cv2.circle(mask, (cx, cy), r, 255, -1, cv2.LINE_AA)
        return np.dstack([img, mask])
    if style == "vintage":
        out = cv2.copyMakeBorder(img, b, b, b, b, cv2.BORDER_CONSTANT, value=(205, 228, 240))
        return add_vignette(out, 0.25)
    return cv2.copyMakeBorder(img, b, b, b, b, cv2.BORDER_CONSTANT, value=col)


# ======================================================================= خلفية
def apply_background(img, mask, mode="transparent", color=(255, 255, 255), blur=25, bg_image=None):
    """
    mask: قناع الشخص/العنصر (0..255). mode: transparent | color | blur | gray | image
    """
    bgr, _ = split_alpha(img)
    h, w = bgr.shape[:2]
    m = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR) if mask.shape[:2] != (h, w) else mask
    if mode == "transparent":
        return np.dstack([bgr, m])
    a = m.astype(np.float32)[..., None] / 255.0
    if mode == "color":
        bg = np.empty_like(bgr)
        bg[:] = color
    elif mode == "gray":
        g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        bg = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    elif mode == "image" and bg_image is not None:
        bg = flatten_alpha(bg_image)
        bh, bw = bg.shape[:2]
        s = max(w / bw, h / bh)
        bg = cv2.resize(bg, (int(bw * s) + 1, int(bh * s) + 1))
        y0 = (bg.shape[0] - h) // 2
        x0 = (bg.shape[1] - w) // 2
        bg = bg[y0:y0 + h, x0:x0 + w]
    else:  # blur
        k = max(1.0, blur * max(h, w) / 1500.0)
        # تمويه بعد إزاحة العنصر لتجنب الهالة حوله
        filled = inpaint_fast(bgr, cv2.dilate(m, np.ones((9, 9), np.uint8)), radius=5) if m.any() else bgr
        bg = cv2.GaussianBlur(filled, (0, 0), k)
    return (bgr * a + bg * (1 - a)).astype(np.uint8)


def refine_mask(mask, img=None, feather=2):
    m = mask
    if feather > 0:
        m = cv2.GaussianBlur(m, (0, 0), feather)
    return m
