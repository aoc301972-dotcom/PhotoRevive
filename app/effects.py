"""
التأثيرات الفنية والكرتونية (بدون ذكاء اصطناعي).
"""
import cv2
import numpy as np

from ops import add_grain, add_vignette, keep_alpha, resize_max


def _scale(img):
    return max(img.shape[:2]) / 1000.0


def quantize(img, k=8, seed=1):
    """تقليل عدد الألوان إلى k لوناً (k-means على عينة ثم تعميم سريع)."""
    h, w = img.shape[:2]
    data = img.reshape(-1, 3).astype(np.float32)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(data), size=min(len(data), 40000), replace=False)
    sample = data[idx]
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    cv2.setRNGSeed(seed)
    _, _, centers = cv2.kmeans(sample, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    # أقرب مركز لكل بكسل، على دفعات لتوفير الذاكرة
    out = np.empty(len(data), dtype=np.int32)
    cc = (centers ** 2).sum(axis=1)
    step = 400000
    for i in range(0, len(data), step):
        d = data[i:i + step]
        dist = cc[None, :] - 2 * d @ centers.T
        out[i:i + step] = np.argmin(dist, axis=1)
    return centers.astype(np.uint8)[out].reshape(h, w, 3)


def _edges(img, block=9, c=2, blur=5, min_area=None):
    """خطوط الحبر: أبيض = لا خط، أسود = خط. تُحذف النقاط الصغيرة المتناثرة."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.medianBlur(g, blur | 1)
    e = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, block | 1, c)
    s = max(1.0, _scale(img))
    if min_area is None:
        min_area = int(30 * s * s)
    ink = 255 - e
    n, lab, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    small = stats[:, cv2.CC_STAT_AREA] < min_area
    small[0] = False
    ink[small[lab]] = 0
    return 255 - ink


def _smooth(img, passes=5):
    s = _scale(img)
    small, f = resize_max(img, 1200)
    out = small
    for _ in range(passes):
        out = cv2.bilateralFilter(out, 9, 40, 7)
    if f < 1:
        out = cv2.resize(out, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
    del s
    return out


@keep_alpha
def cartoon_classic(img, colors=8, edge=9):
    """كرتون كلاسيكي: ألوان مسطحة وخطوط سوداء."""
    s = max(1.0, _scale(img))
    smooth = _smooth(img, 7)
    flat = quantize(smooth, colors)
    e = _edges(smooth, int(edge * s), 3, int(7 * s))
    return cv2.bitwise_and(flat, flat, mask=e)


@keep_alpha
def cartoon_soft(img, colors=14):
    """كرتون ناعم: ألوان باستيل وخطوط رفيعة خفيفة."""
    s = max(1.0, _scale(img))
    soft = cv2.edgePreservingFilter(img, flags=cv2.RECURS_FILTER, sigma_s=60, sigma_r=0.45)
    flat = quantize(soft, colors)
    flat = cv2.addWeighted(flat, 0.85, soft, 0.15, 0)
    e = _edges(img, int(11 * s), 3, int(7 * s))
    e = cv2.GaussianBlur(e, (3, 3), 0).astype(np.float32)[..., None] / 255.0
    out = flat.astype(np.float32) * (0.35 + 0.65 * e)
    hls = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HLS)
    hls[:, :, 2] = np.clip(hls[:, :, 2].astype(np.int16) + 25, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hls, cv2.COLOR_HLS2BGR)


@keep_alpha
def comic(img, colors=6):
    """قصص مصورة (كوميكس): ألوان قوية، حبر أسود، ونقاط طباعة في الظلال."""
    s = max(1.0, _scale(img))
    smooth = _smooth(img, 4)
    hsv = cv2.cvtColor(smooth, cv2.COLOR_BGR2HSV)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1].astype(np.int16) * 1.5, 0, 255).astype(np.uint8)
    vivid = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    flat = quantize(vivid, colors)
    # نقاط هافتون في المناطق المتوسطة والداكنة
    g = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    h, w = g.shape
    cell = max(4, int(6 * s))
    yy, xx = np.mgrid[0:h, 0:w]
    cy = (yy % cell) - cell / 2
    cx = (xx % cell) - cell / 2
    dist = np.sqrt(cx ** 2 + cy ** 2) / (cell / 2)
    dots = (dist < (1 - g) * 0.9) & (g < 0.6)
    out = flat.copy()
    out[dots] = (out[dots].astype(np.float32) * 0.45).astype(np.uint8)
    e = _edges(smooth, int(9 * s), 3, int(7 * s))
    e = cv2.erode(e, np.ones((2, 2), np.uint8))
    return cv2.bitwise_and(out, out, mask=e)


@keep_alpha
def pop_art(img):
    """بوب آرت: أربع درجات بألوان صارخة."""
    g = cv2.cvtColor(_smooth(img, 3), cv2.COLOR_BGR2GRAY)
    g = cv2.equalizeHist(g)
    palette = np.array([[90, 20, 40], [60, 40, 230], [40, 200, 255], [230, 240, 255]], dtype=np.uint8)  # BGR
    idx = np.clip(g // 64, 0, 3)
    out = palette[idx]
    e = _edges(img, int(9 * max(1, _scale(img))), 4)
    return cv2.bitwise_and(out, out, mask=e)


@keep_alpha
def pencil_sketch(img, darkness=50):
    """رسم بقلم الرصاص (رمادي)."""
    s = max(1.0, _scale(img))
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    inv = 255 - g
    blur = cv2.GaussianBlur(inv, (0, 0), 6 * s)
    sketch = cv2.divide(g, 255 - blur, scale=256)
    gamma = np.interp(darkness, [0, 100], [1.0, 3.0])
    lut = (np.power(np.arange(256) / 255.0, gamma) * 255).astype(np.uint8)
    sketch = cv2.LUT(sketch, lut)
    paper = add_grain(cv2.cvtColor(sketch, cv2.COLOR_GRAY2BGR), 0.12)
    return paper


@keep_alpha
def color_pencil(img):
    """رسم بأقلام ملونة."""
    sk = cv2.cvtColor(pencil_sketch(img, 40), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    soft = cv2.edgePreservingFilter(img, flags=cv2.RECURS_FILTER, sigma_s=40, sigma_r=0.4)
    hls = cv2.cvtColor(soft, cv2.COLOR_BGR2HLS)
    hls[:, :, 1] = np.clip(hls[:, :, 1].astype(np.int16) + 40, 0, 255).astype(np.uint8)
    light = cv2.cvtColor(hls, cv2.COLOR_HLS2BGR).astype(np.float32)
    return np.clip(light * sk[..., None], 0, 255).astype(np.uint8)


@keep_alpha
def line_art(img, thickness=1):
    """خطوط فقط بالأسود على أبيض (مناسب للتلوين اليدوي)."""
    s = max(1.0, _scale(img))
    g = cv2.cvtColor(_smooth(img, 3), cv2.COLOR_BGR2GRAY)
    e = cv2.Canny(g, 40, 110)
    if thickness > 1 or s > 1.5:
        e = cv2.dilate(e, np.ones((2, 2), np.uint8), iterations=max(1, int(thickness * s / 1.5)))
    out = 255 - e
    return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)


@keep_alpha
def watercolor(img):
    """ألوان مائية."""
    small, f = resize_max(img, 1400)
    st = cv2.stylization(small, sigma_s=60, sigma_r=0.55)
    st = cv2.edgePreservingFilter(st, flags=cv2.RECURS_FILTER, sigma_s=30, sigma_r=0.3)
    if f < 1:
        st = cv2.resize(st, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_CUBIC)
    # ألوان أفتح، وورق محبب
    out = cv2.addWeighted(st, 0.88, np.full_like(st, 255), 0.12, 0)
    rng = np.random.default_rng(3)
    h, w = out.shape[:2]
    paper = rng.normal(0, 1, (h // 3 + 1, w // 3 + 1)).astype(np.float32)
    paper = cv2.resize(cv2.GaussianBlur(paper, (0, 0), 1.5), (w, h))
    out = np.clip(out.astype(np.float32) + paper[..., None] * 6, 0, 255).astype(np.uint8)
    return out


def _kuwahara(img, r):
    """مرشح كواهارا: يعطي مظهر ضربات الفرشاة الزيتية."""
    f = img.astype(np.float32)
    lum = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    k = r + 1
    mean = cv2.blur(f, (k, k), borderType=cv2.BORDER_REFLECT)
    m_l = cv2.blur(lum, (k, k), borderType=cv2.BORDER_REFLECT)
    var = cv2.blur(lum * lum, (k, k), borderType=cv2.BORDER_REFLECT) - m_l * m_l
    h, w = lum.shape
    pad = r
    meanp = cv2.copyMakeBorder(mean, pad, pad, pad, pad, cv2.BORDER_REFLECT)
    varp = cv2.copyMakeBorder(var, pad, pad, pad, pad, cv2.BORDER_REFLECT)
    # الأرباع الأربعة حول كل بكسل: الإزاحات بالنسبة لمركز صندوق المتوسط
    off = r // 2 + (0 if r % 2 else 0)
    shifts = [(-off, -off), (-off, off), (off, -off), (off, off)]
    best_var = np.full((h, w), np.inf, np.float32)
    out = np.zeros_like(f)
    for dy, dx in shifts:
        v = varp[pad + dy:pad + dy + h, pad + dx:pad + dx + w]
        m = meanp[pad + dy:pad + dy + h, pad + dx:pad + dx + w]
        sel = v < best_var
        best_var[sel] = v[sel]
        out[sel] = m[sel]
    return np.clip(out, 0, 255).astype(np.uint8)


@keep_alpha
def oil_painting(img, brush=6):
    """لوحة زيتية."""
    small, f = resize_max(img, 1600)
    r = max(2, int(brush * max(1.0, max(small.shape[:2]) / 1000.0)))
    out = _kuwahara(small, r)
    out = _kuwahara(out, max(2, r // 2))
    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1].astype(np.int16) * 1.15, 0, 255).astype(np.uint8)
    out = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    # ملمس خفيف للقماش
    emb = cv2.filter2D(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).astype(np.float32), -1,
                       np.array([[-1, -1, 0], [-1, 0, 1], [0, 1, 1]], np.float32))
    out = np.clip(out.astype(np.float32) + emb[..., None] * 0.08, 0, 255).astype(np.uint8)
    if f < 1:
        out = cv2.resize(out, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_CUBIC)
    return out


@keep_alpha
def pixel_art(img, pixel=12, colors=16):
    """فن البكسل (ألعاب 8-بت)."""
    h, w = img.shape[:2]
    p = max(2, int(max(h, w) / (1200 / pixel)))   # نحو 100 مربع على الضلع الأطول
    small = cv2.resize(img, (max(1, w // p), max(1, h // p)), interpolation=cv2.INTER_AREA)
    small = quantize(small, colors)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


@keep_alpha
def sepia(img):
    """بني عتيق."""
    k = np.array([[0.131, 0.534, 0.272], [0.168, 0.686, 0.349], [0.189, 0.769, 0.393]], np.float32)
    out = cv2.transform(img.astype(np.float32), k)
    return np.clip(out, 0, 255).astype(np.uint8)


@keep_alpha
def vintage(img):
    """صورة قديمة الطراز: ألوان باهتة دافئة، وإطار داكن، وحبيبات."""
    out = sepia(img)
    out = cv2.addWeighted(img, 0.35, out, 0.65, 0)
    out = cv2.addWeighted(out, 0.85, np.full_like(out, (180, 210, 230)), 0.15, 0)
    out = add_vignette(out, 0.55)
    return add_grain(out, 0.35)


@keep_alpha
def black_white(img, contrast=True):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if contrast:
        clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
        g = clahe.apply(g)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


@keep_alpha
def hdr_detail(img):
    """تفاصيل حادة بأسلوب HDR."""
    small, f = resize_max(img, 2000)
    out = cv2.detailEnhance(small, sigma_s=12, sigma_r=0.2)
    if f < 1:
        out = cv2.resize(out, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_CUBIC)
    return out


# الاسم الداخلي: (الاسم الظاهر، الدالة)
EFFECTS = {
    "cartoon": ("كرتون كلاسيكي", cartoon_classic),
    "cartoon_soft": ("كرتون ناعم", cartoon_soft),
    "comic": ("قصص مصورة (كوميكس)", comic),
    "pop_art": ("بوب آرت", pop_art),
    "pencil": ("رسم بالرصاص", pencil_sketch),
    "color_pencil": ("أقلام ملونة", color_pencil),
    "line_art": ("خطوط فقط", line_art),
    "watercolor": ("ألوان مائية", watercolor),
    "oil": ("لوحة زيتية", oil_painting),
    "pixel": ("فن البكسل 8-بت", pixel_art),
    "sepia": ("بني عتيق (سيبيا)", sepia),
    "vintage": ("طابع قديم", vintage),
    "bw": ("أبيض وأسود", black_white),
    "hdr": ("تفاصيل HDR", hdr_detail),
}
