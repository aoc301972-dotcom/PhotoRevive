"""
سلسلة الترميم الشامل (بنقرة واحدة) والمعالجة الدفعية. لا تعتمد على الواجهة.
"""
import os

import ai
import effects
import ops
import settings

# المفتاح: (الاسم الظاهر، يحتاج ذكاءً اصطناعياً؟، مفعّل افتراضياً في الترميم الشامل)
STEPS = [
    ("deskew", "قص الصورة وتعديل ميلانها (للصور الممسوحة)", False, False),
    ("scratches", "إزالة الخدوش والبقع والغبار", False, True),
    ("enhance", "إصلاح البهتان والاصفرار والتباين", False, True),
    ("denoise", "إزالة التشويش والحبيبات", False, True),
    ("faces", "استعادة تفاصيل الوجوه", True, True),
    ("colorize", "تلوين الصور الأبيض والأسود", True, False),
    ("upscale2", "رفع الدقة ×2", True, False),
    ("upscale4", "رفع الدقة ×4", True, False),
]
STEP_NAMES = {k: n for k, n, _, _ in STEPS}


def required_models(steps, effect=None):
    """النماذج التي ستحتاجها خطوات معينة (لتحميلها مسبقاً)."""
    need = []
    if "scratches" in steps:
        need.append("lama")
    if "faces" in steps:
        need += ["yunet", settings.get("face_model") or "gfpgan"]
    if "colorize" in steps:
        need.append(settings.get("color_model") or "deoldify")
    if "upscale2" in steps:
        need.append("esrgan_x2")
    if "upscale4" in steps:
        need.append("esrgan_x4")
    if effect and effect.startswith("anime"):
        need.append(effect)
    return need


def run(img, steps, effect=None, effect_strength=1.0, progress=None, cancel=None, log=None):
    """
    يطبّق الخطوات بالترتيب الصحيح. steps: مجموعة مفاتيح من STEPS.
    effect: مفتاح من effects.EFFECTS أو anime_hayao / anime_shinkai.
    """
    order = [k for k, _, _, _ in STEPS if k in steps]
    if effect:
        order.append("effect")
    n = max(1, len(order))
    out = img

    def sub(i):
        return ai._sub(progress, i / n, (i + 1) / n)

    def note(t):
        if log:
            log(t)

    for i, step in enumerate(order):
        ai._check(cancel)
        if progress:
            progress(i / n, STEP_NAMES.get(step, step))
        if step == "deskew":
            out = ops.auto_deskew(out)
        elif step == "scratches":
            mask = ops.detect_scratches(out, 50)
            if mask.any():
                small_damage = (mask > 0).mean() < 0.002
                if small_damage:
                    out = ops.inpaint_fast(out, mask)
                else:
                    try:
                        out = ai.inpaint(out, mask, sub(i), cancel)
                    except ai.Cancelled:
                        raise
                    except Exception as e:
                        note(f"LaMa: {e}")
                        out = ops.inpaint_fast(out, mask)
        elif step == "enhance":
            out = ops.auto_enhance(out)
        elif step == "denoise":
            out = ops.denoise(out, 7)
        elif step == "faces":
            model = settings.get("face_model") or "gfpgan"
            out, nf = ai.restore_faces(out, model, 0.8, progress=sub(i), cancel=cancel)
            note(f"faces: {nf}")
        elif step == "colorize":
            if ops.is_grayscale(out):
                out = ai.colorize(out, settings.get("color_model") or "deoldify", progress=sub(i), cancel=cancel)
        elif step == "upscale2":
            out = ai.upscale(out, "esrgan_x2", progress=sub(i), cancel=cancel)
        elif step == "upscale4":
            out = ai.upscale(out, "esrgan_x4", progress=sub(i), cancel=cancel)
        elif step == "effect":
            if effect.startswith("anime"):
                out = ai.anime(out, effect, effect_strength, progress=sub(i), cancel=cancel)
            else:
                fn = effects.EFFECTS[effect][1]
                out = ops.blend(out, fn(out), effect_strength) if out.shape[2] == 3 else fn(out)
    if progress:
        progress(1.0, None)
    return out


IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".jfif")


def list_images(folder, recursive=False):
    out = []
    if recursive:
        for root, _, files in os.walk(folder):
            out += [os.path.join(root, f) for f in files if f.lower().endswith(IMAGE_EXT)]
    else:
        out = [os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(IMAGE_EXT)]
    return sorted(out)


def batch(files, out_dir, steps, effect=None, effect_strength=1.0, fmt=".jpg", suffix="_restored",
          quality=95, progress=None, cancel=None, log=None):
    """معالجة مجموعة صور. يعيد (عدد الناجحة، قائمة الأخطاء)."""
    os.makedirs(out_dir, exist_ok=True)
    ok, errors = 0, []
    n = len(files)
    for i, path in enumerate(files):
        ai._check(cancel)
        name = os.path.splitext(os.path.basename(path))[0]
        if progress:
            progress(i / n, f"{i + 1} / {n}: {os.path.basename(path)}")
        try:
            img = ops.imread(path)
            res = run(img, steps, effect, effect_strength, ai._sub(progress, i / n, (i + 1) / n), cancel, log)
            ext = fmt
            if res.shape[2] == 4 and fmt in (".jpg", ".jpeg"):
                ext = ".png"
            dest = os.path.join(out_dir, name + suffix + ext)
            k = 2
            while os.path.exists(dest):
                dest = os.path.join(out_dir, f"{name}{suffix}_{k}{ext}")
                k += 1
            ops.imwrite(dest, res, quality, ops.read_exif(path) if settings.get("keep_exif") else None)
            ok += 1
        except ai.Cancelled:
            raise
        except Exception as e:
            errors.append(f"{os.path.basename(path)}: {e}")
    if progress:
        progress(1.0, None)
    return ok, errors
