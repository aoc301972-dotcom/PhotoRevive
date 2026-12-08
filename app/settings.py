"""
إعدادات البرنامج ومجلد البيانات.
"""
import json
import os


def data_dir():
    base = os.environ.get("PHOTOREVIVE_HOME")
    if not base:
        root = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), ".local", "share")
        base = os.path.join(root, "PhotoRevive")
    os.makedirs(base, exist_ok=True)
    return base


def models_dir():
    d = os.environ.get("PHOTOREVIVE_MODELS") or os.path.join(data_dir(), "models")
    os.makedirs(d, exist_ok=True)
    return d


DEFAULTS = {
    "lang": "ar",
    "device": "auto",          # auto | cpu
    "face_model": "gfpgan",
    "color_model": "deoldify",
    "upscale_model": "esrgan",
    "jpeg_quality": 95,
    "keep_exif": True,
    "last_dir": "",
    "recent": [],
    "presets": {},
}

_path = None
_data = None


def _file():
    global _path
    if _path is None:
        _path = os.path.join(data_dir(), "settings.json")
    return _path


def load():
    global _data
    if _data is not None:
        return _data
    _data = dict(DEFAULTS)
    try:
        with open(_file(), "r", encoding="utf-8") as f:
            _data.update(json.load(f))
    except Exception:
        pass
    return _data


def get(key, default=None):
    return load().get(key, DEFAULTS.get(key, default))


def set(key, value):  # noqa: A001
    load()[key] = value
    save()


def save():
    try:
        tmp = _file() + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(load(), f, ensure_ascii=False, indent=1)
        os.replace(tmp, _file())
    except Exception:
        pass
