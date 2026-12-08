"""
الترجمة: النصوص مكتوبة بالعربية في الكود، وهذا القاموس يعطي مقابلها الإنجليزي.
"""
import settings

LANG = None


def lang():
    global LANG
    if LANG is None:
        import os
        LANG = os.environ.get("PHOTOREVIVE_LANG") or settings.get("lang") or "ar"
    return LANG


def T(text):
    if lang() == "ar" or not text:
        return text
    return EN.get(text, text)


def is_rtl():
    return lang() == "ar"


EN = {}
from i18n_en import EN  # noqa: E402,F811
