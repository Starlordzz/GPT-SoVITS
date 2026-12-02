import json
import locale
import os
from tools.file_io import read_text


def load_language_list(language):
    return json.loads(read_text(f"./i18n/locale/{language}.json"))


class I18nAuto:
    def __init__(self, language=None):
        if language in ["Auto", None, ""]:
            env_lang = os.environ.get("language", "")
            language = env_lang if env_lang not in ["Auto", ""] else "zh_CN"
        if not os.path.exists(f"./i18n/locale/{language}.json"):
            detected = locale.getdefaultlocale()[0]
            if detected and os.path.exists(f"./i18n/locale/{detected}.json"):
                language = detected
            else:
                language = "zh_CN"
        self.language = language
        self.language_map = load_language_list(language)

    def __call__(self, key):
        return self.language_map.get(key, key)

    def __repr__(self):
        return "Use Language: " + self.language
