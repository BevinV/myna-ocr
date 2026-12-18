"""Scripts the recognizer reads: their languages (FinePDFs configs), how their text splits into
words, direction, and which characters belong to them.

SPACED scripts cut training snippets at spaces; the others (no spaces between words) at any
character.  RTL scripts are trained in visual order (left to right as drawn) and turned back into
logical order after reading (myna_ocr.recognize.to_logical).
"""
import unicodedata

SCRIPTS = {
    # code: (FinePDFs languages, Google Fonts / system font dir names, spaced, rtl, Unicode name prefixes)
    "Latn": (("eng_Latn", "deu_Latn", "fra_Latn", "spa_Latn", "por_Latn", "ita_Latn", "nld_Latn", "pol_Latn", "ces_Latn",
              "slk_Latn", "hun_Latn", "ron_Latn", "tur_Latn", "vie_Latn", "ind_Latn", "swe_Latn", "dan_Latn", "nob_Latn",
              "fin_Latn", "ekk_Latn", "lit_Latn", "lvs_Latn", "slv_Latn", "hrv_Latn", "cat_Latn", "isl_Latn", "hau_Latn",
              "yor_Latn", "swh_Latn"), ("Latn",), True, False, ("LATIN",)),
    # handwriting look for Latin text: the same letters, drawn with OFL handwriting fonts (not a script of its own;
    # script_of never returns it)
    "HndL": (("eng_Latn", "deu_Latn", "fra_Latn", "spa_Latn", "por_Latn", "ita_Latn", "nld_Latn", "pol_Latn", "swe_Latn",
              "dan_Latn", "nob_Latn", "fin_Latn", "ces_Latn", "tur_Latn"), ("HndL",), True, False, ("~HANDWRITING~",)),
    "Cyrl": (("rus_Cyrl", "ukr_Cyrl", "bul_Cyrl", "srp_Cyrl", "mkd_Cyrl", "bel_Cyrl", "kaz_Cyrl"), ("Cyrl",), True, False, ("CYRILLIC",)),
    "Grek": (("ell_Grek",), ("Grek",), True, False, ("GREEK",)),
    "Hani": (("cmn_Hani",), ("Hani",), False, False, ("CJK",)),
    "Jpan": (("jpn_Jpan",), ("Jpan",), False, False, ("CJK", "HIRAGANA", "KATAKANA")),
    "Hang": (("kor_Hang",), ("Hang",), True, False, ("HANGUL", "CJK")),
    "Thai": (("tha_Thai",), ("Thai",), False, False, ("THAI",)),
    "Laoo": (("lao_Laoo",), ("Laoo",), False, False, ("LAO",)),
    "Khmr": (("khm_Khmr",), ("Khmr",), False, False, ("KHMER",)),
    "Mymr": (("mya_Mymr",), ("Mymr",), False, False, ("MYANMAR",)),
    "Hebr": (("heb_Hebr",), ("Hebr",), True, True, ("HEBREW",)),
    "Arab": (("arb_Arab", "fas_Arab", "urd_Arab"), ("Arab",), True, True, ("ARABIC",)),
    "Armn": (("hye_Armn",), ("Armn",), True, False, ("ARMENIAN",)),
    "Geor": (("kat_Geor",), ("Geor",), True, False, ("GEORGIAN",)),
    "Ethi": (("amh_Ethi", "tir_Ethi"), ("Ethi",), True, False, ("ETHIOPIC",)),
    "Deva": (("hin_Deva", "mar_Deva", "npi_Deva"), ("Deva",), True, False, ("DEVANAGARI",)),
    "Beng": (("ben_Beng", "asm_Beng"), ("Beng",), True, False, ("BENGALI",)),
    "Guru": (("pan_Guru",), ("Guru",), True, False, ("GURMUKHI",)),
    "Gujr": (("guj_Gujr",), ("Gujr",), True, False, ("GUJARATI",)),
    "Orya": (("ory_Orya",), ("Orya",), True, False, ("ORIYA",)),
    "Taml": (("tam_Taml",), ("Taml",), True, False, ("TAMIL",)),
    "Telu": (("tel_Telu",), ("Telu",), True, False, ("TELUGU",)),
    "Knda": (("kan_Knda",), ("Knda",), True, False, ("KANNADA",)),
    "Mlym": (("mal_Mlym",), ("Mlym",), True, False, ("MALAYALAM",)),
    "Sinh": (("sin_Sinh",), ("Sinh",), True, False, ("SINHALA",)),
}

# fc-list :lang=xx  -> installed system fonts per script (added to the Google Fonts ones)
FC_LANG = {"Latn": "en", "Cyrl": "ru", "Grek": "el", "Hani": "zh-cn", "Jpan": "ja", "Hang": "ko", "Thai": "th",
           "Laoo": "lo", "Khmr": "km", "Mymr": "my", "Hebr": "he", "Arab": "ar", "Armn": "hy", "Geor": "ka",
           "Ethi": "am", "Deva": "hi", "Beng": "bn", "Guru": "pa", "Gujr": "gu", "Orya": "or", "Taml": "ta",
           "Telu": "te", "Knda": "kn", "Mlym": "ml", "Sinh": "si"}


def script_of(c: str) -> str:
    """The SCRIPTS code a character belongs to ('' for shared ones: digits, punctuation, symbols)."""
    n = unicodedata.name(c, "")
    for code, (_, _, _, _, prefixes) in SCRIPTS.items():
        if n.startswith(prefixes):
            return "Hani" if n.startswith("CJK") and code in ("Jpan", "Hang") else code
    return ""
