"""Read English words inside Mongolian text.

Order: known Mongolian spellings -> acronyms by letter names -> CMUdict
pronunciation (BSD) mapped to Mongolian Cyrillic -> letter rules.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

CMU = Path(__file__).resolve().parent.parent / "third_party/cmudict/cmudict.dict"

# established Mongolian spellings (lower-case keys)
KNOWN = {
    "facebook": "фэйсбүүк", "youtube": "ютүүб", "google": "гүүгл", "iphone": "айфон",
    "ipad": "айпэд", "apple": "эппл", "microsoft": "майкрософт", "windows": "виндоус",
    "instagram": "инстаграм", "tiktok": "тикток", "twitter": "твиттер", "telegram": "телеграм",
    "samsung": "самсунг", "android": "андройд", "email": "имэйл", "e-mail": "имэйл",
    "wifi": "вайфай", "wi-fi": "вайфай", "online": "онлайн", "offline": "офлайн",
    "internet": "интернэт", "ok": "окей", "okay": "окей", "chatgpt": "чат жи пи ти",
    "openai": "оупэн эй ай", "claude": "клод", "zoom": "зүүм", "messenger": "мессенжер",
    "linkedin": "линкдин", "github": "гитхаб", "python": "пайтон", "javascript": "жаваскрипт",
    "bluetooth": "блютүүз", "usb": "ю эс би", "pdf": "пи ди эф", "covid": "ковид",
    "blog": "блог", "website": "вэбсайт", "web": "вэб", "app": "апп", "smart": "смарт",
    "laptop": "лаптоп", "computer": "компьютер", "server": "сервер", "startup": "стартап",
    "marketing": "маркетинг", "manager": "менежер", "project": "проект", "team": "тийм",
    "meeting": "митинг", "deadline": "дэдлайн", "feedback": "фийдбэк", "hello": "хэллоу",
    "thank": "сэнк", "thanks": "сэнкс", "sorry": "сорри", "like": "лайк", "share": "шэйр",
    "post": "пост", "story": "стори", "live": "лайв", "video": "видео", "music": "мюзик",
    "show": "шоу", "pro": "про", "max": "макс", "plus": "плас", "mini": "мини", "news": "ньюс", "game": "гэйм", "netflix": "нетфликс", "amazon": "амазон",
    "tesla": "тесла", "nvidia": "энвидиа", "intel": "интел", "ai": "эй ай", "it": "ай ти",
    "ceo": "си и оу", "usa": "ю эс эй", "uk": "ю кей", "un": "ю эн", "bbc": "би би си",
    "cnn": "си эн эн", "nasa": "наса", "unesco": "юнеско", "unicef": "юнисеф",
}
LETTER = {"a": "эй", "b": "би", "c": "си", "d": "ди", "e": "и", "f": "эф", "g": "жи", "h": "эйч",
          "i": "ай", "j": "жей", "k": "кей", "l": "эл", "m": "эм", "n": "эн", "o": "оу", "p": "пи",
          "q": "кью", "r": "ар", "s": "эс", "t": "ти", "u": "ю", "v": "ви", "w": "дабл ю",
          "x": "экс", "y": "вай", "z": "зи"}
VOW = {"AA": "а", "AE": "э", "AH": "а", "AO": "о", "AW": "ау", "AY": "ай", "EH": "э", "ER": "эр",
       "EY": "эй", "IH": "и", "IY": "ий", "OW": "оу", "OY": "ой", "UH": "ү", "UW": "үү"}
CONS = {"B": "б", "CH": "ч", "D": "д", "DH": "з", "F": "ф", "G": "г", "HH": "х", "JH": "ж",
        "K": "к", "L": "л", "M": "м", "N": "н", "NG": "нг", "P": "п", "R": "р", "S": "с",
        "SH": "ш", "T": "т", "TH": "с", "V": "в", "W": "в", "Y": "й", "Z": "з", "ZH": "ж"}
Y_VOW = {"UW": "ю", "UH": "ю", "AA": "я", "AH": "я", "AE": "я", "EH": "е", "OW": "ё", "AO": "ё"}
DIGRAPH = [("sh", "ш"), ("ch", "ч"), ("th", "с"), ("ph", "ф"), ("ck", "к"), ("oo", "үү"),
           ("ee", "ий"), ("ea", "ий"), ("ou", "ау"), ("ow", "оу"), ("ai", "эй"), ("ay", "эй"),
           ("qu", "кв"), ("wh", "в"), ("kh", "х"), ("ts", "ц"), ("ya", "я"), ("yu", "ю")]
SINGLE = {"a": "а", "b": "б", "c": "к", "d": "д", "e": "э", "f": "ф", "g": "г", "h": "х",
          "i": "и", "j": "ж", "k": "к", "l": "л", "m": "м", "n": "н", "o": "о", "p": "п",
          "q": "к", "r": "р", "s": "с", "t": "т", "u": "у", "v": "в", "w": "в", "x": "кс",
          "y": "й", "z": "з"}


@lru_cache(maxsize=1)
def _cmu() -> dict:
    d = {}
    if CMU.exists():
        for ln in open(CMU, encoding="utf-8"):
            w, *ph = ln.split("#")[0].split()
            if "(" not in w:
                d[w] = [p.rstrip("012") + ("0" if p[-1:] == "0" else "") for p in ph]
    return d


def _from_phones(ph: list[str], spelling: str = "") -> str:
    out, i = [], 0
    while i < len(ph):
        p = ph[i]; base = p.rstrip("0")
        if base == "Y" and i + 1 < len(ph) and ph[i + 1].rstrip("0") in Y_VOW:
            out.append(Y_VOW[ph[i + 1].rstrip("0")]); i += 2; continue
        if base == "AH" and p.endswith("0"):
            out.append("э")  # schwa
        elif base == "W" and (i + 1 == len(ph) or ph[i + 1].rstrip("0") not in VOW):
            out.append("у")
        elif base == "AA" and "o" in spelling and "a" not in spelling:
            out.append("о")  # shop -> шоп, coffee -> кофи, doctor -> доктор
        elif base in VOW:
            out.append(VOW[base])
        else:
            out.append(CONS.get(base, ""))
        i += 1
    s = "".join(out)
    if s.endswith("ий") and len(s) > 3:  # final -y: вэри, кофи
        s = s[:-2] + "и"
    return re.sub(r"эл$", "л", s) if s.endswith("эл") and len(s) > 4 else s


def _letters(w: str) -> str:
    w, out, i = w.lower(), "", 0
    while i < len(w):
        for a, b in DIGRAPH:
            if w.startswith(a, i):
                out += b; i += len(a); break
        else:
            out += SINGLE.get(w[i], ""); i += 1
    return out


def word(w: str) -> str:
    lw = w.lower()
    if lw in KNOWN:
        return KNOWN[lw]
    if w.isupper() and len(w) <= 5 and lw not in ("nasa",):  # acronym: letter names
        return " ".join(LETTER[c] for c in lw if c in LETTER)
    parts = re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])", w)  # CamelCase -> words
    if len(parts) > 1:
        return " ".join(word(p) for p in parts)
    ph = _cmu().get(lw)
    return _from_phones(ph, lw) if ph else _letters(lw)


def convert(text: str) -> str:
    return re.sub(r"[A-Za-z]+(?:-[A-Za-z]+)?", lambda m: word(m.group(0)), text)


if __name__ == "__main__":
    for s in ["Би Facebook болон YouTube дээр видео оруулсан.", "ChatGPT, OpenAI, AI, GPT-4, iPhone 15",
              "Google Meet-ээр meeting хийе, deadline маргааш.", "Computer science, machine learning, cloud",
              "Hello, thank you very much!", "NVIDIA-ийн GPU, Wi-Fi холболт", "smartphone weekend coffee"]:
        print(s, "→", convert(s))
