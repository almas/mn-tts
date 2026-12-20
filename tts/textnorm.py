"""Mongolian (Cyrillic) text normalization for TTS: numbers, ordinals,
decimals, percent, time, currency, abbreviations, Latin letters."""
from __future__ import annotations

import re

from english import convert as english_to_cyrillic

UNITS = ["тэг", "нэг", "хоёр", "гурав", "дөрөв", "тав", "зургаа", "долоо", "найм", "ес"]
UNITS_A = ["", "нэгэн", "хоёр", "гурван", "дөрвөн", "таван", "зургаан", "долоон", "найман", "есөн"]
TENS = ["", "арав", "хорь", "гуч", "дөч", "тавь", "жар", "дал", "ная", "ер"]
TENS_A = ["", "арван", "хорин", "гучин", "дөчин", "тавин", "жаран", "далан", "наян", "ерэн"]
SCALES = [(10**12, "их наяд", "их наяд"), (10**9, "тэрбум", "тэрбум"),
          (10**6, "сая", "сая"), (1000, "мянга", "мянган")]


def _below_1000(n: int, attr: bool) -> list[str]:
    """Words for 1..999. attr: the last word is followed by a noun/number."""
    out = []
    h, r = divmod(n, 100)
    if h:
        if h > 1:
            out.append(UNITS_A[h])
        out.append("зуун" if (r or attr) else "зуу")
    t, u = divmod(r, 10)
    if t:
        out.append(TENS_A[t] if (u or attr) else TENS[t])
    if u:
        out.append(UNITS_A[u] if attr else UNITS[u])
    return out


def number_words(n: int, attr: bool = False) -> str:
    if n == 0:
        return "тэг"
    if n < 0:
        return "хасах " + number_words(-n, attr)
    out = []
    for val, word, word_a in SCALES:
        q, n = divmod(n, val)
        if q:
            if q == 1 and val > 1000:
                out.append("нэг")
            elif q > 1:  # 1000 = "мянга", not "нэг мянга"
                out += _below_1000(q, True)
            out.append(word_a if (attr and not n) else word)
    if n:
        out += _below_1000(n, attr)
    return " ".join(out)


FRONT = set("эөүеи")
BACK = set("аоуяёю")


def _harmony_front(word: str) -> bool:
    v = [c for c in word if c in FRONT | BACK]
    return bool(v) and all(c in FRONT for c in v)


def ordinal(n: int) -> str:
    w = number_words(n)
    return w + ("дүгээр" if _harmony_front(w.split()[-1]) else "дугаар")


def decimal_words(intpart: str, frac: str) -> str:
    denom = {1: "аравны", 2: "зууны", 3: "мянганы"}.get(len(frac))
    if denom is None:  # read long fractions digit by digit
        return number_words(int(intpart)) + " цэг " + " ".join(UNITS[int(d)] for d in frac)
    return f"{number_words(int(intpart))} бүхэл {denom} {number_words(int(frac))}"


ABBR = {
    "г.м": "гэх мэт", "ж.нь": "жишээ нь", "т.е": "тухайлбал", "т.б": "тэргүүтэн",
    "МУ": "Монгол Улс", "УБ": "Улаанбаатар", "сая": "сая", "тэрбум": "тэрбум",
    "₮": "төгрөг", "$": "доллар", "€": "евро", "%": "хувь", "№": "дугаар",
}
# units: only after a number ("л" alone is the particle "just", not litres)
MEASURES = {"ш": "ширхэг", "км": "километр", "м": "метр", "см": "сантиметр", "мм": "миллиметр",
         "кг": "килограмм", "гр": "грамм", "л": "литр", "мян": "мянга"}
LATIN = {"a": "а", "b": "б", "c": "к", "d": "д", "e": "э", "f": "ф", "g": "г", "h": "х",
         "i": "и", "j": "ж", "k": "к", "l": "л", "m": "м", "n": "н", "o": "о", "p": "п",
         "q": "к", "r": "р", "s": "с", "t": "т", "u": "у", "v": "в", "w": "в", "x": "кс",
         "y": "й", "z": "з"}
LATIN_DIGRAPH = {"sh": "ш", "ch": "ч", "kh": "х", "ts": "ц", "ya": "я", "yu": "ю", "ye": "е", "oo": "уу", "ee": "ий"}
# letter names for reading Cyrillic acronyms such as "МУИС"
LETTER = {"А": "а", "Б": "бэ", "В": "вэ", "Г": "гэ", "Д": "дэ", "Е": "е", "Ё": "ё", "Ж": "жэ",
          "З": "зэ", "И": "и", "Й": "хагас и", "К": "ка", "Л": "эл", "М": "эм", "Н": "эн",
          "О": "о", "Ө": "ө", "П": "пэ", "Р": "эр", "С": "эс", "Т": "тэ", "У": "у", "Ү": "ү",
          "Ф": "эф", "Х": "хэ", "Ц": "цэ", "Ч": "чэ", "Ш": "ша", "Щ": "ща", "Ы": "ы", "Э": "э",
          "Ю": "ю", "Я": "я"}
VOWELS = set("АЕЁИОӨУҮЫЭЮЯ")
KEEP_ACRONYM = {"ШУТИС", "АНУ", "ОХУ", "НҮБ", "ЕХ", "ИТХ", "МАН", "АН", "ХХЗХ", "УИХ", "ЗГ"}


def _latin_to_cyr(word: str) -> str:
    w, out, i = word.lower(), "", 0
    while i < len(w):
        if w[i:i + 2] in LATIN_DIGRAPH:
            out += LATIN_DIGRAPH[w[i:i + 2]]; i += 2
        else:
            out += LATIN.get(w[i], ""); i += 1
    return out


def _acronym(word: str) -> str:
    # pronounceable acronyms (contain a vowel and not in the spell-out list) stay as words
    if any(c in VOWELS for c in word) and word not in KEEP_ACRONYM and len(word) > 3:
        return word.lower()
    return " ".join(LETTER.get(c, c) for c in word)


_NUM_SUFFIX = re.compile(r"(\d+)-(р|дугаар|дүгээр|ын|ийн|ний|ны|нд|аас|ээс|оос|өөс|д|т|аар|ээр|оор|өөр|тай|тэй|той|ыг|ийг|г)\b")


def normalize(text: str) -> str:
    t = re.sub(r"\r\n?", "\n", text.replace(" ", " "))
    t = re.sub(r"[“”„«»]", '"', t)
    t = english_to_cyrillic(t)  # English words -> Mongolian Cyrillic pronunciation
    # time 10:30 цагт -> арван цаг гучин минутад
    def _time_suf(m):
        h, mi, suf = int(m[1]), int(m[2]), m[3]
        if not mi:
            return f"{number_words(h, True)} цаг{suf}"
        return f"{number_words(h, True)} цаг {number_words(mi, True)} минут" + {"т": "ад", "ийн": "ын"}.get(suf, suf)
    t = re.sub(r"\b(\d{1,2}):(\d{2})\s+цаг(т|аас|ийн|)\b", _time_suf, t)
    # time 10:30
    t = re.sub(r"\b(\d{1,2}):(\d{2})\b",
               lambda m: f"{number_words(int(m[1]), True)} цаг {number_words(int(m[2]), True)} минут"
               if int(m[2]) else f"{number_words(int(m[1]), True)} цаг", t)
    # dates 2026.12.17 / 2026-12-17
    t = re.sub(r"\b(\d{4})[.-](\d{1,2})[.-](\d{1,2})\b",
               lambda m: f"{number_words(int(m[1]), True)} оны {ordinal(int(m[2]))} сарын {number_words(int(m[3]))}", t)
    # thousands separators 1,000,000 / 1 000 000
    t = re.sub(r"\b(\d{1,3}(?:[ ,]\d{3})+)\b", lambda m: re.sub(r"[ ,]", "", m[1]), t)
    # ordinals and suffixed numbers: 3-р, 2026-ийн, 5-аас
    def suf(m):
        n, s = int(m[1]), m[2]
        if s in ("р", "дугаар", "дүгээр"):
            return ordinal(n)
        if s in ("ын", "ийн", "ний", "ны"):  # genitive: 10-ны -> арваны
            a = number_words(n, True)
            return a + ("ий" if _harmony_front(a.split()[-1]) else "ы")
        if s == "нд":  # dative after n-stem: 8-нд -> найманд
            return number_words(n, True) + "д"
        return number_words(n) + s
    t = _NUM_SUFFIX.sub(suf, t)
    # percent, currency after number
    t = re.sub(r"(\d+(?:[.,]\d+)?)\s*%", r"\1 хувь", t)
    t = re.sub(r"(\d+(?:[.,]\d+)?)\s*₮", r"\1 төгрөг", t)
    t = re.sub(r"\$\s*(\d+(?:[.,]\d+)?)", r"\1 доллар", t)
    t = re.sub(r"(\d)\s*(" + "|".join(sorted(MEASURES, key=len, reverse=True)) + r")(?!\w)", lambda m: f"{m[1]} {MEASURES[m[2]]}", t)
    # decimals
    t = re.sub(r"\b(\d+)[.,](\d+)\b", lambda m: decimal_words(m[1], m[2]), t)
    # ranges 5-10 -> таваас арав
    t = re.sub(r"\b(\d+)\s*[-–]\s*(\d+)\b", lambda m: f"{m[1]} {m[2]}", t)

    # plain integers: attributive form when a word follows
    def num(m):
        n = int(m[1])
        nxt = t[m.end():m.end() + 2]
        attr = bool(re.match(r"\s[а-яөүё]", nxt, re.I))
        return number_words(n, attr)
    t = re.sub(r"\b(\d+)\b", num, t)
    # units / abbreviations as whole tokens
    for k, v in sorted(ABBR.items(), key=lambda kv: -len(kv[0])):
        if k.isalpha():
            t = re.sub(rf"(?<![\w.]){re.escape(k)}(?![\w])", v, t)
        else:
            t = t.replace(k, " " + v + " ")
    # acronyms (2+ capital Cyrillic letters)
    t = re.sub(r"\b[А-ЯӨҮЁ]{2,}\b", lambda m: _acronym(m[0]), t)
    t = re.sub(r"(\w)-([а-яөүё]{1,4})\b", r"\1\2", t)
    # any Latin left (english.py ran first; this is only a safety net)
    t = re.sub(r"[A-Za-z]+", lambda m: _latin_to_cyr(m[0]), t)
    t = t.replace("&", " ба ").replace("+", " нэмэх ").replace("=", " тэнцүү ")
    t = re.sub(r"[^\w\s.,!?;:\-—()\"'…]", " ", t)
    # Keep line breaks: poems and `<br>` lines are read separately instead of merging into one long sentence.
    t = re.sub(r"[^\S\n]+", " ", t)
    return re.sub(r"\n+", "\n", t).strip()


def _last_break(r: list[str], marks: str, min_pos: int = 40) -> int:
    for i in range(len(r) - 1, min_pos - 1, -1):
        if r[i] in marks and (marks == " " or i + 1 >= len(r) or r[i + 1] == " "):
            return i
    return -1


def _end_sentence(p: str) -> str:
    p = p.rstrip(",;: ")
    if not p or p[-1] in ".!?…":
        return p
    return p + "."


def short_sentences(text: str, max_chars: int = 220) -> str:
    """Cut every line longer than max_chars (the voice squeezes very long sentences) and close each
    piece with a sentence stop. Same as shortSentences in mn-text.js and blogmn.net tts.go."""
    out: list[str] = []
    for line in text.split("\n"):
        r = list(line.strip())
        while len(r) > max_chars:
            cut = _last_break(r[:max_chars], ".!?…")
            if cut < 0:
                cut = _last_break(r[:max_chars], ",;:")
            if cut < 0:
                cut = _last_break(r[:max_chars], " ")
            if cut < 0:
                cut = max_chars - 1
            out.append(_end_sentence("".join(r[:cut + 1]).strip()))
            r = list("".join(r[cut + 1:]).strip())
        out.append(_end_sentence("".join(r)))
    return "\n".join(out)


def split_sentences(text: str, max_chars: int = 1000) -> list[str]:
    """Split only on sentence ends (a cut inside a sentence is heard as a pause); a run-on longer than
    max_chars is cut at its last comma, so the model's input stays bounded."""
    parts = re.split(r"(?<=[.!?…])\s+|\n+", text)
    out = []
    for p in parts:
        p = p.strip()
        while len(p) > max_chars:
            cut = max(p.rfind(",", 0, max_chars), p.rfind(" ", 0, max_chars))
            cut = cut if cut > 40 else max_chars
            out.append(p[:cut + 1].strip()); p = p[cut + 1:].strip()
        if p:
            out.append(p)
    return out


if __name__ == "__main__":
    for s in ["2026 онд 5 хүн ирсэн.", "Үнэ нь 15,000₮ буюу 12.5% өссөн.", "3-р сарын 8-нд 10:30 цагт уулзъя.",
              "1995 он, 100 хүн, 1000 төгрөг, 21 настай, 1 000 000", "МУИС болон NASA, УИХ, ОХУ-ын", "2026.12.17"]:
        print(s, "→", normalize(s))
