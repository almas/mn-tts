// Mongolian (Cyrillic) text normalization for in-browser TTS.
// A line-for-line port of tts/textnorm.py and tts/english.py; tools/test_web_text.mjs checks
// that both give the same output. English pronunciations come from a precomputed lexicon
// (CMUdict → Cyrillic, en_mn.json), loaded only when the text contains Latin letters.

const W = "\\p{L}\\p{N}_";              // Python's \w
const B0 = `(?<![${W}])`, B1 = `(?![${W}])`; // Python's \b before / after a word char
const re = (s, f = "gu") => new RegExp(s, f);

// ---------- numbers ----------
const UNITS = ["тэг", "нэг", "хоёр", "гурав", "дөрөв", "тав", "зургаа", "долоо", "найм", "ес"];
const UNITS_A = ["", "нэгэн", "хоёр", "гурван", "дөрвөн", "таван", "зургаан", "долоон", "найман", "есөн"];
const TENS = ["", "арав", "хорь", "гуч", "дөч", "тавь", "жар", "дал", "ная", "ер"];
const TENS_A = ["", "арван", "хорин", "гучин", "дөчин", "тавин", "жаран", "далан", "наян", "ерэн"];
const SCALES = [[10n ** 12n, "их наяд", "их наяд"], [10n ** 9n, "тэрбум", "тэрбум"],
                [10n ** 6n, "сая", "сая"], [1000n, "мянга", "мянган"]];

function below1000(n, attr) {
  const out = [], h = Math.floor(n / 100), r = n % 100;
  if (h) { if (h > 1) out.push(UNITS_A[h]); out.push(r || attr ? "зуун" : "зуу"); }
  const t = Math.floor(r / 10), u = r % 10;
  if (t) out.push(u || attr ? TENS_A[t] : TENS[t]);
  if (u) out.push(attr ? UNITS_A[u] : UNITS[u]);
  return out;
}

export function numberWords(n, attr = false) {
  n = BigInt(n);
  if (n === 0n) return "тэг";
  if (n < 0n) return "хасах " + numberWords(-n, attr);
  const out = [];
  for (const [val, word, wordA] of SCALES) {
    const q = n / val; n = n % val;
    if (q) {
      if (q === 1n && val > 1000n) out.push("нэг");
      else if (q > 1n) out.push(...numberWords(q, true).split(" "));
      out.push(attr && !n ? wordA : word);
    }
  }
  if (n) out.push(...below1000(Number(n), attr));
  return out.join(" ");
}

const FRONT = new Set("эөүеи"), BACK = new Set("аоуяёю");
function harmonyFront(word) {
  const v = [...word].filter(c => FRONT.has(c) || BACK.has(c));
  return v.length > 0 && v.every(c => FRONT.has(c));
}
const last = s => s.split(" ").at(-1);
export const ordinal = n => { const w = numberWords(n); return w + (harmonyFront(last(w)) ? "дүгээр" : "дугаар"); };

function decimalWords(intpart, frac) {
  const denom = { 1: "аравны", 2: "зууны", 3: "мянганы" }[frac.length];
  if (!denom) return numberWords(intpart) + " цэг " + [...frac].map(d => UNITS[+d]).join(" ");
  return `${numberWords(intpart)} бүхэл ${denom} ${numberWords(frac)}`;
}

// ---------- abbreviations, letters ----------
// units: only after a number ("л" alone is the particle "just", not litres)
const MEASURES = { "ш": "ширхэг", "км": "километр", "м": "метр", "см": "сантиметр", "мм": "миллиметр",
  "кг": "килограмм", "гр": "грамм", "л": "литр", "мян": "мянга" };
const ABBR = {
  "г.м": "гэх мэт", "ж.нь": "жишээ нь", "т.е": "тухайлбал", "т.б": "тэргүүтэн",
  "МУ": "Монгол Улс", "УБ": "Улаанбаатар", "сая": "сая", "тэрбум": "тэрбум",
  "₮": "төгрөг", "$": "доллар", "€": "евро", "%": "хувь", "№": "дугаар",
};
const LATIN = { a: "а", b: "б", c: "к", d: "д", e: "э", f: "ф", g: "г", h: "х", i: "и", j: "ж", k: "к",
  l: "л", m: "м", n: "н", o: "о", p: "п", q: "к", r: "р", s: "с", t: "т", u: "у", v: "в", w: "в",
  x: "кс", y: "й", z: "з" };
const LATIN_DIGRAPH = { sh: "ш", ch: "ч", kh: "х", ts: "ц", ya: "я", yu: "ю", ye: "е", oo: "уу", ee: "ий" };
const LETTER = { "А": "а", "Б": "бэ", "В": "вэ", "Г": "гэ", "Д": "дэ", "Е": "е", "Ё": "ё", "Ж": "жэ",
  "З": "зэ", "И": "и", "Й": "хагас и", "К": "ка", "Л": "эл", "М": "эм", "Н": "эн", "О": "о", "Ө": "ө",
  "П": "пэ", "Р": "эр", "С": "эс", "Т": "тэ", "У": "у", "Ү": "ү", "Ф": "эф", "Х": "хэ", "Ц": "цэ",
  "Ч": "чэ", "Ш": "ша", "Щ": "ща", "Ы": "ы", "Э": "э", "Ю": "ю", "Я": "я" };
const VOWELS = new Set("АЕЁИОӨУҮЫЭЮЯ");
const KEEP_ACRONYM = new Set(["ШУТИС", "АНУ", "ОХУ", "НҮБ", "ЕХ", "ИТХ", "МАН", "АН", "ХХЗХ", "УИХ", "ЗГ"]);

function latinToCyr(word) {
  const w = word.toLowerCase(); let out = "", i = 0;
  while (i < w.length) {
    const d = w.slice(i, i + 2);
    if (d in LATIN_DIGRAPH) { out += LATIN_DIGRAPH[d]; i += 2; } else { out += LATIN[w[i]] ?? ""; i += 1; }
  }
  return out;
}
function acronym(word) {
  if ([...word].some(c => VOWELS.has(c)) && !KEEP_ACRONYM.has(word) && word.length > 3) return word.toLowerCase();
  return [...word].map(c => LETTER[c] ?? c).join(" ");
}

// ---------- English words ----------
const KNOWN = {
  facebook: "фэйсбүүк", youtube: "ютүүб", google: "гүүгл", iphone: "айфон", ipad: "айпэд", apple: "эппл",
  microsoft: "майкрософт", windows: "виндоус", instagram: "инстаграм", tiktok: "тикток", twitter: "твиттер",
  telegram: "телеграм", samsung: "самсунг", android: "андройд", email: "имэйл", "e-mail": "имэйл",
  wifi: "вайфай", "wi-fi": "вайфай", online: "онлайн", offline: "офлайн", internet: "интернэт", ok: "окей",
  okay: "окей", chatgpt: "чат жи пи ти", openai: "оупэн эй ай", claude: "клод", zoom: "зүүм",
  messenger: "мессенжер", linkedin: "линкдин", github: "гитхаб", python: "пайтон", javascript: "жаваскрипт",
  bluetooth: "блютүүз", usb: "ю эс би", pdf: "пи ди эф", covid: "ковид", blog: "блог", website: "вэбсайт",
  web: "вэб", app: "апп", smart: "смарт", laptop: "лаптоп", computer: "компьютер", server: "сервер",
  startup: "стартап", marketing: "маркетинг", manager: "менежер", project: "проект", team: "тийм",
  meeting: "митинг", deadline: "дэдлайн", feedback: "фийдбэк", hello: "хэллоу", thank: "сэнк", thanks: "сэнкс",
  sorry: "сорри", like: "лайк", share: "шэйр", post: "пост", story: "стори", live: "лайв", video: "видео",
  music: "мюзик", show: "шоу", pro: "про", max: "макс", plus: "плас", mini: "мини", news: "ньюс", game: "гэйм",
  netflix: "нетфликс", amazon: "амазон", tesla: "тесла", nvidia: "энвидиа", intel: "интел", ai: "эй ай",
  it: "ай ти", ceo: "си и оу", usa: "ю эс эй", uk: "ю кей", un: "ю эн", bbc: "би би си", cnn: "си эн эн",
  nasa: "наса", unesco: "юнеско", unicef: "юнисеф",
};
const EN_LETTER = { a: "эй", b: "би", c: "си", d: "ди", e: "и", f: "эф", g: "жи", h: "эйч", i: "ай", j: "жей",
  k: "кей", l: "эл", m: "эм", n: "эн", o: "оу", p: "пи", q: "кью", r: "ар", s: "эс", t: "ти", u: "ю", v: "ви",
  w: "дабл ю", x: "экс", y: "вай", z: "зи" };
const DIGRAPH = [["sh", "ш"], ["ch", "ч"], ["th", "с"], ["ph", "ф"], ["ck", "к"], ["oo", "үү"], ["ee", "ий"],
  ["ea", "ий"], ["ou", "ау"], ["ow", "оу"], ["ai", "эй"], ["ay", "эй"], ["qu", "кв"], ["wh", "в"], ["kh", "х"],
  ["ts", "ц"], ["ya", "я"], ["yu", "ю"]];

function enLetters(w) {
  w = w.toLowerCase(); let out = "", i = 0;
  outer: while (i < w.length) {
    for (const [a, b] of DIGRAPH) if (w.startsWith(a, i)) { out += b; i += a.length; continue outer; }
    out += LATIN[w[i]] ?? ""; i += 1;
  }
  return out;
}
const isUpper = w => w === w.toUpperCase() && w !== w.toLowerCase();

function enWord(w, lex) {
  const lw = w.toLowerCase();
  if (lw in KNOWN) return KNOWN[lw];
  if (isUpper(w) && w.length <= 5 && lw !== "nasa") return [...lw].filter(c => c in EN_LETTER).map(c => EN_LETTER[c]).join(" ");
  const parts = w.match(/[A-Z]?[a-z]+|[A-Z]+(?![a-z])/g) || [];
  if (parts.length > 1) return parts.map(p => enWord(p, lex)).join(" ");
  const hit = lex && Object.hasOwn(lex, lw) ? lex[lw] : null;
  return hit ?? enLetters(lw);
}
export const englishToCyrillic = (text, lex) => text.replace(/[A-Za-z]+(?:-[A-Za-z]+)?/g, m => enWord(m, lex));

// ---------- normalize ----------
const NUM_SUFFIX = re(`(\\d+)-(р|дугаар|дүгээр|ын|ийн|ний|ны|нд|аас|ээс|оос|өөс|д|т|аар|ээр|оор|өөр|тай|тэй|той|ыг|ийг|г)${B1}`);
const escRe = s => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
const ABBR_SORTED = Object.entries(ABBR).sort((a, b) => b[0].length - a[0].length);
const isAlpha = s => /^\p{L}+$/u.test(s);

export function normalize(text, lex = null) {
  let t = text.replaceAll(" ", " ").replace(/\r\n?/g, "\n");
  t = t.replace(/[“”„«»]/g, '"');
  t = englishToCyrillic(t, lex);
  t = t.replace(re(`${B0}(\\d{1,2}):(\\d{2})\\s+цаг(т|аас|ийн|)${B1}`), (_, h, mi, suf) => {
    h = +h; mi = +mi;
    if (!mi) return `${numberWords(h, true)} цаг${suf}`;
    return `${numberWords(h, true)} цаг ${numberWords(mi, true)} минут` + ({ "т": "ад", "ийн": "ын" }[suf] ?? suf);
  });
  t = t.replace(re(`${B0}(\\d{1,2}):(\\d{2})${B1}`), (_, h, mi) => +mi
    ? `${numberWords(+h, true)} цаг ${numberWords(+mi, true)} минут` : `${numberWords(+h, true)} цаг`);
  t = t.replace(re(`${B0}(\\d{4})[.-](\\d{1,2})[.-](\\d{1,2})${B1}`),
    (_, y, mo, d) => `${numberWords(y, true)} оны ${ordinal(mo)} сарын ${numberWords(d)}`);
  t = t.replace(re(`${B0}(\\d{1,3}(?:[ ,]\\d{3})+)${B1}`), (_, n) => n.replace(/[ ,]/g, ""));
  t = t.replace(NUM_SUFFIX, (_, n, s) => {
    if (["р", "дугаар", "дүгээр"].includes(s)) return ordinal(n);
    if (["ын", "ийн", "ний", "ны"].includes(s)) { const a = numberWords(n, true); return a + (harmonyFront(last(a)) ? "ий" : "ы"); }
    if (s === "нд") return numberWords(n, true) + "д";
    return numberWords(n) + s;
  });
  t = t.replace(/(\d+(?:[.,]\d+)?)\s*%/g, "$1 хувь");
  t = t.replace(/(\d+(?:[.,]\d+)?)\s*₮/g, "$1 төгрөг");
  t = t.replace(/\$\s*(\d+(?:[.,]\d+)?)/g, "$1 доллар");
  t = t.replace(re(`(\\d)\\s*(${Object.keys(MEASURES).sort((a, b) => b.length - a.length).join("|")})(?![${W}])`), (_, d, u) => `${d} ${MEASURES[u]}`);
  t = t.replace(re(`${B0}(\\d+)[.,](\\d+)${B1}`), (_, a, b) => decimalWords(a, b));
  t = t.replace(re(`${B0}(\\d+)\\s*[-–]\\s*(\\d+)${B1}`), "$1 $2");
  const src = t;
  t = t.replace(re(`${B0}(\\d+)${B1}`), (m, n, off) => {
    const nxt = src.slice(off + m.length, off + m.length + 2);
    return numberWords(n, /^\s[а-яөүё]/iu.test(nxt));
  });
  for (const [k, v] of ABBR_SORTED) {
    if (isAlpha(k)) t = t.replace(re(`(?<![${W}.])${escRe(k)}(?![${W}])`), () => v);
    else t = t.replaceAll(k, " " + v + " ");
  }
  t = t.replace(re(`${B0}[А-ЯӨҮЁ]{2,}${B1}`), m => acronym(m));
  t = t.replace(re(`([${W}])-([а-яөүё]{1,4})${B1}`), "$1$2");
  t = t.replace(/[A-Za-z]+/g, m => latinToCyr(m));
  t = t.replaceAll("&", " ба ").replaceAll("+", " нэмэх ").replaceAll("=", " тэнцүү ");
  t = t.replace(re(`[^${W}\\s.,!?;:\\-—()"'…]`), " ");
  // Keep line breaks: poems and <br> lines are read separately instead of merging into one long sentence.
  return t.replace(/[^\S\n]+/g, " ").replace(/\n+/g, "\n").trim();
}

// Cut every line longer than max chars (the voice squeezes very long sentences) and close each piece
// with a sentence stop. Same as shortSentences in blogmn.net tts.go and short_sentences in textnorm.py.
const endSentence = (p) => { p = p.replace(/[,;:\s]+$/, ""); return !p || /[.!?…]$/.test(p) ? p : p + "."; };
const lastBreak = (r, marks) => {
  for (let i = r.length - 1; i >= 40; i--) if (marks.includes(r[i]) && (marks === " " || i + 1 >= r.length || r[i + 1] === " ")) return i;
  return -1;
};
export function shortSentences(text, maxChars = 220) {
  const out = [];
  for (const line of text.split("\n")) {
    let r = [...line.trim()];
    while (r.length > maxChars) {
      const head = r.slice(0, maxChars);
      let cut = lastBreak(head, ".!?…");
      if (cut < 0) cut = lastBreak(head, ",;:");
      if (cut < 0) cut = lastBreak(head, " ");
      if (cut < 0) cut = maxChars - 1;
      out.push(endSentence(r.slice(0, cut + 1).join("").trim()));
      r = [...r.slice(cut + 1).join("").trim()];
    }
    out.push(endSentence(r.join("")));
  }
  return out.join("\n");
}

// Only at sentence ends (a cut inside a sentence is heard as a pause); a run-on longer than maxChars is cut
// at its last comma, so the model's input stays bounded.
export function splitSentences(text, maxChars = 1000) {
  const out = [];
  for (let p of text.split(/(?<=[.!?…])\s+|\n+/)) {
    p = p.trim();
    while (p.length > maxChars) {
      let cut = Math.max(p.lastIndexOf(",", maxChars - 1), p.lastIndexOf(" ", maxChars - 1));
      cut = cut > 40 ? cut : maxChars;
      out.push(p.slice(0, cut + 1).trim()); p = p.slice(cut + 1).trim();
    }
    if (p) out.push(p);
  }
  return out;
}

// text -> model input ids (coqui basic_cleaners + blank interspersing)
export function toIds(sentence, meta) {
  const s = sentence.toLowerCase().split(/\s+/).filter(Boolean).join(" ");
  const ids = [meta.blank_id];
  for (const c of s) { const id = meta.vocab[c]; if (id !== undefined && !c.startsWith("<")) ids.push(id, meta.blank_id); }
  return ids;
}
