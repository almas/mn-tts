"""Write expected outputs of tts/textnorm.py for tools/test_web_text.mjs (JS port parity test)."""
import csv, json, random, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tts"))
from textnorm import normalize, short_sentences, split_sentences

cases = ["2026 онд 5 хүн ирсэн.", "Үнэ нь 15,000₮ буюу 12.5% өссөн.", "3-р сарын 8-нд 10:30 цагт уулзъя.",
         "1995 он, 100 хүн, 1000 төгрөг, 21 настай, 1 000 000", "МУИС болон NASA, УИХ, ОХУ-ын", "2026.12.17",
         "Би Facebook болон YouTube дээр видео оруулсан.", "ChatGPT, OpenAI, AI, GPT-4, iPhone 15",
         "Google Meet-ээр meeting хийе, deadline маргааш.", "Computer science, machine learning, cloud",
         "Hello, thank you very much!", "NVIDIA-ийн GPU, Wi-Fi холболт", "smartphone weekend coffee",
         "$25 буюу 3.14159, 5-10 км, 7:00, 12:05 цагаас, 2026-ийн, 10-ны, 1000000000000 гэх мэт",
         "г.м., ж.нь, т.е, 5 кг, 3 л, №5, A&B + C = D, «Эрдэнэт»  ", "x" * 3 + " Zx qu e-mail AB-CD"]
for r in csv.reader(open(ROOT / "data/fleurs_mn_test.tsv"), delimiter="\t"):
    cases.append(r[2])
rnd = random.Random(0)
pieces = ["12", "3-р", "45%", "₮", "10:15", "Apple", "МУ", "км", " ", "-", "аас", "2020.1.2", "1,5", "ОХУ", "iPad",
          "сая", "0", "007", "Х", "test-case", "$", ".", ",", "?", "\n", "хүн", "1 234"]
for _ in range(400):
    cases.append("".join(rnd.choice(pieces) for _ in range(rnd.randint(2, 12))))
long = " ".join(cases[16:60])
cases.append(long)
exp = [{"in": c, "norm": normalize(c), "split": split_sentences(short_sentences(normalize(c)))} for c in cases]
json.dump(exp, open(sys.argv[1], "w"), ensure_ascii=False)
print(len(exp), "cases")
