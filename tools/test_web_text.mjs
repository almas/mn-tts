// node tools/test_web_text.mjs expected.json en_mn.json — compares web/mntts/mn-text.js with Python
import { readFileSync } from "node:fs";
import { normalize, shortSentences, splitSentences } from "../web/mntts/mn-text.js";
const exp = JSON.parse(readFileSync(process.argv[2], "utf8"));
const lex = JSON.parse(readFileSync(process.argv[3], "utf8"));
let bad = 0;
for (const e of exp) {
  const n = normalize(e.in, lex), s = splitSentences(shortSentences(n));
  if (n !== e.norm || JSON.stringify(s) !== JSON.stringify(e.split)) {
    if (++bad <= 8) console.log("IN  ", JSON.stringify(e.in), "\nPY  ", JSON.stringify(e.norm), "\nJS  ", JSON.stringify(n));
  }
}
console.log(`${exp.length - bad}/${exp.length} match`);
process.exit(bad ? 1 : 0);
