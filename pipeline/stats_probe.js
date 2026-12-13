// Runs the exact slider code the page uses (site/stats.js) on the stored predictions and prints its numbers as JSON.
const Stats = require("../site/stats.js");
const input = JSON.parse(require("fs").readFileSync(0, "utf8"));
const out = {};
for (const [id, m] of Object.entries(input.models)) {
  const ok = m.pred.map((p, i) => (p === input.label[i] ? 1 : 0)), P = Stats.prepare(m.conf, ok);
  out[id] = input.thresholds.map((t) => { const s = Stats.at(P, t); return [t, s.auto, s.autoCorrect, s.review, s.coverage, s.accuracy, s.reviewCorrect, s.reviewWrong, s.autoWrong]; });
}
console.log(JSON.stringify(out));
