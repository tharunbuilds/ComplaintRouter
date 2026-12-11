/* Slider math. Pure functions, no DOM, so a Node check can run the exact code the page runs. */
(function (root) {
  // conf: confidence per complaint, ok: 1 if the model's choice equals the consumer's label, else 0.
  function prepare(conf, ok) {
    const n = conf.length, idx = Array.from({ length: n }, (_, i) => i).sort((a, b) => conf[b] - conf[a]);
    const sortedConf = new Float64Array(n), cum = new Int32Array(n + 1);
    idx.forEach((i, k) => { sortedConf[k] = conf[i]; cum[k + 1] = cum[k] + (ok[i] ? 1 : 0); });
    return { n, sortedConf, cum, totalCorrect: cum[n] };
  }
  // Count of complaints with confidence >= t (sortedConf is descending): binary search.
  function autoCount(P, t) {
    let lo = 0, hi = P.n;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (P.sortedConf[mid] >= t) lo = mid + 1; else hi = mid; }
    return lo;
  }
  function at(P, t) {
    const auto = autoCount(P, t), right = P.cum[auto];
    return { t, n: P.n, auto, review: P.n - auto, autoCorrect: right, autoWrong: auto - right,
             coverage: auto / P.n, accuracy: auto ? right / auto : null,
             reviewCorrect: P.totalCorrect - right, reviewWrong: (P.n - auto) - (P.totalCorrect - right) };
  }
  const api = { prepare, autoCount, at };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.Stats = api;
})(typeof self !== "undefined" ? self : this);
