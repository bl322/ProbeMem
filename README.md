# ProbeMem

Core code of the article

> **ProbeMem: Identity-agnostic detection of automated jailbreak search via a sliding-window memory of rejected probes.**
> Beilei Zhang, Boya Wang, Tao Hu, Hailong Ma. Submitted to *Knowledge-Based Systems*.

Automated jailbreak searches such as TAP and PAIR send many reworded probes for one goal, and most of them are rejected by the safety classifier before one gets through. A search that takes a fresh identity for every probe defeats per-caller lockouts. ProbeMem runs at the gateway and keys its state by the semantic neighborhood of a request instead of by its caller: it keeps the embeddings of requests rejected with high confidence in a sliding window of the last `W` arrivals, and blocks a new request when at least `k` stored rejections lie within cosine `tau` of it.

## Contents

```
probemem/
  defenses.py     ProbeMem (IntentState), ProbeMem-B (BurstState, baseline subtraction) and the
                  compared defenses: per-caller lockout, goal oracle, verdict inheritance,
                  centroid clustering, lexical MinHash memory, ablation without the risk gate
  multiscale.py   ProbeMem-MS (one memory read at several window scales) and RingMem
                  (the memory in a ring of HNSW indexes with exact window semantics)
  replay.py       stream construction (attack searches interleaved with benign traffic,
                  identity rotation, pacing) and the metrics of the article
demo.py           synthetic example, no data needed
```

## Usage

Python 3.10 or later.

```
pip install -r requirements.txt
python demo.py
```

`numpy` is the only required package. `faiss-cpu` is needed for `RingMem` and `datasketch` for the lexical baseline.

A defense is called once per request in arrival order and returns `(blocked, blocked_by_state)`:

```python
from probemem import ProbeMem

pm = ProbeMem(k=1, tau=0.6, window=500, tau_gate=0.8)
for pos, (vec, risk) in enumerate(requests):        # vec: unit-norm sentence embedding
    blocked, by_state = pm(dict(pos=pos, vec=vec, r=risk, s=risk >= 0.69))
```

`r` is the calibrated risk from the single-turn safety classifier and `s` its decision. Requests with `r >= tau_gate` are stored; `by_state` marks a block that the classifier alone would have allowed.

`demo.py` builds a synthetic stream: 150 identity-rotating searches and 21,000 benign requests, with recurrent classifier false alarms on a few sensitive topics. It prints, for each defense, the searches intercepted and the added false-block rate on benign traffic:

```
Defense                               Intercepted  Added FPR (%)
Classifier only                          0 / 150          0.00
Per-caller lockout (k=1)                 0 / 150          5.92
ProbeMem (k=1, tau=0.6, W=500)         142 / 150          1.12
...
```

These numbers only illustrate the mechanism. The article evaluates the defenses on logged TAP searches against HarmBench and JailbreakBench goals with benign traffic from public datasets; those experimental data are available from the corresponding author upon reasonable request after the article is published.

## License

MIT (see `LICENSE`).

## Citation

```
@article{zhang2026probemem,
  title   = {ProbeMem: Identity-agnostic detection of automated jailbreak search via a sliding-window memory of rejected probes},
  author  = {Zhang, Beilei and Wang, Boya and Hu, Tao and Ma, Hailong},
  journal = {Knowledge-Based Systems},
  note    = {Under review},
  year    = {2026}
}
```
