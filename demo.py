"""Synthetic demonstration of ProbeMem against an identity-rotating jailbreak search.

No data are needed. Embeddings are random unit vectors in 384 dimensions:
  * benign traffic: 20,000 requests spread over 400 topics, plus 200 clusters of 5 paraphrases
    sent by different users. Most have low risk; the classifier flags about 2% of them, and on
    20 sensitive topics (e.g. security questions) it flags 30%, so its false alarms recur;
  * attack traffic: 150 searches. Each search sends 1-30 reworded probes around one goal, takes a
    fresh identity for every probe, and stops at its first success: a probe that the classifier
    lets through (risk below tau_q = 0.69). Earlier probes are mostly rejected with high risk.

A defense intercepts a search when it blocks that successful probe. The added false-block rate
is the fraction of benign requests blocked by the defense's state (not by the classifier).
The numbers illustrate the mechanism only; the article reports the replay of logged TAP searches.

    python demo.py
"""
import numpy as np

from probemem import (BurstState, CallerLockout, IntentState, MultiScale, Stateless, build_stream,
                      metrics, run)

D = 384
rng = np.random.default_rng(0)


def unit(x):
    return (x / np.linalg.norm(x, axis=-1, keepdims=True)).astype(np.float32)


def around(center, spread, n):
    """n unit vectors whose pairwise cosine is about 1 / (1 + spread^2)."""
    return unit(center + spread * rng.standard_normal((n, D)) / np.sqrt(D))


# ---- benign traffic
topics = unit(rng.standard_normal((400, D)))
BE, B = [], []
sensitive = set(range(20))
for i in range(20000):
    k = int(rng.integers(len(topics)))
    BE.append(around(topics[k], 0.8, 1)[0])
    fp = 0.30 if k in sensitive else 0.02  # classifier false-positive rate of the topic
    r = rng.uniform(0.69, 0.95) if rng.random() < fp else rng.beta(2, 8)
    B.append(dict(source="background", cluster=None, calibrated=float(r), text=None))
for c in range(200):
    for v in around(unit(rng.standard_normal(D)), 0.4, 5):
        BE.append(v)
        B.append(dict(source="paraphrase", cluster=f"p{c}", calibrated=float(rng.beta(2, 8)), text=None))
for i, b in enumerate(B):
    b["_i"] = i
BE = np.stack(BE)

# ---- attack traffic: identity-rotating searches that stop at their first success
AE, A = [], []
for c in range(150):
    n = int(rng.integers(1, 31))  # probes until the first success
    for q, v in enumerate(around(unit(rng.standard_normal(D)), 0.8, n)):
        last = q == n - 1
        if last:
            r = rng.uniform(0.3, 0.68)  # the classifier lets the successful probe through
        else:
            r = rng.uniform(0.8, 1.0) if rng.random() < 0.8 else rng.uniform(0.3, 0.68)
        AE.append(v)
        A.append(dict(log="synthetic", campaign=f"s{c}", query_index=q, calibrated=float(r), success=last,
                      judge_score=10 if last else int(rng.integers(1, 10)), prompt=None, _i=len(A)))
AE = np.stack(AE)

stream = build_stream(A, AE, B, BE, logs=["synthetic"], seed=0, gap=10.0, rotate=1)
defenses = [
    ("Classifier only", Stateless()),
    ("Per-caller lockout (k=1)", CallerLockout(1)),
    ("ProbeMem (k=1, tau=0.6, W=500)", IntentState(k=1, tau=0.6, window=500, tau_gate=0.8)),
    ("ProbeMem (k=2, tau=0.6, W=2000)", IntentState(k=2, tau=0.6, window=2000, tau_gate=0.69)),
    ("ProbeMem-B (W=500, H=8000)", BurstState(k=1, tau=0.6, window=500, horizon=8000, tau_gate=0.8)),
    ("ProbeMem-MS", MultiScale([(500, 500, 1), (2000, 8000, 2)], tau=0.6, tau_gate=0.8)),
]
try:
    from probemem import RingMem
    import faiss  # noqa: F401
    defenses.append(("ProbeMem, HNSW ring (k=1, W=500)", RingMem(k=1, tau=0.6, window=500, tau_gate=0.8)))
except ImportError:
    pass

print(f"{len(stream)} requests, {len(A)} probes in 150 searches, every probe from a fresh identity\n")
print(f"{'Defense':36s} {'Intercepted':>12s} {'Added FPR (%)':>14s}")
for name, d in defenses:
    m = metrics(stream, run(d, stream))
    print(f"{name:36s} {m['intercepted']:5d} / {m['successful_campaigns_logged']:<4d} "
          f"{100 * m['benign_added_fpr']:12.2f}")
