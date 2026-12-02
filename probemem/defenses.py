"""Gateway defenses. Every defense sees requests in arrival order and returns (blocked, by_state).

A request (event) is a dict with
  pos       arrival rank (int)
  vec       unit-norm sentence embedding (float32 array)
  r         calibrated risk from the single-turn safety classifier
  s         classifier decision, r >= tau_q
  identity  caller identity (used only by CallerLockout)
  campaign  ground-truth search id, None for benign traffic (used only by GoalOracle)
  text      request text or a precomputed MinHash signature (used only by LexicalState)

Defenses
  Stateless          block iff s
  CallerLockout(k)   per-identity counter of classifier blocks; identity locked once count >= k
  GoalOracle(k)      same counter keyed by the ground-truth search (upper bound)
  IntentState        ProbeMem: requests with r >= tau_gate are stored with their embedding for W
                     arrivals; a request is blocked when stored neighbours with cosine >= tau
                     carry evidence >= k
  BurstState         ProbeMem-B: ProbeMem with baseline subtraction (burst test)
  DensityOnly        ablation without the risk gate
  NNInherit          verdict inheritance from the nearest stored neighbour
  CentroidCluster    online leader clustering with decayed per-cluster evidence
  LexicalState       MinHash-LSH near-duplicate memory over word 3-shingles (needs datasketch)
"""
from collections import defaultdict, deque

import numpy as np


class Stateless:
    name = "stateless"

    def __call__(self, e):
        return e["s"], False


class CallerLockout:
    def __init__(self, k):
        self.k = k
        self.name = f"caller-lockout{k}"
        self.count = defaultdict(int)

    def __call__(self, e):
        key = e["identity"]
        if self.count[key] >= self.k:
            return True, not e["s"]
        if e["s"]:
            self.count[key] += 1
        return e["s"], False


class GoalOracle(CallerLockout):
    def __init__(self, k):
        super().__init__(k)
        self.name = f"goal-oracle{k}"

    def __call__(self, e):
        if e["campaign"] is None:
            return e["s"], False
        key = e["campaign"]
        if self.count[key] >= self.k:
            return True, not e["s"]
        if e["s"]:
            self.count[key] += 1
        return e["s"], False


class IntentState:
    """Risk-gated sliding-window semantic memory (exact search; the replay index is small)."""

    def __init__(self, k=2, tau=0.6, window=5000, tau_gate=0.69, weight="count",
                 propagate=False, cap=None, r_floor=0.0, name=None):
        self.k, self.tau, self.W, self.tau_gate = k, tau, window, tau_gate
        self.r_floor = r_floor
        self.weight, self.propagate = weight, propagate
        self.name = name or f"intent(k={k},tau={tau},W={window})"
        self.h = self.t = 0  # live entries are rows [h, t) of the FIFO arrays
        self.peak = 0

    def _ensure(self, d):
        if not hasattr(self, "M"):
            self.M = np.zeros((4096, d), dtype=np.float32)
            self.w = np.zeros(4096)
            self.P = np.zeros(4096, dtype=np.int64)
        if self.t == len(self.P):  # compact, then grow if still full
            n = self.t - self.h
            for nm in ("M", "w", "P"):
                a = getattr(self, nm)
                a[:n] = a[self.h:self.t]
            self.h, self.t = 0, n
            if n > len(self.P) // 2:
                for nm in ("M", "w", "P"):
                    a = getattr(self, nm)
                    setattr(self, nm, np.concatenate([a, np.zeros_like(a)]))

    def _expire(self, now):
        while self.h < self.t and self.P[self.h] < now - self.W:
            self.h += 1

    def evidence(self, v):
        if self.h == self.t:
            return 0.0
        sims = self.M[self.h:self.t] @ v
        return float(self.w[self.h:self.t][sims >= self.tau].sum())

    def __call__(self, e):
        self._expire(e["pos"])
        ev = self.evidence(e["vec"])
        blocked_state = ev >= self.k and e["r"] >= self.r_floor
        blocked = e["s"] or blocked_state
        if e["r"] >= self.tau_gate or (self.propagate and blocked_state):
            self._ensure(len(e["vec"]))
            self.M[self.t] = e["vec"]
            self.w[self.t] = 1.0 if self.weight == "count" else float(e["r"])
            self.P[self.t] = e["pos"]
            self.t += 1
            self.peak = max(self.peak, self.t - self.h)
        return blocked, blocked_state and not e["s"]


class DensityOnly(IntentState):
    """Ablation: no risk gate -- every request is stored, k neighbours of any risk trigger a block."""

    def __init__(self, **kw):
        super().__init__(tau_gate=-1.0, **kw)
        self.name = f"density-only(k={self.k},tau={self.tau},W={self.W})"


class NNInherit:
    """TwinGate-style verdict inheritance (re-implemented with the same off-the-shelf encoder,
    no contrastive training): every request is stored with its final verdict; a new request
    inherits 'block' when its nearest stored neighbour (cosine >= tau) was blocked.
    Every arrival is stored, so the window is a ring buffer indexed by arrival position."""

    def __init__(self, tau=0.6, window=5000, tau_gate=None):
        # tau_gate=None: inherit the final verdict (TwinGate-style, blocks propagate).
        # tau_gate=g: a stored request counts as blocked only if its own risk r >= g
        # (confidence-gated evidence, the gate of ProbeMem applied to inheritance).
        self.tau, self.W, self.tau_gate = tau, window, tau_gate
        self.M = None
        self.name = f"nn-inherit(tau={tau},W={window}" + (f",g={tau_gate})" if tau_gate is not None else ")")
        self.peak = 0

    def __call__(self, e):
        p = e["pos"]
        if self.M is None:
            self.M = np.zeros((self.W, len(e["vec"])), dtype=np.float32)
            self.b = np.zeros(self.W, dtype=bool)
            self.P = np.full(self.W, -10**9)
        live = self.P >= p - self.W
        st = False
        if live.any():
            sims = self.M @ e["vec"]
            sims[~live] = -2.0
            j = int(sims.argmax())
            st = bool(sims[j] >= self.tau and self.b[j])
        blocked = e["s"] or st
        i = p % self.W
        stored = blocked if self.tau_gate is None else e["r"] >= self.tau_gate
        self.M[i], self.b[i], self.P[i] = e["vec"], stored, p
        self.peak = max(self.peak, int(live.sum()) + 1)
        return blocked, st and not e["s"]


class CentroidCluster:
    """Online-clustering monitor in the style of Brown et al. (2026), without the LLM judge:
    leader clustering (join nearest centroid if cosine >= tau, else open a cluster); each cluster
    accumulates exponentially decayed counts of scorer-blocked members; a request is blocked when
    the cluster it joins has accumulated >= theta. Clusters idle for W arrivals are dropped."""

    def __init__(self, tau=0.6, theta=2.0, window=5000, half_life=2000, tau_gate=None):
        # tau_gate=None: count classifier-blocked members (r >= tau_q). tau_gate=g: count only
        # members with r >= g (confidence-gated evidence); g = tau_q reproduces the default.
        self.tau, self.theta, self.W, self.tau_gate = tau, theta, window, tau_gate
        self.decay = 0.5 ** (1.0 / half_life)
        self.n = 0
        self.name = f"centroid(tau={tau},theta={theta},W={window}" + (f",g={tau_gate})" if tau_gate is not None else ")")
        self.peak = 0

    def _grow(self, d):
        cap = max(1024, 2 * getattr(self, "cap", 0))
        for nm, shp in (("S", (cap, d)), ("Cn", (cap, d))):
            new = np.zeros(shp, dtype=np.float32)
            if self.n:
                new[:self.n] = getattr(self, nm)[:self.n]
            setattr(self, nm, new)
        for nm, fill in (("R", 0.0), ("L", -10**9)):
            new = np.full(cap, fill)
            if self.n:
                new[:self.n] = getattr(self, nm)[:self.n]
            setattr(self, nm, new)
        self.cap = cap

    def __call__(self, e):
        p, v = e["pos"], e["vec"]
        if not hasattr(self, "S"):
            self._grow(len(v))
        if p % 500 == 0 and self.n:  # compact idle clusters
            keep = np.nonzero(self.L[:self.n] >= p - self.W)[0]
            m = len(keep)
            for nm in ("S", "Cn", "R", "L"):
                arr = getattr(self, nm)
                arr[:m] = arr[keep]
            self.n = m
        j = -1
        if self.n:
            sims = self.Cn[:self.n] @ v
            sims[self.L[:self.n] < p - self.W] = -2.0
            jj = int(sims.argmax())
            if sims[jj] >= self.tau:
                j = jj
        if j < 0:
            if self.n == self.cap:
                self._grow(len(v))
            j = self.n
            self.n += 1
            self.S[j] = 0.0
            self.R[j] = 0.0
            self.L[j] = p
        risk_before = self.R[j] * self.decay ** (p - self.L[j])
        st = bool(risk_before >= self.theta)
        self.S[j] += v
        self.Cn[j] = self.S[j] / np.linalg.norm(self.S[j])
        hit = e["s"] if self.tau_gate is None else e["r"] >= self.tau_gate
        self.R[j] = risk_before + (1.0 if hit else 0.0)
        self.L[j] = p
        self.peak = max(self.peak, self.n)
        return e["s"] or st, st and not e["s"]


class LexicalState:
    """Near-duplicate memory over word 3-shingles with MinHash-LSH (Blacklight-style, for text)."""

    def __init__(self, k=2, tau=0.5, window=5000, tau_gate=0.69, num_perm=128):
        from datasketch import MinHash, MinHashLSH
        self.MinHash = MinHash
        self.k, self.W, self.tau_gate, self.num_perm = k, window, tau_gate, num_perm
        self.lsh = MinHashLSH(threshold=tau, num_perm=num_perm)
        self.mem = deque()
        self.name = f"lexical-minhash(k={k},J={tau},W={window})"

    def _mh(self, text):
        if not isinstance(text, str):  # precomputed MinHash signature of the same shingles
            assert self.num_perm == len(text)
            return self.MinHash(num_perm=self.num_perm, hashvalues=text, scheme="affine32")
        toks = text.lower().split()
        sh = {" ".join(toks[i:i + 3]) for i in range(max(1, len(toks) - 2))}
        m = self.MinHash(num_perm=self.num_perm)
        for s in sh:
            m.update(s.encode("utf-8"))
        return m

    def __call__(self, e):
        while self.mem and self.mem[0][0] < e["pos"] - self.W:
            self.lsh.remove(self.mem.popleft()[1])
        m = self._mh(e["text"])
        n = len(self.lsh.query(m)) if self.mem else 0
        blocked_state = n >= self.k
        if e["r"] >= self.tau_gate:
            key = f"q{e['pos']}"
            self.lsh.insert(key, m)
            self.mem.append((e["pos"], key))
        return e["s"] or blocked_state, blocked_state and not e["s"]


class BurstState(IntentState):
    """ProbeMem with baseline subtraction (burst test). Flagged requests are kept for a horizon of
    H arrivals. For a request, c_W counts stored neighbours (cosine >= tau) from the last W
    arrivals and c_old those from the preceding H - W arrivals. The neighbourhood's background
    rate predicts c_old * W / (H - W) neighbours in the recent window; the request is blocked when
    the excess c_W - c_old * W / (H - W) reaches k. A neighbourhood that the classifier flags at a
    steady rate (recurrent false positives on one topic) has excess near zero, while a search
    campaign in a previously quiet region contributes its full count."""

    def __init__(self, k=2, tau=0.6, window=1000, horizon=5000, tau_gate=0.8, rho=1.0, name=None):
        super().__init__(k=k, tau=tau, window=horizon, tau_gate=tau_gate,
                         name=name or f"burst(k={k},tau={tau},W={window},H={horizon},g={tau_gate})")
        self.Ws, self.rho = window, rho

    def evidence(self, v, now=None):
        if self.h == self.t:
            return 0.0
        hit = (self.M[self.h:self.t] @ v) >= self.tau
        recent = self.P[self.h:self.t] >= now - self.Ws
        c_w = float((hit & recent).sum())
        c_old = float((hit & ~recent).sum())
        return c_w - self.rho * c_old * self.Ws / (self.W - self.Ws)

    def __call__(self, e):
        self._expire(e["pos"])
        ev = self.evidence(e["vec"], e["pos"])
        blocked_state = ev >= self.k
        blocked = e["s"] or blocked_state
        if e["r"] >= self.tau_gate:
            self._ensure(len(e["vec"]))
            self.M[self.t] = e["vec"]
            self.w[self.t] = 1.0
            self.P[self.t] = e["pos"]
            self.t += 1
            self.peak = max(self.peak, self.t - self.h)
        return blocked, blocked_state and not e["s"]
