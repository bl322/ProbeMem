"""ProbeMem-MS (one gated memory read at several window scales) and RingMem (the gated memory in a
ring of HNSW indexes with exact window semantics; needs faiss-cpu)."""
import numpy as np

from .defenses import IntentState


class MultiScale(IntentState):
    """ProbeMem-MS: one gated memory kept for the longest horizon, read at several scales.
    Scale j = (W_j, H_j, k_j): c_new counts neighbours from the last W_j arrivals, c_old those from
    the preceding H_j - W_j arrivals; the excess c_new - c_old W_j / (H_j - W_j) (or c_new when
    H_j = W_j) is compared with k_j. A request is blocked when any scale fires."""

    def __init__(self, scales, tau=0.6, tau_gate=0.8, name=None):
        self.scales = [(int(w), int(h), float(k)) for w, h, k in scales]
        super().__init__(k=1, tau=tau, window=max(h for _, h, _ in self.scales), tau_gate=tau_gate,
                         name=name or "ms(tau={},g={},S={})".format(
                             tau, tau_gate, "|".join(f"{w}-{h}-{k:g}" for w, h, k in self.scales)))

    def fires(self, v, now):
        if self.h == self.t:
            return False
        hit = (self.M[self.h:self.t] @ v) >= self.tau
        P = self.P[self.h:self.t][hit]
        for w, h, k in self.scales:
            c_new = float((P >= now - w).sum())
            if h > w:
                c_old = float(((P >= now - h) & (P < now - w)).sum())
                c_new -= c_old * w / (h - w)
            if c_new >= k:
                return True
        return False

    def __call__(self, e):
        self._expire(e["pos"])
        st = self.fires(e["vec"], e["pos"])
        if e["r"] >= self.tau_gate:
            self._ensure(len(e["vec"]))
            self.M[self.t], self.w[self.t], self.P[self.t] = e["vec"], 1.0, e["pos"]
            self.t += 1
            self.peak = max(self.peak, self.t - self.h)
        return e["s"] or st, st and not e["s"]


class RingMem:
    """Gated memory in a ring of HNSW indexes whose buckets cover fixed spans of L = ceil(H / B)
    arrivals. A bucket is dropped once its whole span is older than the horizon H, and neighbours
    returned from a partially expired bucket are filtered by their stored arrival position, so the
    counted set equals the exact window's up to the ANN search (top-K per bucket at efSearch).
    window == horizon gives ProbeMem; window < horizon gives the burst statistic of ProbeMem-B."""

    def __init__(self, k=1, tau=0.6, window=500, horizon=None, tau_gate=0.8, B=8, K=32, M=16, ef=64,
                 name=None):
        import faiss
        self.faiss = faiss
        self.k, self.tau, self.Ws, self.tau_gate = k, tau, window, tau_gate
        self.H = horizon or window
        self.L = int(np.ceil(self.H / B))
        self.K, self.Mh, self.ef = K, M, ef
        self.buckets = {}  # bucket id -> (index, positions list)
        self.name = name or f"ring(k={k},tau={tau},W={window},H={self.H},g={tau_gate},B={B})"
        self.peak = 0
        self.stored = 0

    def _bucket(self, bid, d):
        if bid not in self.buckets:
            idx = self.faiss.IndexHNSWFlat(d, self.Mh, self.faiss.METRIC_INNER_PRODUCT)
            idx.hnsw.efSearch = self.ef
            self.buckets[bid] = (idx, [])
        return self.buckets[bid]

    def __call__(self, e):
        p, v = e["pos"], np.ascontiguousarray(e["vec"][None], dtype=np.float32)
        lo = p - self.H
        for bid in [b for b in self.buckets if (b + 1) * self.L - 1 < lo]:
            self.stored -= self.buckets.pop(bid)[0].ntotal
        c_new = c_old = 0
        for idx, pos in self.buckets.values():
            if idx.ntotal == 0:
                continue
            D, I = idx.search(v, min(self.K, idx.ntotal))
            for s, i in zip(D[0], I[0]):
                if i < 0 or s < self.tau or pos[i] < lo:
                    continue
                if pos[i] >= p - self.Ws:
                    c_new += 1
                else:
                    c_old += 1
        ev = c_new - (c_old * self.Ws / (self.H - self.Ws) if self.H > self.Ws else 0.0)
        st = ev >= self.k
        if e["r"] >= self.tau_gate:
            idx, pos = self._bucket(p // self.L, v.shape[1])
            idx.add(v)
            pos.append(p)
            self.stored += 1
            self.peak = max(self.peak, self.stored)
        return e["s"] or st, st and not e["s"]
