import numpy as np, pandas as pd
def assign(rallies, O, first=None, end=None, per_shot=1.0, brk=9.0, skip_on=1.0, miss_r=6.0):
    """rallies: list of (n_shots, log_start, log_end). O: sorted onset times.
    Returns list of onset index per rally (or -1)."""
    if first is not None: O = O[O >= first - 3]
    if end is not None: O = O[O <= end]
    K, J = len(rallies), len(O); NEG = -1e9
    n = np.array([r[0] for r in rallies]); L0 = np.array([r[1] for r in rallies]); L1 = np.array([r[2] for r in rallies])
    dur = np.maximum(n * per_shot, 1.5)
    # score[k][j]: best total if rally k at onset j
    S = np.full((K, J), NEG); B = np.full((K, J, 2), -1, int)
    for j in range(J):
        S[0, j] = -skip_on * j - (0 if first is None else 2.0 * abs(O[j] - first))
    for k in range(1, K):
        for kp in range(max(0, k - 3), k):
            for j in range(J):
                gap = O[j] - O[:j]                       # from onset of kp to onset of k
                need = dur[kp] + brk * 0.6
                ok = gap >= need
                lg = max(L0[k] - L1[kp], 1.0) + (L1[kp] - L0[kp]) * 0.8
                exp = np.clip(lg, need + 3, 60)
                c = 0.5 * (np.log(np.maximum(gap, 1e-3) / exp) / 0.6) ** 2
                c = np.minimum(c, 4.0)
                skipped = j - np.arange(j) - 1
                v = S[kp, :j] - c - skip_on * skipped - miss_r * (k - kp - 1)
                v[~ok] = NEG
                if len(v) == 0: continue
                jp = int(np.argmax(v))
                if v[jp] > S[k, j]: S[k, j] = v[jp]; B[k, j] = (kp, jp)
    # finish
    best, bk, bj = NEG, -1, -1
    for k in range(K):
        for j in range(J):
            v = S[k, j] - miss_r * (K - 1 - k) - skip_on * (J - 1 - j) * 0.3
            if v > best: best, bk, bj = v, k, j
    out = [-1] * K; k, j = bk, bj
    while k >= 0:
        out[k] = j; k, j = B[k, j]
    return [O[j] if j >= 0 else None for j in out]
