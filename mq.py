"""Models, training and evaluation as fixed in protocol.txt (4-qubit statevector simulator in numpy)."""
import json
import os
import sys
import time

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

NQ = 4
I2 = np.eye(2, dtype=complex)
PX = np.array([[0, 1], [1, 0]], dtype=complex)
PY = np.array([[0, -1j], [1j, 0]], dtype=complex)
PZ = np.array([[1, 0], [0, -1]], dtype=complex)
HD = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
GEN = {'x': PX, 'y': PY, 'z': PZ}
RING = [(q, (q + 1) % NQ) for q in range(NQ)]


def rot(axis, th):
    th = np.asarray(th, float)
    c, s = np.cos(th / 2), np.sin(th / 2)
    return c[..., None, None] * I2 - 1j * s[..., None, None] * GEN[axis]


# ---------------------------------------------------------------- circuits as op lists
def circuit(name):
    """Ops: ('enc', q) RY(x_q); ('h', q); ('rzx', q) RZ(x_q); ('zz', i, j) CNOT RZ_j((pi-x_i)(pi-x_j)) CNOT;
    ('rz'|'ry', q, k) trainable angle k; ('cx', c, t); ('L',) layer marker (noise is applied after each marker)."""
    ops, k = [], 0

    def layer(ent):
        nonlocal k
        for q in range(NQ):
            ops.extend([('rz', q, k), ('ry', q, k + 1), ('rz', q, k + 2)])
            k += 3
        ops.append(('L',))
        if ent:
            ops.extend(('cx', c, t) for c, t in RING)
            ops.append(('L',))

    def enc():
        ops.extend(('enc', q) for q in range(NQ))
        ops.append(('L',))

    if name == 'Q-A1':
        enc(); layer(True)
    elif name == 'Q-A3':
        enc(); [layer(True) for _ in range(3)]
    elif name in ('Q-R3', 'Q-R3n'):
        for _ in range(3):
            enc(); layer(name == 'Q-R3')
    elif name == 'Q-ZZ':
        for _ in range(2):
            ops.extend(('h', q) for q in range(NQ)); ops.append(('L',))
            ops.extend(('rzx', q) for q in range(NQ)); ops.append(('L',))
            for i, j in RING:
                ops.append(('zz', i, j))
            ops.append(('L',))
        layer(True); layer(True)
    else:
        raise ValueError(name)
    return ops, k


def n_twoq(ops):
    return sum(1 for o in ops if o[0] == 'cx') + 2 * sum(1 for o in ops if o[0] == 'zz')


def apply1(psi, U, q):
    """Single-qubit gate U ((2,2) or per-sample (B,2,2)) on qubit q; elementwise update of the two slices."""
    a = [slice(None)] * (NQ + 1)
    b = list(a)
    a[q + 1], b[q + 1] = 0, 1
    p0, p1 = psi[tuple(a)], psi[tuple(b)]
    if U.ndim == 2:
        u00, u01, u10, u11 = U[0, 0], U[0, 1], U[1, 0], U[1, 1]
    else:
        sh = (-1,) + (1,) * (NQ - 1)
        u00, u01, u10, u11 = (U[:, i, j].reshape(sh) for i, j in ((0, 0), (0, 1), (1, 0), (1, 1)))
    out = np.empty_like(psi)
    out[tuple(a)] = u00 * p0 + u01 * p1
    out[tuple(b)] = u10 * p0 + u11 * p1
    return out


def cx(psi, c, t):
    psi = psi.copy()
    idx = [slice(None)] * (NQ + 1)
    idx[c + 1] = 1
    sub = psi[tuple(idx)]
    psi[tuple(idx)] = np.flip(sub, axis=(t if t < c else t - 1) + 1)
    return psi


def run_ops(ops, X, th):
    B = len(X)
    psi = np.zeros((B,) + (2,) * NQ, complex)
    psi[(slice(None),) + (0,) * NQ] = 1
    for o in ops:
        kind = o[0]
        if kind == 'enc':
            psi = apply1(psi, rot('y', X[:, o[1]]), o[1])
        elif kind == 'h':
            psi = apply1(psi, HD, o[1])
        elif kind == 'rzx':
            psi = apply1(psi, rot('z', X[:, o[1]]), o[1])
        elif kind == 'zz':
            i, j = o[1], o[2]
            psi = cx(psi, i, j)
            psi = apply1(psi, rot('z', (np.pi - X[:, i]) * (np.pi - X[:, j])), j)
            psi = cx(psi, i, j)
        elif kind == 'cx':
            psi = cx(psi, o[1], o[2])
        elif kind in ('rz', 'ry'):
            psi = apply1(psi, rot(kind[1], th[..., o[2]]), o[1])
    return psi


def zexp(psi):
    p = np.abs(psi) ** 2
    out = []
    for q in range(NQ):
        m = np.moveaxis(p, q + 1, 1).reshape(len(p), 2, -1).sum(-1)
        out.append(m[:, 0] - m[:, 1])
    return np.stack(out, 1)


def qfeat(ops, X, th, need_jac=False):
    f = zexp(run_ops(ops, X, th))
    if not need_jac:
        return f, None
    B, K = len(X), len(th)
    TH = np.repeat(th[None, :], 2 * K, 0)        # parameter-shift rule, all shifts in one batch
    TH[np.arange(K), np.arange(K)] += np.pi / 2
    TH[K + np.arange(K), np.arange(K)] -= np.pi / 2
    THb = np.repeat(TH, B, 0)
    Xb = np.tile(X, (2 * K, 1))
    E = zexp(run_ops(ops, Xb, THb)).reshape(2 * K, B, NQ)
    J = np.transpose((E[:K] - E[K:]) / 2, (1, 2, 0))
    return f, J


# ---------------------------------------------------------------- noisy evaluation (density matrix, descriptive S3)
def full1(U, q):
    mats = [I2] * NQ
    mats[q] = U
    out = mats[0]
    for m in mats[1:]:
        out = np.kron(out, m)
    return out


def full_cx(c, t):
    D = 2 ** NQ
    M = np.zeros((D, D))
    for i in range(D):
        bits = [(i >> (NQ - 1 - q)) & 1 for q in range(NQ)]
        if bits[c]:
            bits[t] ^= 1
        j = sum(b << (NQ - 1 - q) for q, b in enumerate(bits))
        M[j, i] = 1
    return M.astype(complex)


CXF = {(c, t): full_cx(c, t) for c in range(NQ) for t in range(NQ) if c != t}
PAULIF = [[full1(P, q) for P in (PX, PY, PZ)] for q in range(NQ)]
ZF = [full1(PZ, q) for q in range(NQ)]


def noisy_feat(ops, x, th, p):
    D = 2 ** NQ
    rho = np.zeros((D, D), complex)
    rho[0, 0] = 1

    def U(M):
        nonlocal rho
        rho = M @ rho @ M.conj().T

    for o in ops:
        kind = o[0]
        if kind == 'enc':
            U(full1(rot('y', x[o[1]]), o[1]))
        elif kind == 'h':
            U(full1(HD, o[1]))
        elif kind == 'rzx':
            U(full1(rot('z', x[o[1]]), o[1]))
        elif kind == 'zz':
            i, j = o[1], o[2]
            U(CXF[(i, j)]); U(full1(rot('z', (np.pi - x[i]) * (np.pi - x[j])), j)); U(CXF[(i, j)])
        elif kind == 'cx':
            U(CXF[(o[1], o[2])])
        elif kind in ('rz', 'ry'):
            U(full1(rot(kind[1], th[o[2]]), o[1]))
        elif kind == 'L' and p > 0:
            for q in range(NQ):
                rho = (1 - p) * rho + p / 3 * sum(P @ rho @ P for P in PAULIF[q])
    return np.array([np.real(np.trace(Z @ rho)) for Z in ZF])


# ---------------------------------------------------------------- data
def data(split_seed):
    d = load_breast_cancer()
    X, y = d.data, (d.target == 0).astype(float)     # malignant = 1
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.30, stratify=y, random_state=split_seed)
    sc = StandardScaler().fit(Xtr)
    pca = PCA(n_components=NQ, random_state=0).fit(sc.transform(Xtr))
    Ztr, Zte = pca.transform(sc.transform(Xtr)), pca.transform(sc.transform(Xte))
    lo, hi = Ztr.min(0), Ztr.max(0)
    s = lambda Z: np.clip((Z - lo) / (hi - lo) * np.pi, 0, np.pi)
    Ztr, Zte = s(Ztr), s(Zte)
    itr, iva = train_test_split(np.arange(len(ytr)), test_size=0.20, stratify=ytr, random_state=split_seed)
    return Ztr[itr], ytr[itr], Ztr[iva], ytr[iva], Zte, yte


# ---------------------------------------------------------------- models: forward and gradient of BCE
QNAMES = ['Q-A1', 'Q-A3', 'Q-R3', 'Q-R3n', 'Q-ZZ']
CNAMES = ['C-LR', 'C-MLP', 'C-TR']
ALL = QNAMES + CNAMES


def glorot(rng, i, o):
    lim = np.sqrt(6 / (i + o))
    return rng.uniform(-lim, lim, (i, o))


def init(name, rng):
    if name in QNAMES:
        ops, k = circuit(name)
        return [rng.uniform(0, 2 * np.pi, k), glorot(rng, NQ, 1)[:, 0], np.zeros(1)]
    if name == 'C-LR':
        return [glorot(rng, NQ, 1)[:, 0], np.zeros(1)]
    if name == 'C-MLP':
        return [glorot(rng, NQ, 6), np.zeros(6), glorot(rng, 6, 1)[:, 0], np.zeros(1)]
    if name == 'C-TR':
        return [rng.normal(0, 1, (NQ, 8)), rng.uniform(0, 2 * np.pi, 8), glorot(rng, 8, 1)[:, 0], np.zeros(1)]


def sig(z):
    return 1 / (1 + np.exp(-z))


def forward(name, P, X, grad_y=None):
    """Return probabilities; if grad_y (labels) is given, also gradient of mean BCE w.r.t. every parameter."""
    if name in QNAMES:
        ops, _ = circuit(name)
        f, J = qfeat(ops, X, P[0], grad_y is not None)
        p = sig(f @ P[1] + P[2][0])
        if grad_y is None:
            return p, None
        g = (p - grad_y) / len(X)
        gf = g[:, None] * P[1][None, :]
        return p, [np.einsum('bq,bqk->k', gf, J), f.T @ g, np.array([g.sum()])]
    if name == 'C-LR':
        p = sig(X @ P[0] + P[1][0])
        if grad_y is None:
            return p, None
        g = (p - grad_y) / len(X)
        return p, [X.T @ g, np.array([g.sum()])]
    if name == 'C-MLP':
        h = np.tanh(X @ P[0] + P[1])
        p = sig(h @ P[2] + P[3][0])
        if grad_y is None:
            return p, None
        g = (p - grad_y) / len(X)
        gh = g[:, None] * P[2][None, :] * (1 - h ** 2)
        return p, [X.T @ gh, gh.sum(0), h.T @ g, np.array([g.sum()])]
    if name == 'C-TR':
        z = X @ P[0] + P[1]
        f = np.cos(z)
        p = sig(f @ P[2] + P[3][0])
        if grad_y is None:
            return p, None
        g = (p - grad_y) / len(X)
        gz = -g[:, None] * P[2][None, :] * np.sin(z)
        return p, [X.T @ gz, gz.sum(0), f.T @ g, np.array([g.sum()])]


def bce(p, y):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def n_params(name, rng=np.random.default_rng(0)):
    return int(sum(x.size for x in init(name, rng)))


def twoq(name):
    return n_twoq(circuit(name)[0]) if name in QNAMES else 0


def check_grads(seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, np.pi, (9, NQ))
    y = (rng.uniform(size=9) > 0.5).astype(float)
    out = {}
    for name in ALL:
        P = init(name, rng)
        _, G = forward(name, P, X, y)
        err = 0
        for i, x in enumerate(P):
            for j in range(x.size):
                Pp = [a.copy() for a in P]; Pm = [a.copy() for a in P]
                Pp[i].flat[j] += 1e-6; Pm[i].flat[j] -= 1e-6
                num = (bce(forward(name, Pp, X)[0], y) - bce(forward(name, Pm, X)[0], y)) / 2e-6
                err = max(err, abs(num - G[i].flat[j]))
        out[name] = err
    return out


# ---------------------------------------------------------------- training and evaluation
def train(name, split_seed, init_seed, lr=0.05, max_ep=300, patience=50):
    Xtr, ytr, Xva, yva, Xte, yte = data(split_seed)
    rng = np.random.default_rng([split_seed, init_seed, ALL.index(name)])
    P = init(name, rng)
    m = [np.zeros_like(x) for x in P]
    v = [np.zeros_like(x) for x in P]
    best, bestP, since, ep_best = np.inf, None, 0, 0
    t0 = time.time()
    for ep in range(1, max_ep + 1):
        _, G = forward(name, P, Xtr, ytr)
        for i, g in enumerate(G):
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * g * g
            P[i] = P[i] - lr * (m[i] / (1 - 0.9 ** ep)) / (np.sqrt(v[i] / (1 - 0.999 ** ep)) + 1e-8)
        vl = bce(forward(name, P, Xva)[0], yva)
        if vl < best - 1e-9:
            best, bestP, since, ep_best = vl, [x.copy() for x in P], 0, ep
        else:
            since += 1
            if since >= patience:
                break
    P = bestP
    pte = forward(name, P, Xte)[0]
    auc = roc_auc_score(yte, pte)
    nrng = np.random.default_rng([split_seed, init_seed, 99])
    noisy = [roc_auc_score(yte, forward(name, P, Xte + nrng.normal(0, 0.1, Xte.shape))[0]) for _ in range(5)]
    out = dict(model=name, split=split_seed, seed=init_seed, epochs=ep, best_epoch=ep_best, val_bce=best,
               seconds=time.time() - t0, auc=auc, bacc=balanced_accuracy_score(yte, pte >= 0.5),
               brier=float(np.mean((pte - yte) ** 2)), auc_input_noise=float(np.mean(noisy)),
               robust_drop=float(auc - np.mean(noisy)), params=n_params(name), twoq=twoq(name),
               test_prob=pte.tolist(), test_y=yte.tolist())
    if name in QNAMES:
        ops, _ = circuit(name)
        for p in (0.001, 0.01):
            fn = np.array([noisy_feat(ops, x, P[0], p) for x in Xte])
            out[f'auc_gate_noise_{p}'] = roc_auc_score(yte, sig(fn @ P[1] + P[2][0]))
    out['weights'] = [x.tolist() for x in P]
    return out


def plan():
    return [(m, s, i) for s in range(10) for i in range(3) for m in ALL]


if __name__ == '__main__':
    part, nparts = int(sys.argv[1]), int(sys.argv[2])
    os.makedirs('runs', exist_ok=True)
    for j, (m, s, i) in enumerate(plan()):
        if j % nparts != part:
            continue
        fn = f'runs/{m}_{s}_{i}.json'
        if os.path.exists(fn):
            continue
        r = train(m, s, i)
        json.dump(r, open(fn, 'w'))
        print(j, fn, round(r['auc'], 4), r['epochs'], round(r['seconds'], 1), flush=True)
