"""Checks for the paper 'Two outputs need width n+2'.

1. Symbolic: for n = 2..9 the identity
   Delta f_2 - q Delta f_1 = 4a (t C + E)
   holds identically (v on the unit sphere, written with v.v = 1 substituted).
2. Numeric (float64), with the paper's delta = 1/(32 n^4): C >= 1/(8n), |E| <= 2 n^{5/2} delta^2, and on the
   faces of D the two differences have the signs of s and t with the stated margins.
3. Control: with l replaced by 0 the coefficient C vanishes at the coordinate
   vectors, and the t-face sign check fails there.
Exit 0 iff 1 and 2 pass and the control fails as it should.
"""
import sys
import numpy as np
import sympy as sp

ok = True

# ---------- 1. symbolic identity ----------
for n in range(2, 10):
    v = sp.symbols('v1:%d' % (n + 1))
    s, t = sp.symbols('s t')
    A = sp.diag(*range(1, n + 1))
    V = sp.Matrix(v)
    q = (V.T * A * V)[0]
    W = A * V - q * V
    ell = sum(v)
    w = s * V + t * W
    r = t * ell
    a = 1 + r
    P = w + a * V
    Q = w - a * V

    def f(x):
        nx = (x.T * x)[0]
        return nx, (x.T * A * x)[0] + (nx - 1) * sum(x)

    f1P, f2P = f(P)
    f1Q, f2Q = f(Q)
    d1 = f1P - f1Q
    d2 = f2P - f2Q
    C = (W.T * W)[0] + ell ** 2
    E = sp.Rational(1, 2) * ((w.T * w)[0] + r ** 2) * ell + s * sum(w)
    lhs = d2 - q * d1
    rhs = 4 * a * (t * C + E)
    # use v.v = 1: substitute v_n^2 = 1 - sum others via polynomial remainder
    vv = sum(x ** 2 for x in v) - 1
    diff = sp.expand(lhs - rhs)
    rem = sp.reduced(diff, [vv], *v, order='lex')[1] if diff != 0 else 0
    rem1 = sp.reduced(sp.expand(d1 - 4 * a * s), [vv], *v, order='lex')[1]
    good = (sp.expand(rem) == 0) and (sp.expand(rem1) == 0)
    print('n=%d identity (2) and Delta f_1 = 4as: %s' % (n, 'OK' if good else 'FAIL'))
    ok &= good

# ---------- 2. numeric bounds and face signs ----------
rng = np.random.default_rng(1)

def data(n, v, lzero=False):
    A = np.arange(1, n + 1, dtype=float)
    q = float(np.sum(A * v * v))
    W = A * v - q * v
    ell = 0.0 if lzero else float(v.sum())
    return q, W, ell

def fpair(n, x, lzero=False):
    A = np.arange(1, n + 1, dtype=float)
    nx = float(x @ x)
    return nx, float(np.sum(A * x * x)) + (0.0 if lzero else (nx - 1) * float(x.sum()))

def face_check(n, lzero=False, trials=4000):
    # the paper's parameters: delta = 1/(32 n^4); asserted margins:
    # |Delta f_1| >= 2 delta on |s| = delta, |Delta f_2 - q Delta f_1| > delta/(8n) on |t| = delta,
    # |E| <= 2 n^{5/2} delta^2 everywhere sampled (floating point, float64)
    delta = 1.0 / (32 * n ** 4)
    Ebound = 2 * n ** 2.5 * delta ** 2
    bad = 0
    cmin = np.inf
    vs = [rng.standard_normal(n) for _ in range(trials)]
    vs += [np.eye(n)[i] * sg for i in range(n) for sg in (1, -1)]
    for v in vs:
        v = v / np.linalg.norm(v)
        q, W, ell = data(n, v, lzero)
        C = W @ W + ell ** 2
        cmin = min(cmin, C)
        for (s, t) in [(delta, u) for u in np.linspace(-delta, delta, 5)] + \
                      [(-delta, u) for u in np.linspace(-delta, delta, 5)] + \
                      [(u, delta) for u in np.linspace(-delta, delta, 5)] + \
                      [(u, -delta) for u in np.linspace(-delta, delta, 5)]:
            r = t * ell
            a = 1 + r
            w = s * v + t * W
            P, Q = w + a * v, w - a * v
            f1P, f2P = fpair(n, P, lzero)
            f1Q, f2Q = fpair(n, Q, lzero)
            d1 = f1P - f1Q
            d2 = (f2P - f2Q) - q * d1
            E = 0.5 * (w @ w + r * r) * ell + s * (0.0 if lzero else float(w.sum()))
            if abs(E) > Ebound * (1 + 1e-9):
                bad += 1
            if abs(s) == delta and not (np.sign(d1) == np.sign(s) and abs(d1) >= 2 * delta * (1 - 1e-9)):
                bad += 1
            if abs(t) == delta and not (np.sign(d2) == np.sign(t) and abs(d2) > delta / (8 * n)):
                bad += 1
    return cmin, bad

for n in range(2, 10):
    cmin, bad = face_check(n)
    good = cmin >= 1.0 / (8 * n) and bad == 0
    print('n=%d min C over samples %.4f (bound 1/(8n)=%.4f), face-sign failures %d: %s'
          % (n, cmin, 1.0 / (8 * n), bad, 'OK' if good else 'FAIL'))
    ok &= good

# ---------- 3. control ----------
cmin, bad = face_check(5, lzero=True, trials=500)
control_failed = (cmin < 1e-12) and bad > 0
print('control (l = 0), n=5: min C %.2e, face-sign failures %d: %s'
      % (cmin, bad, 'fails as expected' if control_failed else 'DID NOT FAIL'))
ok &= control_failed

print('RESULT', 'PASS' if ok else 'FAIL')
sys.exit(0 if ok else 1)
