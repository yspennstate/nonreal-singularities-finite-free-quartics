"""Exact rational checks for the paper
"Nonreal Singularities of Finite Free Quartic Curves".

Pure Python standard library only (zero external packages, zero floating-point
approximations, fixed deterministic seed for the 128-motion permutation test).
Runs natively on Windows, macOS, and Linux.
"""

from fractions import Fraction as F
from functools import reduce
from itertools import combinations, permutations
from math import prod
import random
import time

# Univariate polynomials over Q are tuples of Fractions in increasing degree:
# () represents 0; (c0, c1, ..., cd) represents c0 + c1*t + ... + cd*t^d with cd != 0.
ZERO = ()
ONE = (F(1),)
T = (F(0), F(1))


def poly(*coeffs):
    c = [F(x) for x in coeffs]
    while c and c[-1] == 0:
        c.pop()
    return tuple(c)


def deg(a):
    return len(a) - 1


def monic(a):
    if not a:
        return ZERO
    inv = F(1) / a[-1]
    return tuple(inv * x for x in a)


def scale(a, c):
    c = F(c)
    if c == 0 or not a:
        return ZERO
    return tuple(c * x for x in a)


def add(a, b):
    n = max(len(a), len(b))
    c = [F(0)] * n
    for i, x in enumerate(a):
        c[i] += x
    for i, x in enumerate(b):
        c[i] += x
    return poly(*c)


def sub(a, b):
    return add(a, scale(b, -1))


def mul(a, b):
    if not a or not b:
        return ZERO
    c = [F(0)] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        for j, bj in enumerate(b):
            c[i + j] += ai * bj
    return poly(*c)


def diff(a):
    if len(a) <= 1:
        return ZERO
    return poly(*(i * a[i] for i in range(1, len(a))))


def divrem(a, b):
    if not b:
        raise ZeroDivisionError("polynomial division by zero")
    if len(a) < len(b):
        return ZERO, a
    q = [F(0)] * (len(a) - len(b) + 1)
    rem = list(a)
    lb = len(b)
    lead_b = b[-1]
    while len(rem) >= lb:
        shift = len(rem) - lb
        coef = rem[-1] / lead_b
        q[shift] = coef
        for i in range(lb):
            rem[shift + i] -= coef * b[i]
        while rem and rem[-1] == 0:
            rem.pop()
    return poly(*q), tuple(rem)


def poly_gcd(a, b):
    while b:
        a, b = b, divrem(a, b)[1]
    return monic(a)


def squarefree(a):
    if not a:
        return ZERO
    g = poly_gcd(a, diff(a))
    q, r = divrem(a, g)
    assert not r
    return monic(q)


def eval_poly(a, x):
    x = F(x)
    val = F(0)
    for c in reversed(a):
        val = val * x + c
    return val


def sturm_real_root_count(a):
    """Exact number of distinct real roots of nonzero a in Q[t] via Sturm's theorem."""
    sf = squarefree(a)
    if deg(sf) <= 0:
        return 0
    chain = [sf, diff(sf)]
    while deg(chain[-1]) > 0:
        _, r = divrem(chain[-2], chain[-1])
        if not r:
            break
        chain.append(scale(r, -1))

    def sign_changes(seq):
        nz = [s for s in seq if s != 0]
        return sum(1 for u, v in zip(nz, nz[1:]) if u * v < 0)

    def sign_at_inf(p, pos=True):
        lead = 1 if p[-1] > 0 else -1
        if pos or (deg(p) % 2 == 0):
            return lead
        return -lead

    v_neg = sign_changes([sign_at_inf(p, False) for p in chain])
    v_pos = sign_changes([sign_at_inf(p, True) for p in chain])
    return v_neg - v_pos


def poly_str(a):
    if not a:
        return "0"
    parts = []
    for i, c in enumerate(a):
        if c == 0:
            continue
        if i == 0:
            parts.append(str(c))
        elif i == 1:
            parts.append(f"({c})*t")
        else:
            parts.append(f"({c})*t^{i}")
    return " + ".join(parts)


# --- Finite free quartic helpers ---

def esym(vals, k):
    return sum(prod(g) for g in combinations(vals, k))


def centered(vals):
    m = F(sum(vals), len(vals))
    return [F(v) - m for v in vals]


def averaged_quartic_coeffs(a, b):
    """Brute-force average over all 24 permutations in S_4."""
    res = ZERO
    for perm in permutations(b):
        term = reduce(mul, (poly(-ai - bi, 1) for ai, bi in zip(a, perm)), ONE)
        res = add(res, term)
    return scale(res, F(1, 24))


def closed_quartic_coeffs(a, b):
    """Closed centered formula (eq:coeff) for centered vectors a, b."""
    a2, b2 = esym(a, 2), esym(b, 2)
    return poly(
        esym(a, 4) + esym(b, 4) + a2 * b2 * F(1, 6),
        -esym(a, 3) - esym(b, 3),
        a2 + b2,
        0,
        1,
    )


def motion_pqr(a, b, u, v):
    """Exact polynomial forms p(t), q(t), r(t) in Q[t] for centered inputs A(t), B(t)."""
    ac, bc, uc, vc = centered(a), centered(b), centered(u), centered(v)
    A = [poly(ai, ui) for ai, ui in zip(ac, uc)]
    B = [poly(bi, vi) for bi, vi in zip(bc, vc)]

    def poly_esym(vec, k):
        acc = ZERO
        for grp in combinations(vec, k):
            acc = add(acc, reduce(mul, grp, ONE))
        return acc

    a2, b2 = poly_esym(A, 2), poly_esym(B, 2)
    a3, b3 = poly_esym(A, 3), poly_esym(B, 3)
    a4, b4 = poly_esym(A, 4), poly_esym(B, 4)
    p = add(a2, b2)
    q = scale(add(a3, b3), -1)
    r = add(add(a4, b4), scale(mul(a2, b2), F(1, 6)))
    return p, q, r


def quartic_disc_pqr(p, q, r):
    """Exact x-discriminant of x^4 + p*x^2 + q*x + r in Q[t]:
    256 r^3 - 128 p^2 r^2 + 144 p q^2 r - 27 q^4 + 16 p^4 r - 4 p^3 q^2.
    """
    p2 = mul(p, p)
    p3 = mul(p2, p)
    p4 = mul(p2, p2)
    q2 = mul(q, q)
    q4 = mul(q2, q2)
    r2 = mul(r, r)
    r3 = mul(r2, r)
    return reduce(
        add,
        [
            scale(r3, 256),
            scale(mul(p2, r2), -128),
            scale(mul(mul(p, q2), r), 144),
            scale(q4, -27),
            scale(mul(p4, r), 16),
            scale(mul(p3, q2), -4),
        ],
        ZERO,
    )


def remainder_matrix_columns(p, q, r):
    """3x6 remainder matrix M(t) modulo C = x^3 + (p/2)x + q/4."""
    def shift(col):
        c0, c1, c2 = col
        return (
            mul(scale(q, F(-1, 4)), c2),
            add(c0, mul(scale(p, F(-1, 2)), c2)),
            c1,
        )

    R_col = (r, scale(q, F(3, 4)), scale(p, F(1, 2)))
    J_col = (diff(r), diff(q), diff(p))
    return (
        R_col, shift(R_col), shift(shift(R_col)),
        J_col, shift(J_col), shift(shift(J_col)),
    )


def det3(cols):
    a, b, c = cols
    res = ZERO
    for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        cof = sub(mul(b[j], c[k]), mul(b[k], c[j]))
        res = add(res, mul(a[i], cof))
    return res


def minor_gcd_and_res(p, q, r):
    cols = remainder_matrix_columns(p, q, r)
    first_minor = det3(cols[:3])
    g = ZERO
    for chosen in combinations(cols, 3):
        m = det3(chosen)
        if m:
            g = poly_gcd(g, m) if g else monic(m)
    return g, first_minor


# --- Exact fiber gcd in K[x] where K = Q[t] / (Q_mod(t)) (Q_mod irreducible quadratic) ---

def field_mul(a, b, mod):
    return divrem(mul(a, b), mod)[1]


def field_inv(a, mod):
    """Extended Euclidean inverse in Q[t]/(mod)."""
    r0, r1 = mod, divrem(a, mod)[1]
    t0, t1 = ZERO, ONE
    while r1:
        q, r2 = divrem(r0, r1)
        r0, r1 = r1, r2
        t0, t1 = t1, sub(t0, mul(q, t1))
    assert deg(r0) == 0 and r0 != ZERO, "Not invertible modulo Q_mod"
    return divrem(scale(t0, F(1) / r0[0]), mod)[1]


def kx_norm(P, mod):
    c = [divrem(ci, mod)[1] for ci in P]
    while c and not c[-1]:
        c.pop()
    return c


def kx_monic(P, mod):
    P = kx_norm(P, mod)
    if not P:
        return []
    inv = field_inv(P[-1], mod)
    return [field_mul(ci, inv, mod) for ci in P]


def kx_rem(A, B, mod):
    A = kx_norm(A, mod)
    B = kx_norm(B, mod)
    assert B
    inv = field_inv(B[-1], mod)
    lb = len(B)
    while len(A) >= lb:
        shift = len(A) - lb
        coef = field_mul(A[-1], inv, mod)
        for i in range(lb):
            A[shift + i] = divrem(sub(A[shift + i], field_mul(coef, B[i], mod)), mod)[1]
        while A and not A[-1]:
            A.pop()
    return A


def kx_gcd(A, B, mod):
    A, B = kx_norm(A, mod), kx_norm(B, mod)
    while B:
        A, B = B, kx_rem(A, B, mod)
    return kx_monic(A, mod)


def fiber_gcd_mod_Q(p, q, r, Q_mod):
    """Compute monic gcd(C(x,t), R(x,t), J(x,t)) in (Q[t]/(Q_mod))[x]."""
    C = [scale(q, F(1, 4)), scale(p, F(1, 2)), ZERO, ONE]
    R = [r, scale(q, F(3, 4)), scale(p, F(1, 2))]
    J = [diff(r), diff(q), diff(p)]
    return kx_gcd(kx_gcd(C, R, Q_mod), J, Q_mod)


def even_dilation(f, g, U, V):
    p = scale(add(U, V), -1)
    r = add(add(scale(mul(U, U), f), scale(mul(U, V), F(1, 6))), scale(mul(V, V), g))
    return p, ZERO, r


def main():
    t0 = time.perf_counter()
    print("=== Exact rational checks: nonreal singularities of finite free quartics ===")

    # ------------------------------------------------------------------
    # SUITE 1: 128 deterministic integer motions x 24 permutations
    # ------------------------------------------------------------------
    rng = random.Random(20261222)
    eval_pts = [F(-2), F(-1, 2), F(0), F(1, 3), F(2)]
    total_checked = 0
    for idx in range(128):
        a = [rng.randint(-9, 9) for _ in range(4)]
        b = [rng.randint(-9, 9) for _ in range(4)]
        u = [rng.randint(-6, 6) for _ in range(4)]
        v = [rng.randint(-6, 6) for _ in range(4)]
        p_t, q_t, r_t = motion_pqr(a, b, u, v)
        for tv in eval_pts:
            aa = centered([ai + tv * ui for ai, ui in zip(a, u)])
            bb = centered([bi + tv * vi for bi, vi in zip(b, v)])
            avg = averaged_quartic_coeffs(aa, bb)
            cls = closed_quartic_coeffs(aa, bb)
            ev = poly(eval_poly(r_t, tv), eval_poly(q_t, tv), eval_poly(p_t, tv), 0, 1)
            assert avg == cls == ev, (idx, tv, avg, cls, ev)
            total_checked += 1
    print(f"[SUITE 1] Centered permutation identity: 128 motions x 5 params x 24 perms "
          f"({total_checked} checks = {total_checked * 24} products) EXACT MATCH")

    # ------------------------------------------------------------------
    # SUITE 2: Sturm self-check + Resultant/Discriminant identity
    # ------------------------------------------------------------------
    assert sturm_real_root_count(poly(1, 0, 1)) == 0
    assert sturm_real_root_count(poly(-3, 1, -3, 1)) == 1  # (t-3)(t^2+1)
    assert sturm_real_root_count(poly(4, 0, -5, 0, 1)) == 4  # (t^2-1)(t^2-4)
    assert sturm_real_root_count(poly(F(45, 8), 4, 1)) == 0  # (t+2)^2 + 13/8
    a_ref, b_ref = (-5, -1, 2, 8), (-4, 0, 3, 7)
    u_ref, v_ref = (1, -2, 5, 0), (2, 4, -1, 3)
    p_ref, q_ref, r_ref = motion_pqr(a_ref, b_ref, u_ref, v_ref)
    D_ref, M012_ref = minor_gcd_and_res(p_ref, q_ref, r_ref)
    disc_ref = quartic_disc_pqr(p_ref, q_ref, r_ref)
    assert M012_ref == scale(disc_ref, F(1, 256)), "Res(C,R) != 4^{-4} Disc_x(G)"
    assert deg(D_ref) <= 12 and eval_poly(D_ref, 0) != 0
    print(f"[SUITE 2] Sturm self-test PASS; exact Res(C,R) = 4^(-4) Disc_x(G) identity verified "
          f"(deg Disc={deg(disc_ref)}, deg D={deg(D_ref)}, D(0)!=0)")

    # ------------------------------------------------------------------
    # SUITE 3: Restrictions (constant, common dilation, 1-coordinate motion)
    # ------------------------------------------------------------------
    p0, q0, r0 = poly(eval_poly(p_ref, 0)), poly(eval_poly(q_ref, 0)), poly(eval_poly(r_ref, 0))
    D_const, _ = minor_gcd_and_res(p0, q0, r0)
    assert D_const == ONE

    dil = poly(1, 1)  # 1 + t
    dil2 = mul(dil, dil)
    dil3 = mul(dil2, dil)
    dil4 = mul(dil2, dil2)
    D_dil, _ = minor_gcd_and_res(mul(p0, dil2), mul(q0, dil3), mul(r0, dil4))
    sf_dil = squarefree(D_dil)
    assert sf_dil == dil and sturm_real_root_count(sf_dil) == deg(sf_dil) == 1

    # 10 deterministic single-coordinate motions (after removing translations)
    for k in range(10):
        a1 = sorted(rng.sample(range(-12, 13), 4))
        b1 = sorted(rng.sample(range(-12, 13), 4))
        speed = rng.choice([-5, -3, -2, -1, 1, 2, 3, 5])
        u1 = [speed, 0, 0, 0]
        v1 = [0, 0, 0, 0]
        p1, q1, r1 = motion_pqr(a1, b1, u1, v1)
        D1, M1 = minor_gcd_and_res(p1, q1, r1)
        assert M1 == scale(quartic_disc_pqr(p1, q1, r1), F(1, 256))
        assert eval_poly(D1, 0) != 0 and deg(D1) <= 12
        sf1 = squarefree(D1)
        rc1 = sturm_real_root_count(sf1)
        assert rc1 == deg(sf1), (k, sf1, rc1)
    print(f"[SUITE 3] Restrictions verified: constant (D=1), common dilation (sqfree D=1+t, "
          f"1 real / 0 nonreal), 10/10 single-coordinate motions (0 nonreal roots via Sturm)")

    # ------------------------------------------------------------------
    # SUITE 4: Retained line-factor case (stationary input + moving opposite pair)
    # ------------------------------------------------------------------
    # a = (+-1, +-sqrt(2)) => e2=-3, e3=0, e4=2
    # b(t) = (+-sqrt(3/8), +-(t+2)) => e2 = -3/8 - (t+2)^2, e3=0, e4 = (3/8)(t+2)^2
    b_sq = poly(4, 4, 1)  # (t+2)^2
    e2a, e4a = poly(-3), poly(2)
    e2b = scale(add(poly(F(3, 8)), b_sq), -1)
    e4b = scale(b_sq, F(3, 8))
    p_st = add(e2a, e2b)
    q_st = ZERO
    r_st = add(add(e4a, e4b), scale(mul(e2a, e2b), F(1, 6)))
    # Check exact factorization G(x,t) = (x^2 - 7/8)(x^2 - 5/2 - (t+2)^2)
    assert p_st == scale(add(poly(F(27, 8)), b_sq), -1)
    assert r_st == scale(add(poly(F(5, 2)), b_sq), F(7, 8))
    Q_st = add(b_sq, poly(F(13, 8)))  # (t+2)^2 + 13/8 = t^2 + 4t + 45/8
    assert Q_st[1] ** 2 - 4 * Q_st[0] == F(-13, 2) < 0
    D_st, M_st = minor_gcd_and_res(p_st, q_st, r_st)
    assert M_st == scale(quartic_disc_pqr(p_st, q_st, r_st), F(1, 256))
    assert D_st == mul(Q_st, Q_st)
    assert squarefree(D_st) == Q_st and sturm_real_root_count(Q_st) == 0
    fg_st = fiber_gcd_mod_Q(p_st, q_st, r_st, Q_st)
    # Fiber gcd mod Q_st must be x^2 - 7/8 (both retained lines x = +-sqrt(7/8) collide simultaneously)
    assert fg_st == [poly(F(-7, 8)), ZERO, ONE], fg_st
    print(f"[SUITE 4] Stationary + moving pair: D = Q^2, sqfree D = {poly_str(Q_st)} "
          f"(disc=-13/2, Sturm real=0, fiber gcd = x^2 - 7/8) EXACT MATCH")

    # ------------------------------------------------------------------
    # SUITE 5: No retained line — Independent symmetric dilations & both shapes changing
    # ------------------------------------------------------------------
    U, V = ONE, poly(1, 2, 1)  # U=1, V=(1+t)^2

    # 5a. First condition only: f=1/16, g=1/9 (fg=1/144, (1-4f)(1-4g)=5/12 != 4/9)
    p1, q1, r1 = even_dilation(F(1, 16), F(1, 9), U, V)
    Q1 = add(V, poly(F(3, 4)))  # (1+t)^2 + 3/4 = t^2 + 2t + 7/4
    D1, M1 = minor_gcd_and_res(p1, q1, r1)
    assert M1 == scale(quartic_disc_pqr(p1, q1, r1), F(1, 256))
    assert D1 == Q1 and squarefree(D1) == Q1 and sturm_real_root_count(Q1) == 0
    # Verify H(0,Y,T) = r1 = (1/144)(3U + 4V)^2 = (1/9) Q1^2
    assert r1 == scale(mul(Q1, Q1), F(1, 9))
    # Verify E = p^2 - 4r has 4 simple projective zeros (irreducibility obstruction)
    E1 = sub(mul(p1, p1), scale(r1, 4))
    assert deg(E1) == 4 and poly_gcd(E1, diff(E1)) == ONE and sturm_real_root_count(E1) == 0
    fg1 = fiber_gcd_mod_Q(p1, q1, r1, Q1)
    assert fg1 == [ZERO, ONE], fg1  # x = 0

    # 5b. Second condition only: f=1/16, g=11/108 ((1-4f)(1-4g)=4/9)
    p2, q2, r2 = even_dilation(F(1, 16), F(11, 108), U, V)
    Q2 = add(V, poly(F(9, 8)))  # (1+t)^2 + 9/8 = t^2 + 2t + 17/8
    D2, _ = minor_gcd_and_res(p2, q2, r2)
    assert D2 == mul(Q2, Q2) and squarefree(D2) == Q2 and sturm_real_root_count(Q2) == 0
    fg2 = fiber_gcd_mod_Q(p2, q2, r2, Q2)
    # Fiber gcd is x^2 + p/2 mod Q2 = x^2 - 1/16 (since U=1, V=-9/8 => p=-(1-9/8)=1/8 => x^2=-p/2=-1/16)
    assert fg2 == [poly(F(1, 16)), ZERO, ONE], fg2

    # 5c. Both conditions jointly: f=g=1/12 (p=0 at V=-1)
    p3, q3, r3 = even_dilation(F(1, 12), F(1, 12), U, V)
    Q3 = add(V, ONE)  # (1+t)^2 + 1 = t^2 + 2t + 2
    D3, _ = minor_gcd_and_res(p3, q3, r3)
    assert D3 == mul(mul(Q3, Q3), Q3) and squarefree(D3) == Q3 and sturm_real_root_count(Q3) == 0
    assert divrem(p3, Q3)[1] == ZERO
    fg3 = fiber_gcd_mod_Q(p3, q3, r3, Q3)
    assert fg3 == [ZERO, ZERO, ONE], fg3  # x^2 (quadruple root x=0 of G=x^4, double root of J=-V'x^2)

    # 5d. Smooth repeated nonreal discriminant zero: f=g=4/25
    p4, q4, r4 = even_dilation(F(4, 25), F(4, 25), U, V)
    E4 = sub(mul(p4, p4), scale(r4, 4))
    disc4 = quartic_disc_pqr(p4, q4, r4)
    assert disc4 == scale(mul(r4, mul(E4, E4)), 16)
    assert deg(E4) == 4 and poly_gcd(E4, diff(E4)) == ONE and poly_gcd(E4, p4) == ONE
    assert sturm_real_root_count(E4) == 0  # all 4 roots of E4 are nonreal!
    D4, _ = minor_gcd_and_res(p4, q4, r4)
    assert D4 == ONE  # ZERO singularities despite E4^2 dividing Disc_x(G)!

    # 5e. Both shapes changing: s=1, w=2+t
    s_form, w_form = ONE, poly(2, 1)
    s2, w2 = mul(s_form, s_form), mul(w_form, w_form)
    S = add(s2, w2)  # 1 + (2+t)^2 = t^2 + 4t + 5
    e4_first = mul(s2, w2)
    diff_sw = sub(s2, w2)
    e4_second = scale(mul(diff_sw, diff_sw), F(1, 4))
    p5 = scale(S, -2)
    q5 = ZERO
    r5 = add(add(e4_first, e4_second), scale(mul(S, S), F(1, 6)))
    assert r5 == scale(mul(S, S), F(5, 12))
    D5, M5 = minor_gcd_and_res(p5, q5, r5)
    assert M5 == scale(quartic_disc_pqr(p5, q5, r5), F(1, 256))
    assert D5 == mul(mul(S, S), S) and squarefree(D5) == S and sturm_real_root_count(S) == 0
    fg5 = fiber_gcd_mod_Q(p5, q5, r5, S)
    assert fg5 == [ZERO, ZERO, ONE], fg5  # x^2 (p=-2S=0 mod S => G=x^4, J=-2S'x^2)

    print("[SUITE 5] No-retained-line examples ALL EXACT MATCH:")
    print(f"  5a (1/16,1/9) irred:   D = {poly_str(D1)}, Sturm real=0, deg(E)=4 simple, fiber gcd = x")
    print(f"  5b (1/16,11/108) c2:   sqfree D = {poly_str(Q2)}, Sturm real=0, fiber gcd = x^2 + 1/16")
    print(f"  5c (1/12,1/12) both:   sqfree D = {poly_str(Q3)}, p=0 mod Q, Sturm real=0, fiber gcd = x^2")
    print(f"  5d (4/25,4/25) smooth: Disc=16*r*E^2 (4 simple nonreal roots of E), D = 1 (0 singularities!)")
    print(f"  5e both shapes change: r = (5/12)S^2, sqfree D = {poly_str(S)}, Sturm real=0, fiber gcd = x^2")

    # ------------------------------------------------------------------
    # SUITE 6: Boundary & hypothesis-necessity counterexamples
    # ------------------------------------------------------------------
    # 6a. Both inputs nonsimple at t=0: (0,0,0,0) boxplus (0,0,1,2) = x^2(x-1)(x-2)
    avg_ns = averaged_quartic_coeffs([0, 0, 0, 0], [0, 0, 1, 2])
    assert avg_ns == poly(0, 0, 2, -3, 1)
    p_ns, q_ns, r_ns = motion_pqr([0, 0, 0, 0], [0, 0, 1, 2], [0, 0, 0, 0], [0, 0, 0, 0])
    D_ns, _ = minor_gcd_and_res(p_ns, q_ns, r_ns)
    assert D_ns == ZERO

    # 6b. Fujie weaker hypothesis: ONE input simple (b=(-2,-1,1,2)), ONE repeated (a=(0,0,1,2))
    p_wk, q_wk, r_wk = motion_pqr([0, 0, 1, 2], [-2, -1, 1, 2], [1, 0, -1, 0], [0, 1, 0, -1])
    disc_wk0 = eval_poly(quartic_disc_pqr(p_wk, q_wk, r_wk), 0)
    D_wk, _ = minor_gcd_and_res(p_wk, q_wk, r_wk)
    assert disc_wk0 > 0 and eval_poly(D_wk, 0) != 0

    # 6c. Non-hyperbolic quartic 1: H = x^4 - 25 Y^2 x^2 + 60 Y Q x - 36 Q^2, Q = Y^2 + T^2
    Q_nh = poly(1, 0, 1)  # 1 + t^2
    p_nh, q_nh, r_nh = poly(-25), scale(Q_nh, 60), scale(mul(Q_nh, Q_nh), -36)
    init_nh = reduce(mul, (poly(-rt, 1) for rt in (-6, 1, 2, 3)), ONE)
    assert init_nh == poly(-36, 60, -25, 0, 1)  # simple real initial roots -6, 1, 2, 3
    # Candidate slopes at t=0 are all 0 (since p'=q'=r'=0 at t=0), and constant x=d gives non-zero t^4 term -36 t^4
    D_nh, _ = minor_gcd_and_res(p_nh, q_nh, r_nh)
    assert D_nh == mul(mul(Q_nh, Q_nh), Q_nh) and squarefree(D_nh) == Q_nh
    assert sturm_real_root_count(Q_nh) == 0
    fg_nh = fiber_gcd_mod_Q(p_nh, q_nh, r_nh, Q_nh)
    assert fg_nh == [ZERO, ONE]  # singular at (0, +-i) with c = -36 < 0 and only 1 root (-6) < 0 at t=0!

    # 6d. Non-hyperbolic quartic 2: x^4 - (1 + (t+2)^2)^2 (c = -1 < 0)
    Q_nh2 = poly(5, 4, 1)  # 1 + (t+2)^2
    D_nh2, _ = minor_gcd_and_res(ZERO, ZERO, scale(mul(Q_nh2, Q_nh2), -1))
    assert squarefree(D_nh2) == Q_nh2 and sturm_real_root_count(Q_nh2) == 0

    print("[SUITE 6] Boundary counterexamples ALL EXACT MATCH:")
    print(f"  6a nonsimple base: x^2(x-1)(x-2) => D = 0")
    print(f"  6b one simple input (Fujie): Disc(0) = {disc_wk0} > 0, D(0) != 0")
    print(f"  6c non-hyperbolic H=x^4-25Y^2x^2+60YQx-36Q^2: initial roots (-6,1,2,3), sqfree D = 1+t^2, c = -36 < 0")
    print(f"  6d non-hyperbolic x^4-(1+(t+2)^2)^2: sqfree D = {poly_str(Q_nh2)}, c = -1 < 0")

    elapsed = time.perf_counter() - t0
    print(f"ALL_VERIFICATIONS_PASS ({elapsed:.3f}s)")


if __name__ == "__main__":
    main()
