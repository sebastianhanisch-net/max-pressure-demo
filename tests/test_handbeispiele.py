"""Handbeispiele des Plans (Abschnitte A bis F), als reine Rechnungen mit der Standardbibliothek nachgerechnet.

Sie sind unabhängig vom Simulationskern: derselbe Gutschriftszähler (in jeder Grünsekunde +0,5, bei Rot zurück auf 0, es fährt ab, was ganzzahlig in der Gutschrift steckt)
wird hier noch einmal von Hand geschrieben. Ihre Zahlen (39,65 s, 43 s, 10 ÷ 13, 7,8 gegen 10, 3 gegen 17) kommen in README und App vor und stehen deshalb auch in tests/test_claims.py."""

import math

S = 0.5
LOST = 3


def approx(a, b, tol=1e-9):
    return abs(a - b) <= tol


def served_in_green(gsec):
    credit, tot = 0.0, 0
    for _ in range(gsec):
        credit = min(credit + S, 1.5)
        k = math.floor(credit + 1e-9)
        credit -= k
        tot += k
    return tot


# ---------------------------------------------------------------- A. Eine Kreuzung: Auslastung, Nenn-Kapazität, Webster-Plan
FLOWS = {0: [0.10, 0.03, 0.08, 0.03], 1: [0.06, 0.05], 2: [0.02, 0.03], 3: [0.01, 0.02]}


def test_a_auslastung_und_nennkapazitaet():
    y = [max(v) / S for v in FLOWS.values()]
    assert all(approx(a, b) for a, b in zip(y, [0.20, 0.12, 0.06, 0.04]))
    Y = sum(y)
    assert approx(Y, 0.42) and approx(1.0 / Y, 2.380952380952381)


def test_a_websters_plan_und_mindestgruen():
    y = [max(v) / S for v in FLOWS.values()]
    Y = sum(y)
    L = 4 * LOST
    assert L == 12
    C0 = (1.5 * L + 5) / (1 - Y)
    assert approx(C0, 23 / 0.58) and 39.65 < C0 < 39.66
    assert (C0 - L) / C0 > Y
    g_ideal = [(C0 - L) * a / Y for a in y]
    assert approx(sum(g_ideal), C0 - L)
    assert [round(g, 2) for g in g_ideal] == [13.17, 7.90, 3.95, 2.63]
    g = [max(5, round(x)) for x in g_ideal]
    assert g == [13, 8, 5, 5]
    C_act = sum(g) + L
    assert C_act == 43 and C_act > C0
    assert all(served_in_green(k) == k // 2 for k in range(40))
    assert [served_in_green(k) for k in g] == [6, 4, 2, 2]
    cap_rate = [served_in_green(k) / C_act for k in g]
    load = [max(v) for v in FLOWS.values()]
    assert all(c > x for c, x in zip(cap_rate, load))
    assert approx(cap_rate[0], 6 / 43) and approx(load[0], 0.10)
    assert 1.39 < min(c / x for c, x in zip(cap_rate, load)) < 1.40


def test_a_webster_bei_hoher_auslastung_und_zu_kurzes_gruen():
    assert approx((1.5 * 12 + 5) / (1 - 0.9), 230.0)
    assert served_in_green(3) == 1 and 1 / 40 < 0.10


# ---------------------------------------------------------------- B. Mindestgrün und Wechselverlust
def saturated_throughput(g_min, lost, T, reset=True):
    t, served, ph = 0, 0, 0
    credit = [0.0, 0.0]
    while t + g_min <= T:
        if reset:
            credit[ph] = 0.0
        for _ in range(g_min):
            credit[ph] = min(credit[ph] + S, 1.5)
            k = math.floor(credit[ph] + 1e-9)
            credit[ph] -= k
            served += k
        t += g_min + lost
        ph = 1 - ph
    return served / T


def test_b_durchsatz_ist_g_durch_g_plus_l():
    for g_min, soll in ((10, 10 / 13), (20, 20 / 23), (30, 30 / 33), (60, 60 / 63)):
        T = (g_min + LOST) * 40
        assert approx(saturated_throughput(g_min, LOST, T) / S, soll)
    assert approx(10 / 13, 0.76923076923) and approx(20 / 23, 0.8695652174)


def test_b_mindestgruen_1_und_2_und_ohne_verlust():
    assert saturated_throughput(1, 3, 160) == 0
    assert approx(saturated_throughput(2, 3, 200) / S, 0.4)
    assert approx(saturated_throughput(1, 0, 400, reset=False) / S, 1.0)
    assert approx(saturated_throughput(1, 0, 400, reset=True) / S, 0.0)
    assert approx(saturated_throughput(1, 3, 160, reset=False) / S, 0.25)
    assert approx(saturated_throughput(10, 3, 130, reset=False), saturated_throughput(10, 3, 130, reset=True))
    assert 0.5 * 3600 == 1800
    assert approx((1.5 * 16 + 5) / (1 - 0.42), 50.0)


def mini_mp(lams, g_min, lost, T, cap_rate=S, reset=True):
    q = [0, 0]
    acc = [0.0, 0.0]
    cur, red, green = 0, 0, 0
    credit = [0.0, 0.0]
    qmax = 0
    for _ in range(T):
        for i in range(2):
            acc[i] += lams[i]
            while acc[i] >= 1.0 - 1e-12:
                acc[i] -= 1.0
                q[i] += 1
        if red == 0 and green == 0:
            new = cur if q[cur] >= q[1 - cur] else 1 - cur
            if new != cur:
                cur, red = new, lost
            green = g_min
        active = red == 0
        for i in range(2):
            if active and i == cur:
                credit[i] = min(credit[i] + cap_rate, 1.5)
                k = min(math.floor(credit[i] + 1e-9), q[i])
                credit[i] -= k
                q[i] -= k
            else:
                credit[i] = 0.0 if reset else min(credit[i], 1.5)
        if active:
            green -= 1
        else:
            red -= 1
        qmax = max(qmax, sum(q))
    return qmax, sum(q)


def test_b_zwei_phasen_stabil_oder_nicht():
    qm, ql = mini_mp([0.2, 0.2], g_min=10, lost=3, T=26000)
    assert ql > 250
    assert 0.85 * (0.4 - 0.5 * 10 / 13) * 26000 < ql < 1.15 * (0.4 - 0.5 * 10 / 13) * 26000
    assert mini_mp([0.175, 0.175], g_min=10, lost=3, T=26000)[0] < 40
    assert mini_mp([0.2, 0.2], g_min=30, lost=3, T=26000)[0] < 80
    assert mini_mp([0.225, 0.225], g_min=1, lost=0, T=20000, reset=False)[0] < 40
    ql = mini_mp([0.26, 0.26], g_min=1, lost=0, T=20000, reset=False)[1]
    assert approx(ql / 20000, 0.02, 0.003)


# ---------------------------------------------------------------- C. Druck gegen Warteschlange
def test_c_druck_gegen_warteschlange():
    q_ew, q_ns = 12, 10
    down = 0.6 * 6 + 0.2 * 2 + 0.2 * 1
    assert approx(down, 4.2)
    p_ew, p_ns = q_ew - down, q_ns
    assert approx(p_ew, 7.8) and approx(p_ns, 10.0)
    assert p_ns > p_ew and q_ew > q_ns
    down_half = 0.6 * 12 + 0.2 * 5 + 0.2 * 3
    assert approx(down_half, 8.8) and approx(q_ew - down_half, 3.2)
    down_full = 0.6 * 20 + 0.2 * 8 + 0.2 * 6
    assert approx(down_full, 14.8) and q_ew - down_full < 0


# ---------------------------------------------------------------- D. Platzgrenze
def spillback(cap, T, arrivals_per_step=1):
    on_arc, waiting = 0, 0
    for _ in range(T):
        waiting += arrivals_per_step
        free = cap - on_arc
        go = min(waiting, max(free, 0), 1)
        on_arc += go
        waiting -= go
    return on_arc, waiting


def test_d_platzgrenze():
    assert spillback(3, 20) == (3, 17)
    assert spillback(10 ** 6, 20) == (20, 0)
    free = 5 - 1 - 3
    assert free == 1 and min(2, free) == 1


# ---------------------------------------------------------------- E. Little
def test_e_little_in_summenform():
    q, credit, qs, t_dep = 3, 0.0, [], []
    for t in range(8):
        credit = min(credit + S, 1.5)
        k = min(math.floor(credit + 1e-9), q)
        credit -= k
        q -= k
        t_dep += [t] * k
        qs.append(q)
    assert t_dep == [1, 3, 5]
    assert qs[:6] == [3, 2, 2, 1, 1, 0]
    assert sum(qs) == sum(t_dep) == 9 and sum(qs) / 3 == 3.0


# ---------------------------------------------------------------- F. Statistik
def test_f_standardfehler_und_stabilitaetsgrenze():
    d = [-9.0, -11.0, -10.0, -14.0]
    mean = sum(d) / 4
    sd = math.sqrt(sum((x - mean) ** 2 for x in d) / 3)
    se = sd / 2
    assert approx(mean, -11.0) and approx(sd, math.sqrt(14 / 3)) and 1.07 < se < 1.09 and sum(x < 0 for x in d) == 4

    import mxp_measure as M
    levels = [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9]
    assert M.stability_limit([True, True, True, False, True, False, False], levels) == 0.7
    assert M.stability_limit([False] * 7, levels) == 0.45
    assert M.stability_limit([True] * 7, levels) == 0.9
    m, se2 = M.mean_se(d)
    assert approx(m, -11.0) and approx(se2, se)
