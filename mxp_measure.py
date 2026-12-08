"""Messbausteine: Läufe über Raster von Mindestgrün und Festzeitplänen, Abstimmung der Steuerungen, Kennzahlen je Lauf.

Dieselben Funktionen rechnen die eingefrorenen Messreihen (tools/mxp_make_tables.py) und die Live-Rechnung der App.

Kennzahlen: Wartezeit je Fahrzeug (s) = mittlere Gesamtwarteschlange des Netzes (ab dem Einschwingen, alle Strecken, ohne Fahrzeit) ÷ Zufluss (Fz/s), das ist das Little-Gesetz.
„Stabil“ (eigene Operationalisierung dieser Demo): Steigung der Gesamtwarteschlange (Regression ab 2400 s, Horizont 7200 s) höchstens 1 % des Zuflusses.
Abgestimmt wird je Netz und Stufe auf Kalibrier-Seeds, bewertet wird auf anderen Mess-Seeds (nie auf denselben)."""

import numpy as np

from mxp_ctrl import fixed_schedule, offsets_for, stack_plans
from mxp_net import LOST, Net, make_arrivals, make_turn_cum
from mxp_sim import batch_stats, conserved, run_batch

T_H = 7200            # Horizont in s
WARM = 1200           # Einschwingzeit in s
SLOPE_FROM = 2400     # Regression der Warteschlange ab hier
STABIL_SCHWELLE = 0.01   # Steigung ≤ 1 % des Zuflusses
KGRID = (5, 8, 10, 15, 20, 30, 45, 60, 90)             # Mindestgrün g_min in s
CGRID = (32, 40, 60, 80, 110, 150, 200, 260, 320)      # Festzeit-Zyklus C in s
OFFS = ("zero", "diag")
CFGS = tuple((C, o) for C in CGRID for o in OFFS)
NEV = 4               # Mess-Seeds je Netz
NCAL = 4              # Kalibrier-Seeds je Netz


def ids_for(base: int, i: int, nev: int = NEV, ncal: int = NCAL):
    """Seeds des Netzes i: Mess-Seeds base + 1000 i + s, Kalibrier-Seeds base + 500000 + 1000 i + s (getrennt)."""
    ev = [base + 1000 * i + s for s in range(nev)]
    cal = [base + 500000 + 1000 * i + s for s in range(ncal)]
    assert not set(ev) & set(cal)
    return cal, ev


def grid_arrivals(net: Net, ids, levels, T, tag):
    """Ankünfte und Abbiegefolgen für alle Stufen und Seeds eines Stapels: arr [T, nL * NS, E], cum [NS, A, 3, S + 1]."""
    ns, nl = len(ids), len(levels)
    arr = make_arrivals(net, ids, np.repeat(levels, ns), np.tile(np.arange(ns), nl), T, tag=tag)
    cum = make_turn_cum(net, ids, T, tag=tag)
    return arr, cum


def _pack(res, shape, T, warm, slope_from):
    mq, slope = batch_stats(res, T, warm, slope_from)
    return dict(mq=mq.reshape(shape), slope=slope.reshape(shape), blocked=(res["blocked"] / (T / 3600.0)).reshape(shape),
                full=res["full"].reshape(shape), switches=res["switches"].reshape(shape))


def run_ctrl_grid(net, ctrl, arr, cum, ns, nl, Ks, T=T_H, cap=None, lost=LOST, credit_reset=True, warm=WARM, slope_from=SLOPE_FROM):
    """Max-Pressure/Max-Queue (und Verwandte) für alle Mindestgrün-Werte Ks × Stufen × Seeds in einem Stapel. Rückgabe: dict von Feldern [nK, nL, NS]."""
    nk = len(Ks)
    ik, il, ss = (a.ravel() for a in np.meshgrid(np.arange(nk), np.arange(nl), np.arange(ns), indexing="ij"))
    res = run_batch(net, ctrl, ss, il * ns + ss, arr, cum, T, Kv=np.array(Ks)[ik], cap=cap, lost=lost, warm=warm, credit_reset=credit_reset)
    assert conserved(res)
    return _pack(res, (nk, nl, ns), T, warm, slope_from)


def plans_for(net: Net, level, cfgs=CFGS):
    """Abgestimmte Festzeitpläne einer Stufe, einer je (Zyklus, Versatz): Liste von (sched, Cn, off)."""
    plans = []
    for C, o in cfgs:
        sc, Cn, of = fixed_schedule(net, level, C, offsets_for(net, o))
        plans.append((sc, Cn, np.where(np.asarray(o) == "zero", 0, of % Cn)))
    return plans


def run_ft_grid(net, arr, cum, ns, levels, T=T_H, cap=None, cfgs=CFGS, warm=WARM, slope_from=SLOPE_FROM):
    """Festzeitpläne aller (Zyklus, Versatz) × Stufen × Seeds in einem Stapel (der Plan hängt von der Stufe ab: Nachfrage bekannt). Rückgabe [nC, nL, NS]."""
    nc, nl = len(cfgs), len(levels)
    per_level = [plans_for(net, lv, cfgs) for lv in levels]
    ic, il, ss = (a.ravel() for a in np.meshgrid(np.arange(nc), np.arange(nl), np.arange(ns), indexing="ij"))
    scs, Cns, ofs = zip(*[per_level[l][c] for c, l in zip(ic, il)])
    S, Cn, of = stack_plans(net, list(scs), list(Cns), list(ofs))
    res = run_batch(net, "ft", ss, il * ns + ss, arr, cum, T, sched=S, Cn=Cn, off=of, cap=cap, warm=warm)
    assert conserved(res)
    return _pack(res, (nc, nl, ns), T, warm, slope_from)


def run_ft_plans(net, plans, levels_idx, ns, arr, cum, T=T_H, cap=None, warm=WARM, slope_from=SLOPE_FROM):
    """Je Stufe ein eigener Plan (z. B. der abgestimmte oder Websters), alle Seeds: Stapel [nL, NS]. plans[l] = (sched, Cn, off)."""
    nl = len(plans)
    il, ss = (a.ravel() for a in np.meshgrid(np.arange(nl), np.arange(ns), indexing="ij"))
    S, Cn, of = stack_plans(net, [plans[l][0] for l in il], [plans[l][1] for l in il], [plans[l][2] for l in il])
    res = run_batch(net, "ft", ss, np.asarray(levels_idx)[il] * ns + ss, arr, cum, T, sched=S, Cn=Cn, off=of, cap=cap, warm=warm)
    assert conserved(res)
    return _pack(res, (nl, ns), T, warm, slope_from)


def webster_plans(net: Net, levels, gmin=5, Lform=12, cyc=1.0):
    """Websters Plan je Stufe (Mindestgrün gmin, Verlustzeit Lform in der Formel, Zyklus mal cyc). Rückgabe Plan-Liste und mittlere Zykluslänge je Stufe."""
    plans, cycles = [], []
    for a in levels:
        y = net.flow_ratios(a)
        Y = y.sum(axis=1)
        C = np.where(Y < 0.9, (1.5 * Lform + 5) / np.maximum(1 - Y, 1e-9), 150)
        C = np.clip(C, 32, 150) * cyc
        sc, Cn, of = fixed_schedule(net, a, C, np.zeros(net.N, int), gmin=gmin)
        plans.append((sc, Cn, of))
        cycles.append(float(np.mean(Cn)))
    return plans, cycles


def best_index(cal_mean, axis=0):
    """Abstimmung: Index des kleinsten Mittels der Kalibrier-Warteschlange (Gleichstand: der erste). cal_mean [n_Optionen, nL]."""
    return np.argmin(cal_mean, axis=axis)


def wait_s(mq_mean, lam):
    """Wartezeit je Fahrzeug in s: mittlere Gesamtwarteschlange (Fz) ÷ Zufluss (Fz/s)."""
    return mq_mean / lam


def is_stable(slope_per_h, lam):
    """Stabil im Sinn dieser Demo: Steigung der Gesamtwarteschlange höchstens 1 % des Zuflusses (beide je Stunde)."""
    return slope_per_h / (lam * 3600.0) <= STABIL_SCHWELLE


def stability_limit(stable_flags, levels):
    """Stabilitätsgrenze: größte Stufe, bis zu der alle Stufen stabil sind (0,45 = schon die kleinste Stufe instabil)."""
    lim = 0.45
    for lv, ok in zip(levels, stable_flags):
        if ok:
            lim = lv
        else:
            break
    return lim


def mean_se(x):
    """Mittel und Standardfehler des Mittels (ddof = 1); bei weniger als 2 Werten ist der Standardfehler nan."""
    x = np.asarray(x, float)
    if len(x) == 0:
        return float("nan"), float("nan")
    return float(x.mean()), (float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan"))
