"""Orakel: die numpy-Simulation gegen eine unabhängige Zweitimplementierung in reinem Python (tests/reference_sim.py), Schritt für Schritt.

Die Referenz baut die Geometrie selbst auf (Himmelsrichtungen, Abbiegetabellen), kennt kein numpy und nimmt dieselben Ankünfte und Abbiegefolgen. Verglichen wird
die Gesamtwarteschlange nach JEDEM Schritt, dazu Wechselzahl, Abgänge, Blockierungen und die Erhaltung. Die Abbiegeanteile sind (0,5; 0,25; 0,25): alle Druckwerte
sind exakte Binärbrüche, Gleichstände also echte Gleichstände und kein Rundungsrauschen."""

import numpy as np
import pytest
from helpers import P_DYADISCH, folgen_aus_cum, kleines_netz, zufahrt_von_index
from reference_sim import geometrie, simuliere

from mxp_ctrl import fixed_schedule
from mxp_net import Net, make_arrivals, make_turn_cum
from mxp_sim import batch_stats, conserved, run_batch


def _vergleichslauf(n, tau, level, T, ctrl, K, seed, cap=None, lost=3, w=None, credit_reset=True):
    net = kleines_netz(n, tau, w=w)
    arr = make_arrivals(net, [seed], [level], [0], T, tag=77)
    cum = make_turn_cum(net, [seed], T, tag=77)
    res = run_batch(net, ctrl, [0], [0], arr, cum, T, Kv=[K], cap=cap, lost=lost, credit_reset=credit_reset)
    folgen = folgen_aus_cum(net, cum)
    abbiegen = {zufahrt_von_index(net, a): folgen[a] for a in range(net.A)}
    ref = simuliere(n, P_DYADISCH, tau, arr[:, 0, :].tolist(), abbiegen, T, ctrl, K, lost=lost, cap=cap, credit_reset=credit_reset)
    return net, res, ref


def test_die_geometrie_der_referenz_und_des_netzes_stimmen_ueberein():
    for n in (1, 2, 3):
        net = Net(n, P_DYADISCH, None, 5)
        ziel, rand = geometrie(n)
        for m in range(net.M):
            a, k = divmod(m, 3)
            r, c, seite = zufahrt_von_index(net, a)
            z = ziel[(r, c, seite, k)]
            if z is None:
                assert net.out[m] == -1, (n, m)
            else:
                r2, c2, s2 = z
                assert net.out[m] == (r2 * n + c2) * 4 + "NOSW".index(s2), (n, m)
        assert [zufahrt_von_index(net, a) for a in net.entry_arcs] == rand
        assert len(rand) == 4 * n


@pytest.mark.parametrize("ctrl", ["mp", "mq"])
@pytest.mark.parametrize("n,tau,K,level,seed", [(1, 3, 3, 0.9, 1), (2, 4, 3, 0.9, 2), (2, 5, 5, 1.0, 3), (3, 4, 2, 0.8, 4), (2, 4, 10, 0.7, 5)])
def test_numpy_simulation_gleicht_der_referenz_schritt_fuer_schritt(ctrl, n, tau, K, level, seed):
    net, res, ref = _vergleichslauf(n, tau, level, 360, ctrl, K, seed)
    assert res["qs"][:, 0].tolist() == ref["qs"]                       # Gesamtwarteschlange nach jedem Schritt
    assert res["switches"][0] == ref["wechsel"]
    assert res["exited"][0] == ref["ausgefahren"] and res["entered"][0] == ref["eingefahren"]
    assert res["queued"][0] == ref["schlangen"] and res["inflight"][0] == ref["unterwegs"]
    assert conserved(res)


@pytest.mark.parametrize("ctrl", ["mp", "mq"])
@pytest.mark.parametrize("cap", [3, 6])
def test_mit_platzgrenze_gleicht_die_simulation_der_referenz(ctrl, cap):
    net, res, ref = _vergleichslauf(2, 4, 1.0, 360, ctrl, 3, 6, cap=cap)
    assert res["qs"][:, 0].tolist() == ref["qs"]
    assert res["blocked"][0] == ref["blockiert"] > 0                  # die Grenze wird wirklich erreicht (kein toter Zweig)
    assert conserved(res)


def test_ohne_wechselverlust_und_ohne_verfall_gleicht_die_simulation_der_referenz():
    net, res, ref = _vergleichslauf(2, 4, 0.9, 300, "mp", 1, 7, lost=0, credit_reset=False)
    assert res["qs"][:, 0].tolist() == ref["qs"]
    assert res["switches"][0] == ref["wechsel"] > 0


def test_festzeitplan_gleicht_der_referenz():
    n, tau, T = 2, 4, 400
    net = kleines_netz(n, tau)
    arr = make_arrivals(net, [9], [0.8], [0], T, tag=77)
    cum = make_turn_cum(net, [9], T, tag=77)
    sc, Cn, of = fixed_schedule(net, 0.8, 40, np.array([0, 3, 7, 11]))
    res = run_batch(net, "ft", [0], [0], arr, cum, T, sched=sc[None], Cn=Cn[None], off=of[None])
    folgen = folgen_aus_cum(net, cum)
    abbiegen = {zufahrt_von_index(net, a): folgen[a] for a in range(net.A)}
    plan = {divmod(nd, n): (sc[nd][: Cn[nd]].tolist(), int(of[nd])) for nd in range(net.N)}
    ref = simuliere(n, P_DYADISCH, tau, arr[:, 0, :].tolist(), abbiegen, T, "ft", 1, plan=plan)
    assert res["qs"][:, 0].tolist() == ref["qs"]
    assert res["exited"][0] == ref["ausgefahren"] > 0


def test_der_druck_wird_wirklich_benutzt_max_pressure_weicht_von_max_queue_ab():
    """Zweig-Test: dieselben Ankünfte, aber andere Phasenfolge (sonst liefe der Abnehmerterm nie)."""
    abweichend = 0
    for seed in range(1, 7):
        net = kleines_netz(2, 4)
        arr = make_arrivals(net, [seed], [0.9], [0], 400, tag=77)
        cum = make_turn_cum(net, [seed], 400, tag=77)
        a = run_batch(net, "mp", [0], [0], arr, cum, 400, Kv=[3])
        b = run_batch(net, "mq", [0], [0], arr, cum, 400, Kv=[3])
        abweichend += not np.array_equal(a["qs"], b["qs"])
    assert abweichend >= 5


def test_batch_stats_steigung_und_mittel_an_einer_bekannten_reihe():
    res = dict(qs=np.arange(100, dtype=float).reshape(100, 1) * 2.0 + 5.0)
    mq, slope = batch_stats(res, 100, 20, 50)
    assert mq[0] == pytest.approx((2.0 * np.arange(20, 100) + 5.0).mean())
    assert slope[0] == pytest.approx(2.0 * 3600.0)                    # Steigung 2 Fz je Schritt = 7200 Fz/h
