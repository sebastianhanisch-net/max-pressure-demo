"""Netz, Steuerregeln und Handbeispiele des Plans (jede Handrechnung ist hier ein Test, gerechnet mit den Modulen der Demo oder als ausgeschriebene Rechnung)."""

import math

import numpy as np
import pytest
from helpers import P_DYADISCH, cum_aus_folgen, kleines_netz

import mxp_ctrl as K
from mxp_net import LOST, NPH, S_SAT, Net, draw_instance, make_arrivals, make_instance, make_turn_cum, np_rng
from mxp_rng import SplitMix64
from mxp_sim import run_batch


def test_nenn_kapazitaet_einer_kreuzung_ist_s_durch_1_komma_6():
    """Handrechnung (p = 0,6; 0,2; 0,2, Einheitszufluss je Rand): kritische Verhältnisse 1,2; 1,2; 0,4; 0,4, Y = 3,2, also Zufluss je Rand S ÷ 1,6 = 0,3125 Fz/s."""
    net = Net(1, (0.6, 0.2, 0.2), None, 5)
    assert net.Y0[0] == pytest.approx(1.0)
    assert net.alpha_star == pytest.approx(1 / 3.2)
    assert net.lam0[net.entry_arcs] == pytest.approx([S_SAT / 1.6] * 4)
    assert net.inflow(1.0) == pytest.approx(4 * S_SAT / 1.6)


def test_kritische_verhaeltnisse_und_websters_zykluszeit_von_hand():
    net = Net(1, P_DYADISCH, None, 5)                  # f je Bewegung: 0,5; 0,25; 0,25; y = (1; 1; 0,5; 0,5) · alpha / 3
    assert net.Y0[0] == pytest.approx(1.0)
    y = net.flow_ratios(0.6)[0]
    assert y == pytest.approx([0.2, 0.2, 0.1, 0.1])
    C, Y = K.webster_cycle(net, 0.6)
    assert Y[0] == pytest.approx(0.6)
    assert C[0] == pytest.approx((1.5 * NPH * LOST + 5) / (1 - 0.6)) == pytest.approx(57.5)        # (1,5 · 12 + 5) ÷ 0,4
    C95, _ = K.webster_cycle(net, 0.95)
    assert C95[0] == 150                                                                           # Y ≥ 0,9: Deckel


def test_handbeispiel_a_websters_plan_einer_kreuzung():
    """Plan 6, Handbeispiel A: y = (0,20; 0,12; 0,06; 0,04), Y = 0,42, C0 = 23 ÷ 0,58, Mindestgrün 5 s bläht den Zyklus auf 43 s, Abfahrten 6, 4, 2, 2."""
    flows ={0: [0.10, 0.03, 0.08, 0.03], 1: [0.06, 0.05], 2: [0.02, 0.03], 3: [0.01, 0.02]}
    y = [max(v) / S_SAT for v in flows.values()]
    assert y == pytest.approx([0.20, 0.12, 0.06, 0.04])
    Y = sum(y)
    assert Y == pytest.approx(0.42) and 1 / Y == pytest.approx(2.380952380952381)
    L = NPH * LOST
    C0 = (1.5 * L + 5) / (1 - Y)
    assert C0 == pytest.approx(23 / 0.58) and 39.65 < C0 < 39.66
    g_ideal = [(C0 - L) * a / Y for a in y]
    assert [round(g, 2) for g in g_ideal] == [13.17, 7.90, 3.95, 2.63]
    g = [max(5, round(x)) for x in g_ideal]
    assert g == [13, 8, 5, 5] and sum(g) + L == 43
    assert [k // 2 for k in g] == [6, 4, 2, 2]


def _abfahrten_je_zyklus(g_gruen, zyklen=20):
    """1 × 1, Phase 0 hat g Sekunden Grün, die übrigen Phasen 0: Wie viele Fahrzeuge fahren je Zyklus ab? Dauerüberlast an allen Zufahrten."""
    net = kleines_netz(1, 3)
    plan = [0] * g_gruen + [-1] * LOST
    sched = np.array([[plan]])
    Cn = np.array([[len(plan)]])
    T = len(plan) * zyklen
    arr = np.zeros((T, 1, net.E), np.int32)
    arr[0, 0, :] = 400                                   # sofort reichlich Fahrzeuge an jedem Rand
    folgen = {a: [0] for a in range(net.A)}              # alle fahren geradeaus
    cum = cum_aus_folgen(net, folgen, 4 * 400 + 10)
    res = run_batch(net, "ft", [0], [0], arr, cum, T, sched=sched, Cn=Cn, off=np.zeros((1, 1), int))
    return res["exited"][0] / zyklen


@pytest.mark.parametrize("g", [1, 2, 3, 5, 8, 13])
def test_in_g_gruensekunden_fahren_g_durch_2_fahrzeuge_je_bewegung_ab(g):
    # Phase 0 = Nord/Süd geradeaus (+ rechts): zwei Zufahrten mit geradeaus-Bewegung, die rechts-Bewegungen sind leer
    assert _abfahrten_je_zyklus(g) == pytest.approx(2 * (g // 2))


def test_websters_formel_gegen_den_plan_mit_l_16():
    assert (1.5 * 4 * 4 + 5) / (1 - 0.42) == pytest.approx(50.0)                    # Plan 6: l = 4 s je Phase, L = 16 s: 29 ÷ 0,58 = 50 s


def test_handbeispiel_b_durchsatz_bei_staendigem_wechsel_ist_g_durch_g_plus_l():
    """Zwei Phasen, beide ständig mit Rückstau, Wechsel nach jedem Mindestgrün: Durchsatz g_min ÷ (g_min + l) der Kapazität (hier an der Simulation, ein Band)."""
    net = kleines_netz(1, 3)
    T = 6000
    arr = np.zeros((T, 1, net.E), np.int32)
    start = {0: 3003, 1: 3000, 2: 3002, 3: 3000}                  # Nord und Süd (Phase 0) 5 Fahrzeuge mehr als Ost und West: nach jedem Grün kippt die Rangfolge, kein Gleichstand
    for e, a in enumerate(net.entry_arcs):
        arr[0, 0, e] = start[int(a)]
    # alle Fahrzeuge fahren geradeaus: nur die Geradeaus-Bewegungen von Phase 0 (Nord/Süd) und Phase 1 (Ost/West) haben Warteschlangen
    cum = cum_aus_folgen(net, {a: [0] for a in range(net.A)}, 4 * 3003 + 10)
    for gm, soll in ((10, 10 / 13), (20, 20 / 23), (30, 30 / 33), (60, 60 / 63)):
        res = run_batch(net, "mq", [0], [0], arr, cum, T, Kv=[gm], warm=0)
        assert res["switches"][0] > 0.9 * T / (gm + LOST)                                  # wirklich ein Wechsel nach jedem Mindestgrün
        durchsatz = res["exited"][0] / T / (2 * S_SAT)         # zwei Phasen wechseln sich ab: ohne Wechselverlust fährt je Sekunde 2 · S ab
        assert durchsatz == pytest.approx(soll, abs=0.02), (gm, durchsatz)


def test_bei_gleichstand_bleibt_die_laufende_phase_und_der_wechselverlust_sinkt():
    """Ohne den Vorsprung von 5 Fahrzeugen herrscht nach jedem Grün Gleichstand: die laufende Phase bleibt, es wird nur alle zwei Grünphasen gewechselt (20 ÷ 23 statt 10 ÷ 13)."""
    net = kleines_netz(1, 3)
    T = 6000
    arr = np.zeros((T, 1, net.E), np.int32)
    arr[0, 0, :] = 3000
    cum = cum_aus_folgen(net, {a: [0] for a in range(net.A)}, 4 * 3000 + 10)
    res = run_batch(net, "mq", [0], [0], arr, cum, T, Kv=[10], warm=0)
    assert res["exited"][0] / T / (2 * S_SAT) == pytest.approx(20 / 23, abs=0.02)


def test_handbeispiel_c_druck_gegen_warteschlange():
    """Plan 6, Handbeispiel C: Warteschlange EW 12, NS 10; Folgestrecke (6, 2, 1) mit Anteilen (0,6; 0,2; 0,2): Druck EW 12 − 4,2 = 7,8 gegen NS 10; MP wählt NS, MQ wählt EW."""
    down = 0.6 * 6 + 0.2 * 2 + 0.2 * 1
    assert down == pytest.approx(4.2) and 12 - down == pytest.approx(7.8) and 10 > 12 - down and 12 > 10
    assert 0.6 * 12 + 0.2 * 5 + 0.2 * 3 == pytest.approx(8.8) and 12 - 8.8 == pytest.approx(3.2)
    assert 12 - (0.6 * 20 + 0.2 * 8 + 0.2 * 6) < 0                                  # sehr volle Abnehmerstrecke: Druck negativ


def test_phase_scores_an_einem_handbeispiel_zwei_kreuzungen():
    """Zwei Kreuzungen in Reihe (1 × 2 gibt es nicht; wir nehmen 2 × 2): Bewegung geradeaus von Knoten 0 (Nordzufahrt) führt in Knoten 2 (Südzufahrt... Norden)."""
    net = kleines_netz(2, 4)
    Q = np.zeros((1, net.A, 3))
    infl = np.zeros((1, net.A))
    a0 = 0 * 4 + 0                                                                   # Knoten 0, Nordzufahrt: geradeaus fährt nach Süden, in Knoten 2 (Zeile 1, Spalte 0) auf die Nordzufahrt
    m_geradeaus = a0 * 3 + 0
    b = int(net.out[m_geradeaus])
    assert b == 2 * 4 + 0
    Q[0, a0, 0] = 12
    Q[0, b, :] = [6, 2, 1]
    sc_mp = K.phase_scores(net, "mp", Q, infl, None)[0, 0]
    sc_mq = K.phase_scores(net, "mq", Q, infl, None)[0, 0]
    # Phase 0 von Knoten 0: Nordzufahrt geradeaus 12; Druck = 12 − (0,5 · 6 + 0,25 · 2 + 0,25 · 1) = 12 − 3,75 = 8,25
    assert sc_mq[0] == 12 and sc_mp[0] == pytest.approx(8.25)
    assert (sc_mq[1:] == 0).all() and (sc_mp[1:] <= 0).all()       # die anderen Phasen haben keine Warteschlange; ihr Druck kann nur durch die volle Folgestrecke fallen
    assert K.choose_phase(sc_mp[None, None, :], np.array([[1]]))[0, 0] == 0


def test_gleichstand_laufende_phase_bleibt_sonst_kleinste_nummer():
    scores = np.array([[[3.0, 3.0, 3.0, 1.0]]])
    assert K.choose_phase(scores, np.array([[2]]))[0, 0] == 2          # laufende Phase gehört zu den Höchsten: bleibt
    assert K.choose_phase(scores, np.array([[3]]))[0, 0] == 0          # laufende Phase ist schlechter: kleinste Nummer unter den Höchsten
    assert K.choose_phase(np.array([[[0.0, 0.0, 0.0, 0.0]]]), np.array([[1]]))[0, 0] == 1


def test_mqb_und_mpn_brauchen_eine_platzgrenze():
    net = kleines_netz(2, 4)
    Q = np.zeros((1, net.A, 3))
    infl = np.zeros((1, net.A))
    for ctrl in ("mqb", "mpn"):
        with pytest.raises(ValueError):
            K.phase_scores(net, ctrl, Q, infl, None)
    with pytest.raises(ValueError):
        K.phase_scores(net, "xyz", Q, infl, 5)


def test_mqb_laesst_bewegungen_in_volle_strecken_aus_und_mpc_begrenzt_auf_null():
    net = kleines_netz(2, 4)
    Q = np.zeros((1, net.A, 3))
    infl = np.zeros((1, net.A))
    a0 = 0
    b = int(net.out[a0 * 3 + 0])
    Q[0, a0, 0] = 5
    Q[0, b, 0] = 4                                                                   # Folgestrecke mit cap = 4 ist voll
    assert K.phase_scores(net, "mq", Q, infl, 4)[0, 0, 0] == 5
    assert K.phase_scores(net, "mqb", Q, infl, 4)[0, 0, 0] == 0                      # voll: nicht mitzählen
    assert K.phase_scores(net, "mqb", Q, infl, 5)[0, 0, 0] == 5                      # nicht voll: zählt
    infl[0, b] = 1
    assert K.phase_scores(net, "mqb", Q, infl, 5)[0, 0, 0] == 0                      # Fahrzeuge auf der Strecke nehmen Platz weg
    Q[0, a0, 0] = 1
    Q[0, b, :] = [8, 0, 0]                                                           # Gewicht 1 − 0,5 · 8 = −3 bei MP; MPc begrenzt auf 0
    assert K.phase_scores(net, "mp", Q, infl, 20)[0, 0, 0] == pytest.approx(-3.0)
    assert K.phase_scores(net, "mpc", Q, infl, 20)[0, 0, 0] == 0.0


def test_gleicher_platz_normierung_ist_reine_skalierung_bei_gleichen_anteilen():
    """Regel aus der Messreihe: teilt man alle Schlangen durch denselben Platz, ändert sich die Entscheidung nicht (nur Skalierung)."""
    net = kleines_netz(2, 4)
    rng = np.random.default_rng(3)
    Q = rng.integers(0, 9, size=(5, net.A, 3)).astype(float)
    infl = np.zeros((5, net.A))
    a = K.phase_scores(net, "mp", Q, infl, None)
    b = K.phase_scores(net, "mp", Q / 7.0, infl, None)
    assert np.argmax(a, axis=2).tolist() == np.argmax(b, axis=2).tolist()


def test_netzgenerator_ist_reproduzierbar_und_hat_gueltige_werte():
    sm1, sm2 = SplitMix64(123), SplitMix64(123)
    inst1 = [make_instance(i, sm1) for i in range(6)]
    inst2 = [make_instance(i, sm2) for i in range(6)]
    for (n1, p1, t1, k1, w1), (n2, p2, t2, k2, w2) in zip(inst1, inst2):
        assert (n1, p1, t1, k1) == (n2, p2, t2, k2) and np.array_equal(w1, w2)
        assert 0.45 <= p1[0] <= 0.8 and sum(p1) == pytest.approx(1.0) and t1 in (10, 12, 16)
        assert (w1 > 0).all()
    assert [x[0] for x in inst1] == [2, 3, 2, 3, 2, 3]
    n, probs, tau, kind, w = draw_instance(SplitMix64(7), 3, "hauptrichtung")
    assert kind == "hauptrichtung" and set(np.round(w, 6)) == {1.0, round(w.max(), 6)} and w.max() >= 2.0


def test_ankuenfte_sind_gepaart_niedrigere_stufe_ist_teilmenge_der_hoeheren():
    net = kleines_netz(2, 4)
    arr = make_arrivals(net, [5], [0.5, 0.9], [0, 0], 600, tag=1)
    assert (arr[:, 0, :] <= arr[:, 1, :]).all() and arr[:, 0, :].sum() < arr[:, 1, :].sum()
    erwartet = net.inflow(0.9) * 600
    assert abs(arr[:, 1, :].sum() - erwartet) < 5 * math.sqrt(erwartet)             # Poisson-Streuung


def test_abbiegefolgen_verteilen_sich_wie_die_anteile():
    net = kleines_netz(2, 4)
    cum = make_turn_cum(net, [3], 4000, tag=1)
    n_alle = cum[0, :, :, -1].sum(axis=1)
    anteile = cum[0, :, :, -1].sum(axis=0) / n_alle.sum()
    assert anteile == pytest.approx(P_DYADISCH, abs=0.03)


def test_np_rng_haengt_nur_von_den_marken_ab():
    assert np_rng(1, 2, 3).random() == np_rng(1, 2, 3).random()
    assert np_rng(1, 2, 3).random() != np_rng(1, 2, 4).random()


def test_festzeitplan_hat_mindestgruen_und_alles_rot():
    net = kleines_netz(2, 4)
    sc, Cn, of = K.fixed_schedule(net, 0.5, 60, [0, 0, 0, 0])
    for nd in range(net.N):
        plan = sc[nd][: Cn[nd]].tolist()
        assert plan.count(-1) == NPH * LOST
        for ph in range(NPH):
            assert plan.count(ph) >= 5
    sc1, Cn1, _ = K.fixed_schedule(net, 0.5, 60, [0, 0, 0, 0], gmin=1)
    assert (Cn1 <= Cn).all()
    assert K.offsets_for(net, "diag").tolist() == [0, 4, 4, 8] and K.offsets_for(net, "zero").tolist() == [0, 0, 0, 0]
