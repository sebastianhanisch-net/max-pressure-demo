"""Jede Zahl der README und der App-Texte, nachgerechnet über dieselben Auswertungsfunktionen wie in der App (`mxp_stats`, `mxp_evaluation`).

Die Messreihen sind eingefroren (`mxp_frozen.json`), die Zahlen hängen deshalb weder von Plattform noch von Bibliotheksversionen ab; `tools/mxp_make_tables.py --check`
und tests/test_frozen.py rechnen eine Stichprobe neu. Mittel ± Standardfehler über Netze; Wartezeit je Fahrzeug in s (mittlere Gesamtwarteschlange ÷ Zufluss)."""

import pytest

import mxp_evaluation as ev
import mxp_stats as S


@pytest.fixture(scope="module")
def daten():
    return S.load_frozen()


@pytest.fixture(scope="module")
def recs(daten):
    return S.netze(daten)


def li(daten, last):
    return S.levels_of(daten).index(last / 100)


def r1(x):
    return round(x, 1)


def r3(x):
    return round(x, 3)


# ---------------------------------------------------------------------------------------------------- Aufbau
def test_aufbau_zahlen(daten):
    assert len(daten["main"]) == 24 and len(daten["verlust"]) == 12 and len(daten["webster"]) == 24 and len(daten["rueckstau"]) == 24
    assert sum(r["n"] == 2 for r in daten["main"]) == 12 and sum(r["n"] == 3 for r in daten["main"]) == 12
    assert [len(S.netze(daten, m)) for m in ("gleichmaessig", "hauptrichtung", "zufaellig")] == [6, 10, 8]
    assert [int(round(x * 100)) for x in S.levels_of(daten)] == [50, 60, 70, 75, 80, 85, 90, 95]
    meta = daten["meta"]
    assert meta["mess_seeds"] == 4 and meta["kalibrier_seeds"] == 4 and meta["horizont_s"] == 7200 and meta["einschwingzeit_s"] == 1200 and meta["regression_ab_s"] == 2400


# ---------------------------------------------------------------------------------------------------- Experiment 1
@pytest.mark.parametrize("last,mean,se,n,besser", [(50, -12.8, 1.1, 24, 24), (60, -14.6, 1.7, 24, 22), (70, -10.3, 3.5, 24, 20), (75, -4.2, 3.8, 24, 18), (80, -4.0, 4.7, 24, 16)])
def test_max_pressure_gegen_abgestimmte_festzeit(daten, recs, last, mean, se, n, besser):
    p = S.paired_wait(recs, "mp_t", "ftt", li(daten, last))
    assert (r1(p["mean"]), r1(p["se"]), p["n"], p["a_besser"]) == (mean, se, n, besser)


def test_vorsprung_nur_bis_70_prozent(daten, recs):
    for last, vorsprung in ((50, True), (60, True), (70, True), (75, False), (80, False), (85, False)):
        p = S.paired_wait(recs, "mp_t", "ftt", li(daten, last))
        assert (p["mean"] < 0 and abs(p["mean"]) > 2 * p["se"]) == vorsprung, last


def test_ueber_70_prozent_nicht_von_null_zu_trennen_und_dann_zu_wenige_netze(daten, recs):
    """README „75 bis 85 % nicht von null zu trennen (Mittel bei etwa −4 s), bei 90 % nur 7 und bei 95 % nur 1 Netz gemeinsam stabil“."""
    for last in (75, 80, 85):
        p = S.paired_wait(recs, "mp_t", "ftt", li(daten, last))
        assert p["entscheidbar"] and -4.3 < p["mean"] < -3.7 and abs(p["mean"]) <= 2 * p["se"], last
    p90, p95 = (S.paired_wait(recs, "mp_t", "ftt", li(daten, x)) for x in (90, 95))
    assert (p90["n"], p95["n"]) == (7, 1) and p95["entscheidbar"] is False
    assert abs(p90["mean"]) <= 2 * p90["se"]


def test_median_verhaeltnis_und_absolute_wartezeiten(daten, recs):
    p50, p60 = (S.paired_wait(recs, "mp_t", "ftt", li(daten, x)) for x in (50, 60))
    assert round(p50["ratio_median"], 2) == 0.74 and round(p60["ratio_median"], 2) == 0.74
    assert (r1(p60["wait_a"]), r1(p60["wait_b"])) == (52.2, 66.8)
    assert (r1(p50["wait_a"]), r1(p50["wait_b"])) == (42.4, 55.1)


@pytest.mark.parametrize("last,mean,se,n,besser", [(50, -15.1, 0.8, 24, 24), (60, -18.6, 1.3, 24, 24), (70, -18.2, 2.2, 24, 23), (80, -19.6, 2.1, 24, 23), (85, -20.7, 3.3, 24, 22)])
def test_max_queue_gegen_abgestimmte_festzeit(daten, recs, last, mean, se, n, besser):
    p = S.paired_wait(recs, "mq_t", "ftt", li(daten, last))
    assert (r1(p["mean"]), r1(p["se"]), p["n"], p["a_besser"]) == (mean, se, n, besser)


@pytest.mark.parametrize("last,mean,se,n,mp_kuerzer", [(50, 2.3, 0.5, 24, 0), (60, 4.0, 1.0, 24, 2), (70, 7.8, 2.0, 24, 1), (75, 13.6, 2.9, 24, 3), (80, 15.6, 3.6, 24, 0),
                                                        (85, 19.1, 3.1, 22, 0), (90, 20.8, 5.1, 10, 0)])
def test_max_pressure_gegen_max_queue(daten, recs, last, mean, se, n, mp_kuerzer):
    p = S.paired_wait(recs, "mp_t", "mq_t", li(daten, last))
    assert (r1(p["mean"]), r1(p["se"]), p["n"], p["a_besser"]) == (mean, se, n, mp_kuerzer)
    assert p["mean"] > 2 * p["se"]                                          # K3 an jeder Stelle mit mindestens 6 Netzen: Max-Queue ist deutlich kürzer


def test_nach_muster_60_und_70_prozent(daten):
    erwartet = {"gleichmaessig": (6, (-4.8, 3.7), (11.2, 8.1)), "hauptrichtung": (10, (-17.4, 1.9), (-17.0, 2.8)), "zufaellig": (8, (-18.6, 1.6), (-18.1, 2.1))}
    for mu, (n, (m60, s60), (m70, s70)) in erwartet.items():
        rr = S.netze(daten, mu)
        assert len(rr) == n
        p60, p70 = (S.paired_wait(rr, "mp_t", "ftt", li(daten, x)) for x in (60, 70))
        assert (r1(p60["mean"]), r1(p60["se"]), r1(p70["mean"]), r1(p70["se"])) == (m60, s60, m70, s70)
    g = S.paired_wait(S.netze(daten, "gleichmaessig"), "mp_t", "ftt", li(daten, 70))
    assert g["mean"] > 0 and abs(g["mean"]) < 2 * g["se"] and g["entscheidbar"] and g["n"] == 6       # kein Vorsprung, Mittel positiv, aber nicht von null zu trennen


def test_stabile_anteile_bei_hoher_last(daten, recs):
    l90, l95, l80 = li(daten, 90), li(daten, 95), li(daten, 80)
    assert [round(S.share_stable(recs, c, l90), 2) for c in ("mp_t", "mq_t", "ftt", "ftw")] == [0.42, 0.75, 0.75, 0.42]
    assert [round(S.share_stable(recs, c, l95), 2) for c in ("mp_t", "mq_t", "ftt")] == [0.04, 0.08, 0.08]
    assert round(S.share_stable(recs, "mp10", l80), 2) == 0.12 and S.paired_wait(recs, "mp_t", "ftt", l95)["n"] == 1 and not S.paired_wait(recs, "mp_t", "ftt", l95)["entscheidbar"]
    assert S.paired_wait(recs, "mp_t", "ftt", l90)["n"] == 7 and S.paired_wait(recs, "mp_t", "mq_t", l90)["n"] == 10


def test_max_pressure_mit_festem_mindestgruen_10(daten, recs):
    p50, p60 = (S.paired_wait(recs, "mp10", "ftt", li(daten, x)) for x in (50, 60))
    assert (r1(p50["mean"]), r1(p50["se"]), r1(p60["mean"]), r1(p60["se"])) == (-9.2, 0.9, -12.6, 1.5)
    assert (r1(S.paired_wait(recs, "mp10", "ftt", li(daten, 70))["mean"])) == -9.9


# ---------------------------------------------------------------------------------------------------- Raster und Wahl
def test_raster_rand_und_gewaehlte_mindestgruen(daten, recs):
    for lv in range(8):
        for c in ("mp", "mq", "ftt"):
            rand = S.raster_rand(recs, c, lv)
            assert rand <= 1 / 24 + 1e-9 or (c == "ftt" and lv == 7 and rand == 3 / 24), (c, lv, rand)       # höchstens 1 von 24 (4 %); Ausnahme Festzeit bei 95 %: 3 von 24 (12 %)
    assert S.gewaehlte_K(recs, "mp", li(daten, 50)) == {8: 24} and S.gewaehlte_K(recs, "mp", li(daten, 60)) == {8: 18, 10: 6}
    assert S.gewaehlte_K(recs, "mp", li(daten, 80)) == {10: 1, 20: 23} and S.gewaehlte_K(recs, "mp", li(daten, 90)) == {20: 4, 30: 20}


# ---------------------------------------------------------------------------------------------------- Experiment 2
def test_stabilitaetsgrenzen(daten, recs):
    erwartet = {"mp10": (0.752, 0.005), "mp_t": (0.869, 0.007), "mq10": (0.762, 0.005), "mq_t": (0.892, 0.006), "ftt": (0.892, 0.006), "ftw": (0.833, 0.021),
                "mp5": (0.504, 0.007), "mp8": (0.713, 0.005), "mp20": (0.846, 0.005), "mp30": (0.875, 0.007), "mp60": (0.904, 0.009)}
    for name, (m, se) in erwartet.items():
        mm, ss, _ = S.limits(recs, name)
        assert (r3(mm), r3(ss)) == (m, se), name
    m, se, c = S.paired_limit(recs, "mp_t", "ftt")
    assert (r3(m), r3(se), c) == (-0.023, 0.009, (3, 9, 12))
    m, se, c = S.paired_limit(recs, "mq_t", "ftt")
    assert (r3(m), r3(se), c) == (0.0, 0.007, (5, 14, 5))
    m, se, c = S.paired_limit(recs, "mp60", "ftt")                   # README: „auf der Höhe der abgestimmten Festzeit (gepaart +0,012 ± 0,011, höher in 10, gleich in 10, niedriger in 4 Netzen)“
    assert (r3(m), r3(se), c) == (0.012, 0.011, (10, 10, 4)) and abs(m) < 2 * se


def test_rechenmarke_und_wechselrate(daten, recs):
    rows = {r["gmin"]: r for r in ev.e2_rows(daten)}
    assert [round(rows[k]["marke"], 3) for k in (10, 20, 30, 60)] == [0.769, 0.870, 0.909, 0.952]
    assert round(rows[5]["marke"], 3) == 0.625 and round(rows[8]["marke"], 3) == 0.727
    assert [r1(rows[k]["wechsel_h"]) for k in (10, 30, 60)] == [267.3, 108.5, 57.1]
    assert rows[10]["grenze"] < rows[10]["marke"] and rows[60]["grenze"] < rows[60]["marke"]                    # unter der Rechenmarke eines Wechsels in jedem Takt


def test_rechenmarke_vergleich_je_netz_bei_10_s(daten, recs):
    """README „3 von 24 Netzen noch auf einer Stufe über der Marke stabil, 2 schon darunter instabil, bei 19 liegt die Marke zwischen zwei Stufen“."""
    _, _, grenzen = S.limits(recs, "mp10")
    assert ev.marke_vergleich(grenzen, S.levels_of(daten), 10 / 13) == (3, 2, 19)
    assert "3 von 24 Netzen sind noch auf einer Stufe über der Marke stabil, 2 schon" in ev.verdict_e2(daten, 10)[1]


# ---------------------------------------------------------------------------------------------------- Experiment 3
def test_wechselverlust_anteile(daten):
    tab = S.verlust_tabelle(daten, "mp")
    erwartet = {"a": [1.0, 1.0, 0.92, 0.42, 0.0], "b": [1.0, 0.08, 0.0, 0.0, 0.0], "c": [0.0] * 5, "d": [0.17, 0.0, 0.0, 0.0, 0.0], "e": [0.17, 0.0, 0.0, 0.0, 0.0],
                "f": [1.0, 1.0, 0.92, 0.42, 0.0]}
    assert daten["verlust"][0]["levels"] == [0.8, 0.9, 0.95, 1.0, 1.05]
    for v, row in erwartet.items():
        assert [round(x, 2) for x in tab[v]] == row, v
    # V: bei 95 % sind a und f um mindestens 0,3 stabiler als c und d: dann begrenzt der Wechselverlust
    assert min(tab["a"][2], tab["f"][2]) - max(tab["c"][2], tab["d"][2]) >= 0.3
    assert tab["a"] == tab["f"] and tab["d"] == tab["e"]
    # README „d = e: der Verfall ändert die Zahl stabiler Netze nicht (die mittlere Steigung ist mit Verfall um 0,003 bis 0,004 höher)“
    for li_ in range(5):
        diff = sum(r["mp"]["e"][li_] - r["mp"]["d"][li_] for r in daten["verlust"]) / len(daten["verlust"])
        assert 0.0025 < diff < 0.0045, li_


# ---------------------------------------------------------------------------------------------------- Webster
def test_webster_ursache(daten):
    w = S.webster_ursache(daten)
    assert (w["n_netze"], w["n_instabil"]) == (24, 5)
    assert w["behoben"] == {"L16": 5, "C125": 5, "NR": 5, "G1": 0, "NR+L16": 5}
    assert w["behoben_alle_stufen"] == {"L16": 4, "C125": 4, "NR": 5, "G1": 0, "NR+L16": 5}
    assert w["statisch"][(True, True)] == 5 and w["statisch"][(True, False)] == 17 and w["statisch"][(False, True)] == 0 and w["statisch"][(False, False)] == 74


# ---------------------------------------------------------------------------------------------------- Experiment 4 (Rückstau)
def rl(daten, last):
    return daten["rueckstau"][0]["levels"].index(last / 100)


@pytest.mark.parametrize("cap,last,mean,se,n,mp_kuerzer", [(None, 70, 8.3, 1.7, 24, 2), (30, 70, 8.3, 1.8, 24, 2), (20, 70, 7.6, 1.8, 18, 1), (12, 60, 4.7, 1.1, 18, 0),
                                                            (None, 50, 2.7, 0.6, 24, 2), (30, 80, 12.8, 2.4, 20, 2)])
def test_rueckstau_max_pressure_minus_max_queue(daten, cap, last, mean, se, n, mp_kuerzer):
    p = S.rueck_paired(daten, cap, rl(daten, last), "mp", "mq")
    assert (r1(p["mean"]), r1(p["se"]), p["n"], p["a_besser"]) == (mean, se, n, mp_kuerzer) and p["urteil"] == "Niederlage"


def test_rueckstau_max_pressure_schlaegt_max_queue_nie(daten):
    """R1: in keiner Zelle mit mindestens 6 gemeinsam stabilen Netzen ein Sieg von Max-Pressure und nirgends ein Stabilitätssieg (nur MP stabil in 3 Netzen mehr als nur MQ)."""
    n_entscheidbar = 0
    for cap in (None, 30, 20, 12):
        for last in (50, 60, 70, 80):
            p = S.rueck_paired(daten, cap, rl(daten, last), "mp", "mq")
            assert p["urteil"] != "Sieg", (cap, last)
            n_entscheidbar += p["n"] >= S.MIN_N
            nur_mp, nur_mq = S.rueck_stabilitaetssieg(daten, cap, rl(daten, last), "mp", "mq")
            assert nur_mp - nur_mq < 3, (cap, last)
    assert n_entscheidbar == 13                                                    # 16 Zellen, 3 davon mit weniger als 6 gemeinsam stabilen Netzen


def test_rueckstau_nicht_entscheidbare_zellen(daten):
    nicht = [(cap, last) for cap in (None, 30, 20, 12) for last in (50, 60, 70, 80) if S.rueck_paired(daten, cap, rl(daten, last), "mp", "mq")["n"] < S.MIN_N]
    assert nicht == [(20, 80), (12, 70), (12, 80)]
    assert [S.rueck_paired(daten, cap, rl(daten, last), "mp", "mq")["n"] for cap, last in nicht] == [2, 1, 0]


def test_rueckstau_stabile_anteile_bei_dauerrueckstau(daten):
    a = {c: round(S.rueck_anteil_stabil(daten, 12, rl(daten, 70), c), 2) for c in ("mp", "mq", "mqb", "ftt")}
    assert a == {"mp": 0.04, "mq": 0.12, "mqb": 0.25, "ftt": 0.25}
    b = {c: round(S.rueck_anteil_stabil(daten, 20, rl(daten, 80), c), 2) for c in ("mp", "mq", "mqb", "ftt")}
    assert b == {"mp": 0.08, "mq": 0.21, "mqb": 0.33, "ftt": 0.38}
    assert S.rueck_anteil_stabil(daten, 12, rl(daten, 80), "mp") == 0.0 and S.rueck_anteil_stabil(daten, 12, rl(daten, 60), "mp") == pytest.approx(19 / 24)


def test_rueckstau_platz_aendert_den_abstand_nicht(daten):
    """R3: gepaarte Änderung des Abstands Max-Pressure minus Max-Queue durch die Platzgrenze bei 70 %: von null nicht zu trennen."""
    for cap, m, se, n in ((30, 0.0, 0.1, 24), (20, 0.3, 0.3, 18)):
        e = S.rueck_platzeffekt(daten, cap, rl(daten, 70), "mp", "mq")
        assert (r1(e["mean"]), r1(e["se"]), e["n"]) == (m, se, n) and abs(e["mean"]) < 2 * e["se"]
    assert S.rueck_platzeffekt(daten, None, 0, "mp", "mq")["n"] == 0


def test_rueckstau_blockierung_bei_platz_20_und_70_prozent(daten):
    """R2 nicht erfüllt: der Druck blockiert nicht nachweisbar mehr als Max-Queue (Richtung ja, Betrag unter 2 Standardfehlern, in weniger als 2/3 der Netze)."""
    l70 = rl(daten, 70)
    m, se, k, n = S.rueck_blockiert_vergleich(daten, 20, l70)
    assert (round(m), round(se), k, n) == (880, 837, 14, 24) and m < 2 * se and k < 2 * n / 3
    assert [round(S.rueck_mittel(daten, 20, l70, c, "blocked")[0]) for c in ("mp", "mq", "mqb", "mpc")] == [3601, 2721, 586, 624]
    assert [round(S.rueck_mittel(daten, 20, l70, c, "full")[0], 3) for c in ("mp", "mq")] == [0.061, 0.046]


def test_rueckstau_nullspalte_bei_platz_12(daten):
    """R4: bei Platz 12 und 70 % wird für jede Steuerung geblockt, und MQB wählt andere Phasenfolgen als MQ (andere Wechselzahl)."""
    l70 = rl(daten, 70)
    for c in ("mp", "mq", "mqb", "mpn"):
        assert S.rueck_mittel(daten, 12, l70, c, "blocked")[0] > 1000, c
    sw = {c: sum(S.rueck_stat(r, 12, c, l70)["sw"] for r in daten["rueckstau"]) / 24 for c in ("mp", "mq", "mqb")}
    assert abs(sw["mqb"] - sw["mq"]) > 50 and (round(sw["mq"]), round(sw["mqb"])) == (123, 234)


def test_rueckstau_blockierschutz_halbiert_die_blockierung(daten):
    for cap, last, mq, mqb, d, se in ((12, 60, 9056, 4614, -0.3, 0.1), (20, 70, 2721, 586, -0.4, 0.2), (30, 80, 1033, 348, -0.8, 0.6)):
        l = rl(daten, last)
        assert (round(S.rueck_mittel(daten, cap, l, "mq", "blocked")[0]), round(S.rueck_mittel(daten, cap, l, "mqb", "blocked")[0])) == (mq, mqb)
        p = S.rueck_paired(daten, cap, l, "mqb", "mq")
        assert (r1(p["mean"]), r1(p["se"])) == (d, se) and abs(p["mean"]) < 1.0               # höchstens eine Sekunde Wartezeit Unterschied
    for cap, last in ((12, 70), (20, 80)):                                                       # Dauerrückstau: Anteil des Blockierten sinkt auf etwa die Hälfte
        l = rl(daten, last)
        quote = S.rueck_mittel(daten, cap, l, "mqb", "blocked")[0] / S.rueck_mittel(daten, cap, l, "mq", "blocked")[0]
        assert 0.4 < quote < 0.6


def test_rueckstau_begrenztes_gewicht_und_normierter_druck(daten):
    l70 = rl(daten, 70)
    p = S.rueck_paired(daten, None, l70, "mpc", "mq")
    assert (r1(p["mean"]), r1(p["se"]), p["n"], p["a_besser"], p["urteil"]) == (-2.1, 0.5, 24, 22, "Sieg")
    p = S.rueck_paired(daten, 20, l70, "mpc", "mq")
    assert (r1(p["mean"]), r1(p["se"]), p["n"], p["a_besser"]) == (-2.0, 0.6, 20, 19)
    p = S.rueck_paired(daten, None, l70, "mpc", "mp")
    assert (r1(p["mean"]), r1(p["se"])) == (-10.4, 1.9)
    p = S.rueck_paired(daten, 30, rl(daten, 50), "mpn", "mq")
    assert (r1(p["mean"]), r1(p["se"]), p["n"]) == (15.8, 2.4, 24)
    p = S.rueck_paired(daten, 30, l70, "mpn", "mq")
    assert (r1(p["mean"]), r1(p["se"]), p["n"]) == (50.8, 9.6, 19)
    assert round(S.rueck_anteil_stabil(daten, 30, l70, "mpn"), 2) == 0.79
