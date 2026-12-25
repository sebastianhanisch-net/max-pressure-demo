"""Verdikte an von Hand gesetzten Daten (DEMO-PLAYBOOK §12): jede Zahl im Text, jede Schwelle und jeder Zweig stehen hier.

Ein Verdikt ist eine reine Funktion (Art, Text); sie bekommt hier synthetische „eingefrorene“ Daten mit Zufluss 1 Fz/s (Wartezeit in s = mittlere Warteschlange in Fz)."""

import numpy as np
import pytest

import mxp_evaluation as ev
import mxp_stats as S
from mxp_measure import KGRID

LEVELS = [0.5, 0.6, 0.7]                # Stufe 0,6 steht im Test an Index 1; 0,7 wird für die Wechselrate gebraucht
STABIL, INSTABIL = 0.0, 100.0          # Steigung in Fz/h bei Zufluss 1 Fz/s: Schwelle ist 0,01 · 3600 = 36 Fz/h


def _pad(x):
    """Zwei Werte (Stufe 0,5 und 0,6) → drei: Stufe 0,7 wie 0,6."""
    x = list(x)
    return x + [x[-1]] * (len(LEVELS) - len(x))


def _main_rec(kind, waits, stable=(True, True), n=2):
    """waits: {Steuerung: (Wartezeit Stufe 0,5; Wartezeit Stufe 0,6)}; stable: {Steuerung: (stabil, stabil)} oder ein Paar für alle."""
    rec = dict(kind=kind, n=n, levels=LEVELS, lam=[1.0] * 3, K=list(KGRID))

    def sl(name):
        flags = stable[name] if isinstance(stable, dict) else stable
        return [STABIL if f else INSTABIL for f in _pad(flags)]

    for c in ("mp", "mq"):
        w = _pad(waits[c])
        rec[c] = dict(mq=[list(w) for _ in KGRID], slope=[sl(c) for _ in KGRID], choice=[10] * 3, sw=[[40.0, 50.0, 60.0] for _ in KGRID])
    for c in ("ftt", "ftw"):
        rec[c] = dict(mq=_pad(waits[c]), slope=sl(c), choice=[(60, "zero")] * 3)
    return rec


def _daten(recs):
    return dict(main=recs)


def _waits(mp, mq, ftt, ftw=(99.0, 99.0)):
    return dict(mp=mp, mq=mq, ftt=ftt, ftw=ftw)


S1 = ev.Settings(last=60, muster="alle")


def test_e1_nicht_entscheidbar_bei_weniger_als_sechs_gemeinsam_stabilen_netzen():
    recs = [_main_rec("zufaellig", _waits((10, 20), (11, 22), (15, 30))) for _ in range(5)]
    kind, text = ev.verdict_e1(_daten(recs), S1)
    assert kind == "warning" and "nur in 5 Netzen gemeinsam stabil" in text and "weniger als 6" in text and "nicht entscheidbar" in text and "kein Gleichstand" in text
    recs.append(_main_rec("zufaellig", _waits((10, 20), (11, 22), (15, 30)), stable={"mp": (True, False), "mq": (True, True), "ftt": (True, True), "ftw": (True, True)}))
    assert ev.verdict_e1(_daten(recs), S1)[0] == "warning"         # sechs Netze, aber in einem ist Max-Pressure instabil: gemeinsam stabil bleiben 5


def test_e1_sieg_nennt_mittel_standardfehler_und_zaehler():
    recs = [_main_rec("zufaellig", _waits((10, 20 - i), (11, 22), (15, 30 + i))) for i in range(8)]       # Differenz −10 − 2i·… streut leicht
    kind, text = ev.verdict_e1(_daten(recs), S1)
    d = [(20 - i) - (30 + i) for i in range(8)]
    m, se = float(np.mean(d)), float(np.std(d, ddof=1) / np.sqrt(8))
    assert kind == "success"
    assert f"im Mittel {ev.de(-m)} ± {ev.de(se)} s kürzer" in text and "kürzer in 8 von 8 Netzen" in text and "alle Netze, 8 Netze" in text
    assert "Max-Queue" in text and "gegen die Festzeit (n = 8)" in text


def test_e1_kein_unterschied_innerhalb_von_zwei_standardfehlern():
    recs = [_main_rec("zufaellig", _waits((10, 30 + (-1) ** i), (11, 22), (15, 30))) for i in range(8)]   # Differenz ±1 um 0
    kind, text = ev.verdict_e1(_daten(recs), S1)
    assert kind == "info" and "von null nicht zu trennen" in text and "kein Unterschied" not in text and "innerhalb von 2 Standardfehlern" in text


def test_e1_max_pressure_laenger_ist_eine_warnung():
    recs = [_main_rec("zufaellig", _waits((10, 40 + i), (11, 22), (15, 30))) for i in range(8)]
    kind, text = ev.verdict_e1(_daten(recs), S1)
    assert kind == "warning" and "länger als mit der abgestimmten Festzeit" in text and "länger in 8 von 8 Netzen" in text


def test_e1_grenze_zwei_standardfehler_ist_nicht_mehr_unterschied():
    d = [-1.0, -1.0, -1.0, -1.0, -1.0, 1.0, -1.0, -1.0]                    # Mittel −0,5; Betrag des Mittels gegen 2 SE
    recs = [_main_rec("zufaellig", _waits((10, 30 + x), (11, 22), (15, 30))) for x in d]
    m, se = float(np.mean(d)), float(np.std(d, ddof=1) / np.sqrt(len(d)))
    kind, _ = ev.verdict_e1(_daten(recs), S1)
    assert (kind == "info") == (abs(m) <= 2 * se)


def test_e1_filtert_nach_muster_und_nennt_es():
    recs = [_main_rec("gleichmaessig", _waits((10, 20 - i), (11, 22), (15, 30))) for i in range(6)] + \
           [_main_rec("zufaellig", _waits((10, 90), (11, 22), (15, 30))) for i in range(6)]
    kind, text = ev.verdict_e1(_daten(recs), ev.Settings(last=60, muster="gleichmaessig"))
    assert kind == "success" and "6 Netze" in text and "gleichmäßig" in text.lower()          # nur die sechs gleichmäßigen Netze, nicht die zufälligen mit 90 s


def test_e1_zeilen_mittelwerte_nur_ueber_stabile_netze_und_anzahl():
    recs = [_main_rec("zufaellig", _waits((10, 20), (11, 22), (15, 30))) for _ in range(3)]
    recs.append(_main_rec("zufaellig", _waits((10, 1000), (11, 22), (15, 30)), stable={"mp": (True, False), "mq": (True, True), "ftt": (True, True), "ftw": (True, True)}))
    rows = ev.e1_rows(_daten(recs), "alle")
    assert [r["last"] for r in rows] == [50, 60, 70]
    assert rows[1]["mp_t"] == pytest.approx(20.0) and rows[1]["mp_t_n"] == 3 and rows[1]["mq_t_n"] == 4 and rows[0]["mp_t_n"] == 4


def test_e2_nennt_stufen_grenze_und_rechenmarke():
    recs = [_main_rec("zufaellig", _waits((10, 20), (11, 22), (15, 30))) for _ in range(4)]
    kind, text = ev.verdict_e2(_daten(recs), 10)
    assert kind == "info" and "g_min = 10 s" in text and "bei 0,700 ± 0,000" in text                   # alle drei Stufen stabil: Grenze = 0,7
    assert "50, 60, 70 % der Nenn-Kapazität" in text and "0,769" in text                                     # 10 ÷ 13
    assert "0 von 8 Netzen" not in text and "noch auf einer Stufe über der Marke stabil" in text
    recs2 = [_main_rec("zufaellig", _waits((10, 20), (11, 22), (15, 30)), stable=(False, False)) for _ in range(4)]
    text2 = ev.verdict_e2(_daten(recs2), 10)[1]
    assert "bei 0,450 ± 0,000" in text2


def test_marke_vergleich_zaehlt_ueber_unter_und_nicht_entscheidbar():
    stufen = [0.5, 0.6, 0.7, 0.75, 0.8]
    # Marke 0,769: 0,8 liegt darüber; bei 0,45 und 0,7 ist die nächste Stufe (0,5 bzw. 0,75) instabil und kleiner; bei 0,75 liegt die Marke dazwischen.
    assert ev.marke_vergleich([0.8, 0.45, 0.7, 0.75, 0.75], stufen, 10 / 13) == (1, 2, 2)
    # Marke über der höchsten Stufe: nicht entscheidbar
    assert ev.marke_vergleich([0.8], stufen, 0.9) == (0, 0, 1)


def test_e2_zeilen_haben_die_rechenmarke_k_durch_k_plus_l():
    recs = [_main_rec("zufaellig", _waits((10, 20), (11, 22), (15, 30))) for _ in range(3)]
    rows = ev.e2_rows(_daten(recs))
    assert [r["gmin"] for r in rows] == list(KGRID)
    assert rows[2]["marke"] == pytest.approx(10 / 13) and rows[0]["marke"] == pytest.approx(5 / 8) and rows[2]["wechsel_h"] == pytest.approx(60.0)   # Stufe 0,7


def _verlust(werte, n=4):
    """Netze der Wechselverlust-Messreihe: Anteil stabil je Zelle über `werte` (Steigung ÷ Zufluss je Stufe, a bis f)."""
    return [dict(levels=[0.8, 0.9], varianten=list("abcdef"), mp={v: werte[v] for v in "abcdef"}) for _ in range(n)]


def test_e3_nennt_zelle_parameter_und_anteile():
    daten = dict(verlust=_verlust({v: [0.0, 0.5] for v in "abcdef"}))
    daten["verlust"][0]["mp"]["e"] = [0.0, 0.0]
    daten["verlust"][1]["mp"]["e"] = [0.5, 0.0]
    kind, text = ev.verdict_e3(daten, "e")
    assert kind == "info" and "Zelle e (g_min = 10 s, Wechselverlust l = 3 s, mit Verfall der Gutschrift)" in text
    assert "80 %: 0,75, 90 %: 0,50" in text and "4 Netze" in text
    assert "Zelle f (g_min = 10 s, Wechselverlust l = 0 s" in ev.verdict_e3(daten, "f")[1]
    assert "ohne Verfall" in ev.verdict_e3(daten, "a")[1]


def _rueck_rec(wait_mp, wait_mq, stable_mp=True, stable_mq=True, cap="20"):
    def d(w, st):
        return dict(mq=[w], slope=[0.0 if st else 100.0], blocked=[5.0], full=[0.1], sw=[30.0])

    caps = {"None": {"mp": d(wait_mp, stable_mp), "mq": d(wait_mq, stable_mq), "mqb": d(wait_mq, True), "ftt": d(30.0, True)},
            "20": {"mp": d(wait_mp, stable_mp), "mq": d(wait_mq, stable_mq), "mqb": d(wait_mq, True), "ftt": d(30.0, True)}}
    return dict(levels=[0.7], lam=[1.0], caps=caps)


def test_e4_nicht_entscheidbar_unter_sechs_netzen_und_zweige():
    daten = dict(rueckstau=[_rueck_rec(10.0, 12.0) for _ in range(5)])
    kind, text = ev.verdict_e4(daten, "20", 70)
    assert kind == "warning" and "nur 5 von 5 Netzen" in text and "nicht entscheidbar" in text and "Anteil stabil: Max-Pressure 1,00" in text
    daten = dict(rueckstau=[_rueck_rec(10.0 + 0.1 * i, 12.0) for i in range(8)])
    kind, text = ev.verdict_e4(daten, "20", 70)
    assert kind == "info" and "n = 8 gemeinsam stabile Netze" in text and "Max-Pressure kürzer in 8" in text and "Max-Pressure wartet kürzer" in text
    assert "höchstens 20 Fahrzeugen je innerer Strecke" in text and "ohne Platzgrenze" in text
    daten = dict(rueckstau=[_rueck_rec(13.0 + 0.1 * i, 12.0) for i in range(8)])
    assert "Max-Pressure wartet länger" in ev.verdict_e4(daten, "20", 70)[1]
    daten = dict(rueckstau=[_rueck_rec(12.0 + (-1) ** i, 12.0) for i in range(8)])
    assert "kein Unterschied" in ev.verdict_e4(daten, "20", 70)[1]


def test_rueck_paired_sieg_regel_zwei_drittel():
    # 8 Netze, Differenz −2 in 5 (62,5 %: unter 2/3), +0,1 in 3 → kein Sieg trotz negativem Mittel mit großem Betrag
    waits = [10.0] * 5 + [12.1] * 3
    daten = dict(rueckstau=[_rueck_rec(w, 12.0) for w in waits])
    r = S.rueck_paired(daten, 20, 0, "mp", "mq")
    assert r["n"] == 8 and r["a_besser"] == 5 and r["urteil"] == "kein Unterschied"
    daten = dict(rueckstau=[_rueck_rec(w, 12.0) for w in [10.0 + 0.1 * i for i in range(6)] + [12.1, 12.1]])        # 6 von 8 ≥ 2/3
    assert S.rueck_paired(daten, 20, 0, "mp", "mq")["urteil"] == "Sieg"
    daten = dict(rueckstau=[_rueck_rec(w, 12.0, stable_mp=(i < 5)) for i, w in enumerate([10.0] * 8)])
    assert S.rueck_paired(daten, 20, 0, "mp", "mq")["urteil"] == "nicht entscheidbar"


def _live(wait_mp, wait_ft, st_mp=True, st_ft=True):
    return dict(mp_t=dict(wait=np.array(wait_mp, float), stable=st_mp), ftt=dict(wait=np.array(wait_ft, float), stable=st_ft))


def test_live_verdikt_zweige_und_zahlen():
    kind, text = ev.verdict_live(_live([10, 11, 12, 13], [20, 22, 21, 23]), 0.6)
    assert kind == "success" and "bei 60 % wartet ein Fahrzeug mit Max-Pressure kürzer" in text and "−10," in text and "4 gepaarte Mess-Seeds" in text
    kind, text = ev.verdict_live(_live([30, 31, 32, 33], [20, 22, 21, 23]), 0.6)
    assert kind == "warning" and "länger" in text
    kind, text = ev.verdict_live(_live([20, 22, 21, 23], [20.5, 21.5, 21.5, 22.5]), 0.6)
    assert kind == "info" and "von null nicht zu trennen" in text and "kein Unterschied" not in text and "belegt keine Rangfolge" in text
    kind, text = ev.verdict_live(_live([10, 11, 12, 13], [20, 22, 21, 23], st_mp=False), 0.9)
    assert kind == "warning" and "bei 90 % ist Max-Pressure nicht stabil" in text and "nicht entscheidbar" in text
    kind, text = ev.verdict_live(_live([10, 11, 12, 13], [20, 22, 21, 23], st_mp=False, st_ft=False), 0.9)
    assert "Max-Pressure und die abgestimmte Festzeit nicht stabil" in text


def test_zahlenformat_deutsch():
    assert ev.de(3.14159, 2) == "3,14" and ev.de(-2.5) == "−2,5" and ev.de(2.5, 1, signed=True) == "+2,5" and ev.de(-2.5, 1, signed=True) == "−2,5"
    assert ev.pm(-1.234, 0.456) == "−1,2 ± 0,5"
    assert ev.cap_value("unbegrenzt") is None and ev.cap_value("20") == 20
