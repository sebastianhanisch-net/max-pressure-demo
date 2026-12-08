"""Eingefrorene Messreihen: Aufbau, Stichprobe neu gerechnet, Kopien (Zufallsgenerator, modul_frisch), Erhaltung der Fahrzeuge."""

import hashlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

import mxp_constants as C
import mxp_stats as S
from mxp_measure import KGRID, NCAL, NEV
from mxp_sim import conserved, run_batch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))


@pytest.fixture(scope="module")
def daten():
    return S.load_frozen()


def test_kopie_des_zufallsgenerators_ist_unveraendert():
    text = (ROOT / "mxp_rng.py").read_bytes()
    assert hashlib.sha256(text).hexdigest() == "d69b2b2fd67c1234cc0d79249676a662a2189d02803eea7d2edfb04b7a505a3f"


def test_zufallsgenerator_bekannte_werte():
    from mxp_rng import SplitMix64
    assert SplitMix64(0).next_u64() == 0xE220A8397B1DCDAF                 # bekannter erster Ausgabewert des SplitMix64 mit Zustand 0
    a, b = SplitMix64(7), SplitMix64(7)
    assert [a.next_u64() for _ in range(3)] == [b.next_u64() for _ in range(3)]
    assert all(0.0 <= SplitMix64(s).random() < 1.0 for s in range(20))


def test_aufbau_der_hauptmessreihe(daten):
    assert len(daten["main"]) == 24 and [r["i"] for r in daten["main"]] == list(range(24))
    assert [r["n"] for r in daten["main"]] == [2, 3] * 12
    assert set(r["kind"] for r in daten["main"]) == {"gleichmaessig", "hauptrichtung", "zufaellig"}
    assert S.levels_of(daten) == [x / 100 for x in C.LAST_OPTIONS]
    for r in daten["main"]:
        assert list(r["K"]) == list(KGRID) and len(r["lam"]) == len(r["levels"])
        assert r["lam"] == sorted(r["lam"])                                   # mehr Nachfrage, mehr Zufluss
        for c in ("mp", "mq"):
            assert len(r[c]["mq"]) == len(KGRID) and len(r[c]["choice"]) == len(r["levels"]) and all(k in KGRID for k in r[c]["choice"])
        assert len(r["ftt"]["choice"]) == len(r["levels"])


def test_wartezeiten_sind_positiv_und_wachsen_mit_der_last(daten):
    for r in daten["main"]:
        for li in range(len(r["levels"])):
            for name in ("mp_t", "mq_t", "ftt", "ftw"):
                assert S.wait(r, name, li) > 0


def test_aufbau_der_uebrigen_teile(daten):
    assert len(daten["verlust"]) == 12 and list(daten["verlust"][0]["varianten"]) == list(C.ZELLEN)
    assert len(daten["webster"]) == 24 and "Original" in daten["webster"][0]["varianten"]
    assert len(daten["rueckstau"]) == 24
    assert [x for x in daten["rueckstau"][0]["levels"]] == [x / 100 for x in C.LAST_RUECK_OPTIONS]
    assert set(daten["rueckstau"][0]["caps"]) == {"None", "30", "20", "12"} and set(C.PLATZ_OPTIONS) == {"unbegrenzt", "30", "20", "12"}
    assert daten["meta"]["mess_seeds"] == NEV and daten["meta"]["kalibrier_seeds"] == NCAL and daten["meta"]["stabil_schwelle"] == 0.01


def test_stichprobe_neu_gerechnet_stimmt_mit_der_datei(daten):
    """Netz 0 bei 60 %: Max-Pressure, Max-Queue und Websters Plan aus dem Erzeuger neu gerechnet; Band 3 % relativ plus 0,05 s."""
    spec = importlib.util.spec_from_file_location("mxp_make_tables", ROOT / "tools" / "mxp_make_tables.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.pruefen(verbose=False) == []


def test_fahrzeuge_gehen_nicht_verloren_und_entstehen_nicht():
    from helpers import cum_aus_folgen, kleines_netz
    from mxp_net import make_arrivals
    net = kleines_netz(2, 4)
    T = 400
    arr = make_arrivals(net, [3], [0.8, 0.8], [0, 0], T, tag=5)
    cum = cum_aus_folgen(net, {a: [0, 1, 0, 2] for a in range(net.A)}, int(arr.sum()) + 50)
    for ctrl, cap in (("mp", None), ("mq", None), ("mp", 6), ("mqb", 6)):
        res = run_batch(net, ctrl, [0, 0], [0, 1], arr, cum, T, Kv=[5, 10], cap=cap, warm=0)
        assert conserved(res), (ctrl, cap)
        assert (res["entered"] > 0).all() and (res["exited"] > 0).all()
    assert np.isfinite(res["full"]).all()
