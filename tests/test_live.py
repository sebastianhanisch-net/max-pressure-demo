"""Live-Rechnung eines einzelnen Netzes: Aufbau, Wiederholbarkeit, gepaarte Seeds, Zusammenspiel mit der App (ein Klick auf „Live rechnen“)."""

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

import mxp_evaluation as ev
from mxp_measure import NEV

APP = str(__import__("pathlib").Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture(scope="module")
def res():
    return ev.live_compare(2, "zufaellig", 35, 0.6, 10)


def test_live_ergebnis_hat_alle_steuerungen_und_vier_messseeds(res):
    for name in ("mp_t", "mp_fix", "mq_t", "ftt", "ftw"):
        x = res[name]
        assert len(x["wait"]) == NEV and np.all(x["wait"] > 0) and x["mean"] == pytest.approx(float(np.mean(x["wait"])))
    assert res["mp_fix"]["gmin"] == 10 and "zyklus" in res["ftt"] and "versatz" in res["ftt"] and "zyklus" in res["ftw"]
    assert res["kind"] == "zufaellig" and res["tau"] in (10, 12, 16) and 0.45 <= res["probs"][0] <= 0.8 and res["lam"] > 0


def test_live_ist_bei_gleichen_eingaben_wiederholbar(res):
    zweite = ev.live_compare(2, "zufaellig", 35, 0.6, 10)
    for name in ("mp_t", "mq_t", "ftt", "ftw", "mp_fix"):
        assert np.array_equal(res[name]["wait"], zweite[name]["wait"])


def test_live_anderer_zufalls_seed_gibt_anderes_netz(res):
    anders = ev.live_compare(2, "zufaellig", 36, 0.6, 10)
    assert (anders["tau"], anders["probs"]) != (res["tau"], res["probs"]) or anders["lam"] != res["lam"]


def test_live_bei_niedriger_last_ist_alles_stabil_und_das_verdikt_rechnet(res):
    assert all(res[n]["stable"] for n in ("mp_t", "mq_t", "ftt", "ftw"))
    kind, text = ev.verdict_live(res, 0.6)
    assert kind in ("success", "info", "warning") and "In diesem Netz bei 60 %" in text


def test_live_drei_mal_drei_rechnet():
    r3 = ev.live_compare(3, "hauptrichtung", 7, 0.5, 20)
    assert r3["mp_fix"]["gmin"] == 20 and r3["kind"] == "hauptrichtung" and all(r3[n]["stable"] for n in ("mp_t", "ftt"))


def test_app_klick_auf_live_rechnen_zeigt_tabelle_und_verdikt():
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    assert not at.exception
    n_vor = len(at.dataframe)
    knopf = next(b for b in at.button if b.key == "live_button")
    knopf.click().run(timeout=300)
    assert not at.exception, [str(e) for e in at.exception]
    assert len(at.dataframe) == n_vor + 1
    texte = " ".join(x.value for x in list(at.info) + list(at.success) + list(at.warning))
    assert "In diesem Netz bei 60 %" in texte and "belegt keine Rangfolge" in texte
    assert "Noch nicht gerechnet" not in " ".join(c.value for c in at.caption)
    # Einstellung ändern: das alte Ergebnis wird nicht mehr gezeigt
    at.sidebar.select_slider(key="last_select").set_value(70).run(timeout=300)
    assert any("Noch nicht gerechnet" in c.value for c in at.caption)
