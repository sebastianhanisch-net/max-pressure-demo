"""End-to-end Smoke-Test via Streamlits offiziellem AppTest-Framework: lädt app.py mit den Standardeinstellungen, klickt jeden Button, fährt jeden Regler
(Auswahlregler: erste und letzte Option, Zahlenfeld: Grenzen) an seine Grenzen und prüft, dass kein Python-Fehler auftritt - insbesondere
`streamlit.errors.StreamlitDuplicateElementId` (mehrere st.plotly_chart-Aufrufe ohne eindeutiges key=) und Fehler bei Auswahlwerten ohne Daten."""

import os

import pytest
from streamlit.testing.v1 import AppTest

import mxp_constants as C

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))  # unter Last (parallele Läufe) reichen 180 s nicht immer; Umgebungsvariable zum Anpassen
AUTOPLAY_MARKER = "▶"  # Buttons mit Rechnung/Animation (Live-Rechnung) im Smoke-Test auslassen; die Live-Rechnung prüft tests/test_live.py


def _fresh_app() -> AppTest:
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_app_loads_without_exception():
    at = _fresh_app()
    assert at.title and len(at.get("plotly_chart")) == 4          # vier Abbildungen: Wartezeit, Mindestgrün, Wechselverlust, Rückstau


def test_every_button_click_does_not_raise():
    labels = [b.label for b in _fresh_app().button]
    assert labels, "keine Buttons gefunden"
    for index, label in enumerate(labels):
        if AUTOPLAY_MARKER in label:
            continue
        at = _fresh_app()
        at.button[index].click().run(timeout=TIMEOUT)
        assert not at.exception, (label, [str(e) for e in at.exception])


def test_the_live_button_exists_and_is_skipped_here():
    assert any(AUTOPLAY_MARKER in b.label for b in _fresh_app().button)


def _regler(at):
    return [("select_slider", w.key) for w in at.sidebar.select_slider] + [("selectbox", w.key) for w in at.sidebar.selectbox] + [("radio", w.key) for w in at.sidebar.radio]


def test_every_choice_control_at_its_first_and_last_option_does_not_raise():
    schluessel = _regler(_fresh_app())
    assert len(schluessel) == 8
    for art, key in schluessel:
        for edge in (0, -1):
            at = _fresh_app()
            getattr(at.sidebar, art)(key=key).set_value(_wert(key, edge)).run(timeout=TIMEOUT)
            assert not at.exception, (key, edge, [str(e) for e in at.exception])


def _wert(key, edge):
    """Der erste bzw. letzte erlaubte Wert eines Reglers (aus den Konstanten, nicht aus den formatierten Optionen)."""
    tabelle = {"last_select": C.LAST_OPTIONS, "muster_select": C.MUSTER_OPTIONS, "gmin_select": C.GMIN_OPTIONS, "zelle_select": C.ZELLEN, "platz_select": C.PLATZ_OPTIONS,
               "last_rueck_select": C.LAST_RUECK_OPTIONS, "live_n_select": C.LIVE_N_OPTIONS, "live_muster_select": C.LIVE_MUSTER_OPTIONS}
    return tabelle[key][edge]


@pytest.mark.parametrize("wert", [0, C.SEED_MAX, 35])
def test_seed_field_at_its_limits_does_not_raise(wert):
    at = _fresh_app()
    at.sidebar.number_input(key="live_seed_input").set_value(wert).run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]


def test_every_load_and_platz_cell_renders_a_verdict_without_exception():
    """Jede Kombination aus Nachfrage und Platz der Messreihen (Rückstau-Zellen mit zu wenigen Netzen eingeschlossen) rendert ohne Fehler."""
    at = _fresh_app()
    for platz in C.PLATZ_OPTIONS:
        for last in C.LAST_RUECK_OPTIONS:
            at.sidebar.selectbox(key="platz_select").set_value(platz)
            at.sidebar.select_slider(key="last_rueck_select").set_value(last).run(timeout=TIMEOUT)
            assert not at.exception, (platz, last, [str(e) for e in at.exception])
            texte = " ".join(x.value for x in list(at.info) + list(at.warning) + list(at.success))
            assert f"Bei {last} % Last" in texte
