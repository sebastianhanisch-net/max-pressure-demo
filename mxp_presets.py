"""Permalink (Begrenzen/Einrasten), Presets und Zufalls-Seed-Button (Standardmuster aus dem Demo-Portfolio)."""

import random
from dataclasses import dataclass

import streamlit as st

import mxp_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    lo: float | None = None
    hi: float | None = None
    options: tuple | None = None      # Auswahlregler: erlaubte Werte; ein Permalink-Wert rastet auf den nächsten (Zahlen) bzw. wird verworfen (Text)


SETTING_SPECS = {
    "last_select": SettingSpec("last", int, C.DEFAULT_LAST, options=C.LAST_OPTIONS),
    "muster_select": SettingSpec("muster", str, C.DEFAULT_MUSTER, options=C.MUSTER_OPTIONS),
    "gmin_select": SettingSpec("gmin", int, C.DEFAULT_GMIN, options=C.GMIN_OPTIONS),
    "zelle_select": SettingSpec("zelle", str, C.DEFAULT_ZELLE, options=C.ZELLEN),
    "platz_select": SettingSpec("platz", str, C.DEFAULT_PLATZ, options=C.PLATZ_OPTIONS),
    "last_rueck_select": SettingSpec("lastr", int, C.DEFAULT_LAST_RUECK, options=C.LAST_RUECK_OPTIONS),
    "live_n_select": SettingSpec("ln", int, C.DEFAULT_LIVE_N, options=C.LIVE_N_OPTIONS),
    "live_muster_select": SettingSpec("lm", str, C.DEFAULT_LIVE_MUSTER, options=C.LIVE_MUSTER_OPTIONS),
    "live_seed_input": SettingSpec("seed", int, C.DEFAULT_SEED, 0, C.SEED_MAX),
}
PRESET_KEYS = {"last": "last_select", "muster": "muster_select", "gmin": "gmin_select", "zelle": "zelle_select", "platz": "platz_select",
               "last_rueck": "last_rueck_select", "live_n": "live_n_select", "live_muster": "live_muster_select", "live_seed": "live_seed_input"}


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def begrenzen(spec: SettingSpec, value):
    """Wert aus der Adresszeile auf einen gültigen Reglerwert bringen; None, wenn das nicht geht (der Standardwert bleibt)."""
    if spec.options is not None:
        if spec.caster is str:
            return value if value in spec.options else None
        return min(spec.options, key=lambda o: (abs(o - value), o))
    if spec.lo is not None:
        value = max(spec.lo, value)
    if spec.hi is not None:
        value = min(spec.hi, value)
    return value


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf die Reglergrenzen begrenzt bzw. auf die erlaubten Werte eingerastet."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            try:
                value = spec.caster(qp[spec.url_param])
            except (ValueError, TypeError):
                continue
            value = begrenzen(spec, value)
            if value is not None:
                st.session_state[state_key] = value
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    """Setzt JEDEN Regler (auch den, zu dem das Preset nichts sagt): die Hervorhebung muss zum angezeigten Fall passen."""
    for key, state_key in PRESET_KEYS.items():
        st.session_state[state_key] = C.PRESETS[name].get(key, SETTING_SPECS[state_key].default)


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None.

    Zustandslos: verglichen wird jeder Regler aus SETTING_SPECS (ein Preset ohne Eintrag für einen Regler meint dessen
    Standardwert) mit dem Session State. Ein später ergänzter Regler braucht nur seinen Eintrag in SETTING_SPECS,
    dann hebt auch seine Änderung die Markierung auf (tests/test_layout.py prüft das für jeden Regler)."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    for name, preset in C.PRESETS.items():
        if all(
            st.session_state.get(state_key, spec.default) == preset.get(preset_key_of.get(state_key), spec.default)
            for state_key, spec in SETTING_SPECS.items()
        ):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    if not C.PRESETS:
        return
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def randomize_seed():
    st.session_state["live_seed_input"] = random.randint(0, C.SEED_MAX)
