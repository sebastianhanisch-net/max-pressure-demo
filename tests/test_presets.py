"""Presets: Vollständigkeit, gültige Werte, Standard-Preset = Standardeinstellungen, Permalink-Einrasten."""

import pytest

import mxp_constants as C
import mxp_evaluation as ev
import mxp_presets as P


def test_every_preset_has_help_and_all_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_values_are_valid_options():
    for name, preset in C.PRESETS.items():
        for key, state_key in P.PRESET_KEYS.items():
            spec = P.SETTING_SPECS[state_key]
            if spec.options is not None:
                assert preset[key] in spec.options, (name, key)
            else:
                assert spec.lo <= preset[key] <= spec.hi, (name, key)


def test_default_preset_equals_the_default_settings():
    first = next(iter(C.PRESETS))
    assert first.startswith("Standardfall")
    assert ev.Settings(**{k: v for k, v in C.PRESETS[first].items() if k in ev.Settings.__dataclass_fields__}) == ev.Settings()
    for key, state_key in P.PRESET_KEYS.items():
        assert C.PRESETS[first][key] == P.SETTING_SPECS[state_key].default


def test_setting_specs_cover_every_preset_key():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)
    assert len({s.url_param for s in P.SETTING_SPECS.values()}) == len(P.SETTING_SPECS)      # Adresszeilen-Namen eindeutig


def test_defaults_are_inside_their_options():
    for spec in P.SETTING_SPECS.values():
        if spec.options is not None:
            assert spec.default in spec.options


@pytest.mark.parametrize("state_key", [k for k, s in P.SETTING_SPECS.items() if s.options is not None and s.caster is int])
def test_permalink_rastet_zahlen_auf_die_naechste_option_ein(state_key):
    spec = P.SETTING_SPECS[state_key]
    erste, letzte = min(spec.options), max(spec.options)
    assert P.begrenzen(spec, erste - 1000) == erste and P.begrenzen(spec, letzte + 1000) == letzte
    for o in spec.options:
        assert P.begrenzen(spec, o) == o


def test_permalink_tex_und_seed_werden_begrenzt_oder_verworfen():
    assert P.begrenzen(P.SETTING_SPECS["muster_select"], "gibt-es-nicht") is None
    assert P.begrenzen(P.SETTING_SPECS["muster_select"], "alle") == "alle"
    assert P.begrenzen(P.SETTING_SPECS["platz_select"], "20") == "20"
    assert P.begrenzen(P.SETTING_SPECS["live_seed_input"], -5) == 0
    assert P.begrenzen(P.SETTING_SPECS["live_seed_input"], 10**9) == C.SEED_MAX
    assert P.begrenzen(P.SETTING_SPECS["last_select"], 77) == 75 and P.begrenzen(P.SETTING_SPECS["last_select"], 72) == 70  # 72 liegt näher an 70


def test_zellen_sind_die_sechs_der_messreihe():
    assert C.ZELLEN == ("a", "b", "c", "d", "e", "f") and set(C.ZELLEN_TEXT) == set(C.ZELLEN)
    assert C.ZELLEN_TEXT["e"] == (10, 3, True) and C.ZELLEN_TEXT["f"][1] == 0
