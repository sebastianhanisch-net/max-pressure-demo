"""Konstanten: Regler-Grenzen, feste Annahmen, Farben und Presets."""

from mxp_measure import KGRID
from mxp_net import MUSTER, MUSTER_NAMEN

LAST_OPTIONS = (50, 60, 70, 75, 80, 85, 90, 95)          # Nachfrage in % der Nenn-Kapazität (Hauptmessreihe)
LAST_RUECK_OPTIONS = (50, 60, 70, 80)                   # Stufen der Rückstau-Messreihe
MUSTER_OPTIONS = ("alle",) + MUSTER
MUSTER_LABEL = {"alle": "alle 24 Netze", **MUSTER_NAMEN}
GMIN_OPTIONS = KGRID                                    # Mindestgrün in s
ZELLEN = ("a", "b", "c", "d", "e", "f")
ZELLEN_TEXT = {  # Zelle: (Mindestgrün g_min in s, Wechselverlust l in s, Gutschrift verfällt bei Rot)
    "a": (1, 0, False), "b": (1, 0, True), "c": (1, 3, False), "d": (10, 3, False), "e": (10, 3, True), "f": (10, 0, True)}
PLATZ_OPTIONS = ("unbegrenzt", "30", "20", "12")
LIVE_N_OPTIONS = (2, 3)
LIVE_MUSTER_OPTIONS = MUSTER
SEED_MAX, DEFAULT_SEED = 999999, 35
LIVE_BASE = 21861210                                    # Seeds der Live-Rechnung: getrennt von den eingefrorenen Messreihen (21661210, 21761210)

DEFAULT_LAST, DEFAULT_MUSTER, DEFAULT_GMIN, DEFAULT_ZELLE = 60, "alle", 10, "e"
DEFAULT_PLATZ, DEFAULT_LAST_RUECK = "unbegrenzt", 70
DEFAULT_LIVE_N, DEFAULT_LIVE_MUSTER = 2, "zufaellig"

COLORS = {"mp_t": "#d62728", "mq_t": "#2F6B65", "ftt": "#4c78a8", "ftw": "#9aa0a6", "mp10": "#e377c2", "mqb": "#17becf", "mp": "#d62728", "mq": "#2F6B65", "mpn": "#ff7f0e",
          "mpc": "#8c564b"}

PRESETS = {
    "Standardfall (Voreinstellung)": dict(last=60, muster="alle", gmin=10, zelle="e", platz="unbegrenzt", last_rueck=70, live_n=2, live_muster="zufaellig", live_seed=DEFAULT_SEED),
    "Ab 80 % Last: nicht von null zu trennen": dict(last=80, muster="alle", gmin=10, zelle="e", platz="unbegrenzt", last_rueck=70, live_n=2, live_muster="zufaellig", live_seed=DEFAULT_SEED),
    "Gegenfall: gleichmäßige Nachfrage bei 70 %": dict(last=70, muster="gleichmaessig", gmin=10, zelle="e", platz="unbegrenzt", last_rueck=70, live_n=2, live_muster="gleichmaessig",
                                                       live_seed=DEFAULT_SEED),
    "Hohe Last: 90 %": dict(last=90, muster="alle", gmin=10, zelle="e", platz="unbegrenzt", last_rueck=70, live_n=3, live_muster="zufaellig", live_seed=DEFAULT_SEED),
    "Rückstau: Platz 20, Last 70 %": dict(last=60, muster="alle", gmin=10, zelle="e", platz="20", last_rueck=70, live_n=2, live_muster="zufaellig", live_seed=DEFAULT_SEED),
    "Ohne Wechselverlust (Zelle f)": dict(last=60, muster="alle", gmin=60, zelle="f", platz="unbegrenzt", last_rueck=70, live_n=2, live_muster="zufaellig", live_seed=DEFAULT_SEED),
}
PRESET_HELP = {
    "Standardfall (Voreinstellung)": "60 % der Nenn-Kapazität, alle 24 Netze, Mindestgrün 10 s, unbegrenzter Platz: die Stufe, auf der Max-Pressure gegen die abgestimmte Festzeit den größten Abstand in Sekunden hat (Max-Pressure wartet kürzer).",
    "Ab 80 % Last: nicht von null zu trennen": "Bei 80 % der Nenn-Kapazität ist der Abstand zwischen Max-Pressure und abgestimmter Festzeit in dieser Messreihe von null nicht mehr zu unterscheiden (ein Fall ohne nachweisbaren Effekt).",
    "Gegenfall: gleichmäßige Nachfrage bei 70 %": "Nur die Netze mit gleichmäßiger Nachfrage bei 70 %: dort zeigt die Messreihe keinen Vorsprung von Max-Pressure gegen die abgestimmte Festzeit (das Mittel liegt auf der anderen Seite, innerhalb von zwei Standardfehlern; wenige Netze). Das Live-Netz ist ebenfalls gleichmäßig.",
    "Hohe Last: 90 %": "90 % der Nenn-Kapazität: viele Steuerungen sind in vielen Netzen nicht mehr stabil; Vergleiche gelten nur für die Netze, in denen beide stabil sind (bei weniger als 6 steht „nicht entscheidbar“).",
    "Rückstau: Platz 20, Last 70 %": "Experiment Rückstau mit höchstens 20 Fahrzeugen je innerer Strecke bei 70 %: Wie ändert sich die Rangfolge, und wie viel wird blockiert?",
    "Ohne Wechselverlust (Zelle f)": "Experiment Wechselverlust: Zelle f (Mindestgrün 10 s, keine Verlustzeit): Max-Pressure bleibt dort bis 90 % Last in allen Netzen der Messreihe stabil. Mindestgrün 60 s für Experiment 2.",
}
