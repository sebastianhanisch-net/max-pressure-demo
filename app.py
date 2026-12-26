# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
"""Ampeln im Netz nach Schlangenlänge: Max-Pressure, Max-Queue und die abgestimmte Festzeit - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Lauffähig mit: streamlit run app.py
"""

import streamlit as st

import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import mxp_constants as C
import mxp_evaluation as E
import mxp_stats as S
import mxp_visualization as V
from mxp_layout import dunkles_design, kopf_css
from mxp_presets import init_session_state_defaults, load_permalink_settings, randomize_seed, sidebar_presets, sync_query_params

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Ampeln im Netz nach Schlangenlänge – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner=False)
def _daten():
    return S.load_frozen()


@st.cache_data(show_spinner=False)
def _live(n, muster, seed, level, gmin):
    return E.live_compare(n, muster, seed, level, gmin)


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in mxp_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🚦 Ampeln im Netz nach Schlangenlänge: Max-Pressure, Max-Queue und die abgestimmte Festzeit")
st.markdown(
    """
Ein Raster aus **2 × 2 oder 3 × 3 Kreuzungen** mit erfundener Nachfrage, drei Arten, die Ampeln zu steuern: **feste Zeiten** (hier auf die bekannte Nachfrage abgestimmt, also ein starker Gegner),
**Max-Pressure** (die Phase mit dem größten Druck: Schlange minus Schlange der Folgestrecke) und **Max-Queue** (nur die Schlangenlänge). Gefragt wird, **wer Fahrzeuge kürzer warten lässt**,
**wo welche Steuerung nicht mehr mitkommt** und **was ein Stabilitätsbeweis zusagt und was nicht**.

Alle Netze sind **erfunden**; das ist ein Rechenmodell mit Wechselverlust und Poisson-Ankünften, keine Verkehrsplanung und keine Beratung. Weiter unten: vier Experimente, **🚧 Wo die Annahmen enden** und der Expander **📐 Mathematische Formulierung**.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/max-pressure-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Eine Ampel kann nach festen Zeiten schalten oder auf die wartenden Autos schauen. Die Regel **längste Schlange zuerst** (Max-Queue) gibt dort Grün, wo die meisten warten. Die **Druckregel** (Max-Pressure) zieht davon ab, was hinter der Kreuzung schon steht, damit niemand in eine volle Straße fährt. Die Demo lässt beide in kleinen erfundenen Netzen gegen feste Zeiten antreten, die auf die bekannte Nachfrage eingestellt sind. Jeder Wechsel kostet eine kurze Zeit, in der alle Signale der Kreuzung rot sind. Für die Druckregel gibt es einen Beweis, dass die Schlangen nicht immer weiter wachsen, wenn der Verkehr überhaupt zu bewältigen ist, aber nur unter Voraussetzungen, die diese Kosten ausschließen. Über kurze Wartezeiten sagt er nichts.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/max-pressure-erklaert.html)
        """
    )
# erklaerseite:einfach:end

with st.expander("So funktioniert die Steuerung nach Schlangenlänge", expanded=True):
    st.markdown(
        """
1. **Bewegungen und Phasen.** Jede Kreuzung hat vier Zufahrten mit je drei Bewegungen (geradeaus, links, rechts), jede mit **eigener Warteschlange**. Vier Phasen schalten sie: Nord/Süd geradeaus und rechts,
   Ost/West geradeaus und rechts, Nord/Süd links, Ost/West links. In einer Grünsekunde fährt je Bewegung ein halbes Fahrzeug ab (Sättigungsfluss 0,5 Fz/s), also g ÷ 2 Fahrzeuge in g Sekunden.
2. **Wechselverlust.** Ein Phasenwechsel kostet l = 3 s Alles-Rot. Eine Steuerung, die oft wechselt, verliert Kapazität; das **Mindestgrün g_min** begrenzt die Wechselrate.
3. **Max-Queue** (Arbeitsbezeichnung dieser Demo; in der Literatur heißt die Regel Longest-Queue-First): alle g_min Sekunden gilt die Phase mit der größten Summe der Warteschlangen.
4. **Max-Pressure** (Druck, englisch pressure): wie Max-Queue, aber von der Schlange einer Bewegung wird die mit den Abbiegeanteilen gewichtete Schlange der Folgestrecke abgezogen. Der Druck „schiebt“ Fahrzeuge dorthin, wo
   stromabwärts Platz ist. Das Gewicht darf negativ werden.
5. **Abgestimmte Festzeit:** ein fester Zyklus, Grünzeiten im Verhältnis der Last. Zyklus und Versatz zwischen den Kreuzungen werden auf Kalibrier-Seeds gewählt und auf anderen Mess-Seeds bewertet; die Festzeit **kennt die Nachfrage**,
   das ist ein Vorteil für sie. „Festzeit nach Webster“ nimmt Websters Zykluszeit statt der Abstimmung.
6. **Stabil** heißt in dieser Demo: die Gesamtwarteschlange wächst (Regression ab 2400 s, Horizont 7200 s) um höchstens 1 % des Zuflusses je Stunde. Das ist eine **eigene Operationalisierung**; der Satz von Varaiya meint beschränkte mittlere Warteschlangen bei
   unbegrenztem Platz. Die **Wartezeit je Fahrzeug** ist die mittlere Gesamtwarteschlange ÷ Zufluss (Little-Gesetz, ohne Fahrzeit auf den Strecken).
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Experiment 1 und 4: Last und Netze")
    last = st.select_slider("Nachfrage (% der Nenn-Kapazität)", options=C.LAST_OPTIONS, key="last_select",
                            help="Experiment 1: 100 % wäre die Nachfrage, bei der die am stärksten belastete Kreuzung ohne Wechselverlust gerade ausgelastet ist.")
    muster = st.selectbox("Nachfragemuster der Netze (Experiment 1)", C.MUSTER_OPTIONS, key="muster_select", format_func=lambda m: C.MUSTER_LABEL[m],
                          help="Filtert die 24 Netze der Messreihe; bei weniger als 6 gemeinsam stabilen Netzen steht „nicht entscheidbar“.")
    st.header("⚙️ Experiment 2 und 3: Mindestgrün, Wechselverlust")
    gmin = st.select_slider("Mindestgrün g_min (s), Experiment 2", options=C.GMIN_OPTIONS, key="gmin_select")
    zelle = st.selectbox("Zelle (Experiment 3)", C.ZELLEN, key="zelle_select",
                         format_func=lambda z: f"{z}: g_min {C.ZELLEN_TEXT[z][0]} s, l = {C.ZELLEN_TEXT[z][1]} s, {'mit' if C.ZELLEN_TEXT[z][2] else 'ohne'} Verfall")
    st.header("⚙️ Experiment 4: Rückstau")
    platz = st.selectbox("Platz je innerer Strecke (Fahrzeuge)", C.PLATZ_OPTIONS, key="platz_select")
    last_rueck = st.select_slider("Nachfrage der Rückstau-Messreihe (%)", options=C.LAST_RUECK_OPTIONS, key="last_rueck_select")
    st.header("⚙️ Live: ein Netz")
    live_n = st.radio("Netzgröße", C.LIVE_N_OPTIONS, key="live_n_select", format_func=lambda v: f"{v} × {v}", horizontal=True)
    live_muster = st.selectbox("Nachfragemuster", C.LIVE_MUSTER_OPTIONS, key="live_muster_select", format_func=lambda m: C.MUSTER_LABEL[m])
    live_seed = st.number_input("Zufalls-Seed des Netzes", 0, C.SEED_MAX, key="live_seed_input", step=1)
    st.button("🎲 Neues Netz würfeln", width="stretch", on_click=randomize_seed)

sync_query_params({"last_select": int(last), "muster_select": muster, "gmin_select": int(gmin), "zelle_select": zelle, "platz_select": platz, "last_rueck_select": int(last_rueck),
                   "live_n_select": int(live_n), "live_muster_select": live_muster, "live_seed_input": int(live_seed)})

settings = E.Settings(int(last), muster, int(gmin), zelle, platz, int(last_rueck), int(live_n), live_muster, int(live_seed))
daten = _daten()

# --- Ergebnis: Experiment 1 -----------------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Ergebnis: Wer wartet kürzer?")
recs = S.netze(daten, settings.muster)
li = S.levels_of(daten).index(settings.last / 100)
pw_mp = S.paired_wait(recs, "mp_t", "ftt", li)
pw_mq = S.paired_wait(recs, "mq_t", "ftt", li)
m1, m2, m3 = st.columns(3)
# Delta immer als „mein Wert minus Referenz“; die Farbe regelt delta_color="inverse" (Vorzeichen-Falle, DEMO-PLAYBOOK §2).
if pw_mp["entscheidbar"]:
    m1.metric("Max-Pressure (abgestimmt)", f"{E.de(pw_mp['wait_a'])} s", delta=f"{E.de(pw_mp['mean'], 1, True)} s gegen Festzeit", delta_color="inverse")
else:
    m1.metric("Max-Pressure (abgestimmt)", "nicht entscheidbar", delta=f"nur {pw_mp['n']} Netze gemeinsam stabil", delta_color="off")
if pw_mq["entscheidbar"]:
    m2.metric("Max-Queue (abgestimmt)", f"{E.de(pw_mq['wait_a'])} s", delta=f"{E.de(pw_mq['mean'], 1, True)} s gegen Festzeit", delta_color="inverse")
else:
    m2.metric("Max-Queue (abgestimmt)", "nicht entscheidbar", delta=f"nur {pw_mq['n']} Netze gemeinsam stabil", delta_color="off")
if pw_mp["entscheidbar"]:
    m3.metric("Festzeit (abgestimmt), Referenz", f"{E.de(pw_mp['wait_b'])} s", delta=f"n = {pw_mp['n']} von {pw_mp['von']} Netzen", delta_color="off")
else:
    m3.metric("Festzeit (abgestimmt), Referenz", "–", delta=f"{pw_mp['von']} Netze", delta_color="off")
st.plotly_chart(V.build_wait_chart(E.e1_rows(daten, settings.muster), settings.last), width="stretch", key="wait_chart")
st.caption("Wartezeit je Fahrzeug (Mittel über die Netze, in denen die jeweilige Steuerung stabil ist; Zahl der Netze im Hover). Die Metriken oben vergleichen gepaart nur Netze, in denen beide stabil sind. "
           "Gestrichelte senkrechte Linie: die gewählte Nachfrage.")

st.markdown("## ❓ Kernfrage: Wer wartet bei dieser Nachfrage kürzer?")
kind, text = E.verdict_e1(daten, settings)
getattr(st, kind)(text)

with st.expander("▶ Ein einzelnes Netz live nachrechnen (Experiment 1, ein Netz statt 24)"):
    st.markdown("Rechnet das in der Seitenleiste gewählte Netz (Größe, Muster, Zufalls-Seed) bei der gewählten Nachfrage mit allen Steuerungen: Mindestgrün und Zyklus werden auf 4 Kalibrier-Seeds abgestimmt, "
                "bewertet wird auf 4 anderen Mess-Seeds, je 7200 simulierte Sekunden.")
    schluessel = (settings.live_n, settings.live_muster, settings.live_seed, settings.last, settings.gmin)
    if st.button("▶ Live rechnen (dauert je nach Rechner wenige Sekunden bis eine halbe Minute)", key="live_button"):
        with st.spinner("Rechne ein Netz mit 4 Kalibrier- und 4 Mess-Seeds, je nach Rechner wenige Sekunden bis eine halbe Minute …"):
            st.session_state["live_ergebnis"] = (schluessel, _live(settings.live_n, settings.live_muster, settings.live_seed, settings.last / 100, settings.gmin))
    ergebnis = st.session_state.get("live_ergebnis")
    if ergebnis and ergebnis[0] == schluessel:
        res = ergebnis[1]
        zeilen = []
        for name, label in (("mp_t", "Max-Pressure (abgestimmt)"), ("mp_fix", f"Max-Pressure, g_min = {settings.gmin} s"), ("mq_t", "Max-Queue (abgestimmt)"),
                            ("ftt", "Festzeit (abgestimmt)"), ("ftw", "Festzeit nach Webster")):
            x = res[name]
            wahl = (f"g_min {x['gmin']} s" if "gmin" in x else f"Zyklus {x['zyklus']:.0f} s" + (f", Versatz {x['versatz']}" if "versatz" in x else ""))
            zeilen.append({"Steuerung": label, "Wartezeit je Fahrzeug (s)": round(x["mean"], 1), "stabil": "ja" if x["stable"] else "nein", "Wahl": wahl})
        st.dataframe(zeilen, hide_index=True, width="stretch")
        kind, text = E.verdict_live(res, settings.last / 100, len(daten["main"]))
        getattr(st, kind)(text)
        st.caption(f"Netz: {settings.live_n} × {settings.live_n}, Muster {C.MUSTER_LABEL[res['kind']]}, Fahrzeit auf den Strecken {res['tau']} s, Geradeausanteil {E.de(res['probs'][0], 2)}, "
                   f"Zufluss {E.de(res['lam'], 3)} Fz/s ins Netz. Kein Optimum und kein Beweis: eine Stichprobe aus 4 Seeds.")
    else:
        st.caption("Noch nicht gerechnet (oder die Einstellungen haben sich seit der letzten Rechnung geändert).")

st.markdown("---")

# --- Experiment 2 ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 2: Das Mindestgrün ist der Regler")
st.caption(f"Stabilitätsgrenze je Netz: die größte Stufe, bis zu der alle Stufen ({C.LAST_OPTIONS[0]} bis {C.LAST_OPTIONS[-1]} %) stabil sind; Mittel ± Standardfehler über {len(daten['main'])} Netze, Max-Pressure mit festem Mindestgrün.")
rows2 = E.e2_rows(daten)
recs_all = S.netze(daten)
mt, _, _ = S.limits(recs_all, "mp_t")
mf, _, _ = S.limits(recs_all, "ftt")
st.plotly_chart(V.build_limit_chart(rows2, mt, mf, settings.gmin), width="stretch", key="limit_chart")
kind, text = E.verdict_e2(daten, settings.gmin)
getattr(st, kind)(text)

st.markdown("---")

# --- Experiment 3 ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 3: Wechselverlust und Verfall der Gutschrift getrennt")
st.caption("Benannte Falle: „stabil“ ohne Voraussetzung. Zellen a bis f ändern Mindestgrün, Wechselverlust und den Verfall der Gutschrift (bei Rot geht das Abfahrtsguthaben verloren, "
           f"also fährt bei ungeradem Grün eine halbe Sekunde nichts ab) getrennt. Anteil der {len(daten['verlust'])} Netze, in denen Max-Pressure stabil ist.")
tab3 = S.verlust_tabelle(daten, "mp")
st.plotly_chart(V.build_verlust_chart(tab3, daten["verlust"][0]["levels"], settings.zelle), width="stretch", key="verlust_chart")
kind, text = E.verdict_e3(daten, settings.zelle)
getattr(st, kind)(text)

st.markdown("---")

# --- Experiment 4 ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 4: Rückstau mit endlichen Strecken")
st.caption(f"Eigene Messreihe mit {len(daten['rueckstau'])} anderen Netzen: Platz je innerer Strecke (Warteschlange plus Fahrzeuge auf der Strecke) höchstens 30, 20 oder 12; ist die Folgestrecke voll, fährt nichts ab. "
           "Max-Queue mit Blockierschutz (MQB) lässt Bewegungen in volle Strecken aus; „normierter Druck“ teilt jede Schlange durch ihren Platzanteil. Das sind eigene Anpassungen, die Originalformen sind nicht nachgebaut.")
cap = E.cap_value(settings.platz)
rows4 = E.e4_rows(daten, cap, settings.last_rueck)
st.plotly_chart(V.build_rueck_chart(rows4, settings.last_rueck, settings.platz), width="stretch", key="rueck_chart")
st.dataframe([{"Steuerung": S.RUECK_NAMEN[r["ctrl"]], "Wartezeit (s, stabile Netze)": None if r["n"] == 0 else round(r["wait"], 1), "Netze stabil": f"{r['n']} von {len(S.rueck_netze(daten))}",
               "blockiert je Stunde (Mittel ± SE)": f"{E.de(r['blockiert'], 0)} ± {E.de(r['blockiert_se'], 0)}", "Anteil voller Strecken": f"{E.de(100 * r['voll'], 1)} %"} for r in rows4],
             hide_index=True, width="stretch")
kind, text = E.verdict_e4(daten, settings.platz, settings.last_rueck)
getattr(st, kind)(text)

st.markdown("---")

# --- Absatz Webster -------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Warum fällt Websters Plan aus?")
wu = S.webster_ursache(daten)
beh = wu["behoben"]
st.markdown(
    f"""
Websters Zykluszeit (Mindestgrün 5 s, Verlustzeit L = 12 s in der Formel, Grünzeiten im Verhältnis der Last) ist in **{wu['n_instabil']} von {wu['n_netze']} Netzen** bei mindestens einer Stufe von 60 bis 80 % instabil.
Dieselben Netze mit denselben Seeds und je **einer** Änderung, gezählt auf der jeweils **ersten instabilen Stufe**: Formel mit L = 16 s: {beh['L16']} von {wu['n_instabil']} stabil; Zyklus ×1,25 bei L = 12 s: {beh['C125']} von {wu['n_instabil']};
Gutschrift ohne Verfall (kein Anlaufverlust der ganzzahligen Abfahrt): {beh['NR']} von {wu['n_instabil']}; beides (ohne Verfall und L = 16 s): {beh['NR+L16']} von {wu['n_instabil']}; Mindestgrün 1 s: {beh['G1']} von {wu['n_instabil']}.

Auf **allen** Stufen (60, 70, 75, 80 %) stabil sind ohne Verfall {wu['behoben_alle_stufen']['NR']} von {wu['n_instabil']} Netzen, mit L = 16 s {wu['behoben_alle_stufen']['L16']} und mit Zyklus ×1,25 {wu['behoben_alle_stufen']['C125']}: Ein längerer Zyklus kann eine andere Stufe instabil machen.

Das zeigt nur, dass der Plan in diesen Netzen **zu knapp** ist; welcher Anteil auf die Rundung der Grünzeiten entfällt, ist nicht getrennt gemessen. Es ist **kein Befund
über Websters Verfahren an echten Kreuzungen**, und „stabil“ im Sinn von 1 % des Zuflusses heißt nicht „der Plan reicht“. Eine einzelne Kreuzung mit Websters Formel behandelt die Demo webster-zykluszeit-demo.
"""
)

st.markdown("---")

st.subheader("🔬 Was der Stabilitätssatz zusagt und was nicht")
st.markdown(
    """
Der Satz von Varaiya über Max-Pressure (hier nach seinem Arbeitspapier von 2009, Satz 2, und der Übersicht arXiv 2611.04029, die dafür die Zeitschriftenfassung von 2013 nennt) setzt voraus: Store-and-forward-Modell, **unbegrenzter Platz** auf den Strecken, eine Schlange je Bewegung ohne Länge,
**bekannte Abbiegeanteile und mittlere Sättigungsflüsse**, unabhängige und je Zeitschritt **beschränkte** Zugänge (die Poisson-Ankünfte der Demo sind nicht beschränkt) und eine Steuerung, die jeden Zeitschritt ohne Wechselverlust neu wählt. Er sagt **beschränkte mittlere Warteschlangen** zu, solange die Nachfrage im Inneren dessen liegt, was irgendeine Steuerung bedienen kann. **Nicht** zugesagt sind kurze
Wartezeiten, ein Platzverhalten bei endlichen Strecken, ein Wechselverlust und ein Mindestgrün (in der Literatur kommen sie in Folgearbeiten mit abgeänderten Aussagen vor). Dass bei g_min = 10 s und l = 3 s die gemessene Grenze unter der Nenn-Kapazität liegt, widerlegt den
Satz nicht: Verlustzeit und Mindestgrün liegen außerhalb seiner Voraussetzungen.
"""
)

st.markdown("---")

# --- Grenzen --------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist | Wo steht es |
|---|---|---|
| **Unbegrenzter Platz auf den Strecken** (Experimente 1 bis 3) | Mit endlichem Platz kann eine volle Strecke die davor blockieren; die Rückstau-Messreihe zeigt, was in den gemessenen Zellen geschieht | Experiment 4 |
| **Wechselverlust l = 3 s, Mindestgrün, ganzzahlige Abfahrt** | Wechselverlust und Mindestgrün gehören nicht zu den Voraussetzungen des Satzes (Varaiya 2009); bei 80 % Last und Mindestgrün 10 s sind mit 3 s Verlust 2 von 12 Netzen stabil, ohne Wechselverlust alle 12 | Experimente 2 und 3 |
| **Abbiegeanteile fest und bekannt, Ankünfte Poisson** | Wechselnde Anteile, Fehlmessung der Schlangen und echte Spuren (FIFO, Blockieren anderer Bewegungen) sind nicht modelliert | nicht gemessen |
| **Die Festzeit kennt die Nachfrage und ist abgestimmt** | Eine nicht abgestimmte oder veraltete Festzeit wäre ein schwächerer Gegner; hier ist es der stärkste, den das Raster hergibt | Experiment 1 |
| **Erfundene Netze, 2 × 2 und 3 × 3, 24 Netze, 4 Mess-Seeds** | Aussagen gelten für diese Netzmengen und diese Raster, nicht für echte Straßen und nicht für größere Netze | Hinweise unter den Experimenten |
"""
)

with st.expander("⚠️ Annahmen, Grenzen und bekannte Probleme"):
    st.markdown(
        """
**Annahmen.** Zeitschritt 1 s; Sättigungsfluss 0,5 Fz/s je Bewegung; Wechselverlust l = 3 s je Phasenwechsel; vier Phasen je Kreuzung; Poisson-Ankünfte an den Rändern, Abbiegeanteile fest je Netz; Fahrzeit auf den inneren Strecken 10, 12 oder 16 s;
Horizont 7200 s, Einschwingzeit 1200 s; gemeinsame Zufallszahlen für alle Steuerungen (gepaarte Vergleiche); Zufalls-Seeds für Abstimmung und Bewertung getrennt.

**Grenzen.** Nur erfundene Netze mit 2 × 2 und 3 × 3 Kreuzungen; „stabil“ ist eine eigene Operationalisierung (Steigung ≤ 1 % des Zuflusses); Max-Queue ist eine Arbeitsbezeichnung (Longest-Queue-First); für eine einzelne Kreuzung mit gleichen Sättigungsflüssen fällt die Regel mit Max-Pressure zusammen (Varaiya 2009, Abschnitt 3.1), für Netze ist hier keine Zusage belegt; die Rückstau-Formen
(normiert, mit Blockierschutz, auf null begrenzt) sind eigene Anpassungen, Originalformen aus der Literatur (etwa Gregoire u. a.) sind nicht nachgebaut; lernende Ampeln (Reinforcement Learning) werden nicht verglichen.

**Bekannte Probleme und Unsicherheiten.** Die Abstimmung kann am Rand des Rasters enden (Anteile stehen in der README); nahe 100 % Last schwanken die Anteile stabiler Netze stark; die Live-Rechnung nutzt 4 + 4 Seeds und ist eine Stichprobe;
nicht mit echtem Mausklick im Browser getestet (AppTest).
        """
    )

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/max-pressure-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind ein Raster von Kreuzungen, die Zugänge an den Rändern und die Abbiegeanteile; gesucht ist je Kreuzung und Zeit die Phase, die grün wird.

| Symbol | Bedeutung |
|---|---|
| $Q_m$ | Zahl der wartenden Fahrzeuge der Bewegung $m$ (eine Zufahrt, eine Fahrtrichtung) |
| $p_k$ | Anteil der Fahrzeuge, die geradeaus, links oder rechts fahren |
| $b(m)$ | Strecke, auf die die Bewegung $m$ führt |
| $w_m$, $P_\varphi$ | Gewicht der Bewegung und Druck der Phase $\varphi$ |
| $a_m(t)$, $s_m(t)$, $c_m(t)$ | Zugänge, Abfahrten und angesammelte Abfahrtsgutschrift im Zeitschritt $t$ |
| $\lambda_{\text{ges}}$, $\bar W$ | Zufluss ins ganze Netz und Wartezeit je Fahrzeug |
| $g_{\min}$, $l$, $L$ | Mindestgrün, Verlustzeit je Wechsel und Verlustzeit je Umlauf über alle Phasen |
| $y_\varphi$, $Y$, $C_0$ | Auslastung einer Phase, Summe über die Phasen und Zykluszeit nach Webster |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/max-pressure-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        r"""
**Gegeben:** ein Raster von Kreuzungen, je Zufahrt $a$ drei Bewegungen $m=(a,k)$ mit Warteschlange $Q_m(t)$, Abbiegeanteile $p_k$, Ankünfte $\lambda_a$ an den Rändern, Zugänge $z_m(t)$, Phasen $\varphi \in \{0,1,2,3\}$.
**Gesucht:** je Kreuzung und Zeit die Phase, so dass die Warteschlangen beschränkt bleiben und die Wartezeit kurz ist.

| Symbol | Bedeutung |
|---|---|
| $Q_m$ | Warteschlange der Bewegung $m$ (Fahrzeuge) |
| $p_k$ | Abbiegeanteil (geradeaus, links, rechts) |
| $b(m)$ | Abnehmerstrecke der Bewegung $m$ (nach dem Abbiegen) |
| $n_\Phi$, $l$, $L = n_\Phi\,l$ | Phasenzahl (4), Wechselverlust je Phasenwechsel (3 s), Gesamtverlustzeit je Zyklus |
| $z_m(t)$ | Zugänge zur Schlange $m$ im Zeitschritt $t$ (von außen oder vom Ende der Strecke) |
| $P_\varphi$ | Druck (Wert) der Phase $\varphi$ |
| $g_{\min}$ | Mindestgrün (s) |
| $S$ | Sättigungsfluss je Bewegung, 0,5 Fz/s |
| $y_\varphi$, $Y$ | kritisches Verhältnis einer Phase und Summe über die Phasen |
| $C$ | Zykluszeit der Festzeit |

**Bewegungs- und Phasenwert.** Gewicht der Bewegung (Max-Pressure) und Wert der Phase:

$$w_m = Q_m - \sum_{k} p_k\, Q_{b(m),k}, \qquad P_\varphi = \sum_{m \in \varphi} w_m .$$

Max-Queue lässt den Abnehmerterm weg: $w_m = Q_m$. Alle $g_{\min}$ Sekunden wird die Phase $\varphi^\star = \arg\max_\varphi P_\varphi$ geschaltet (Gleichstand: laufende Phase behalten); ein Wechsel kostet $l$ Sekunden Alles-Rot.

**Abfahrt und Bilanz.** In jeder Grünsekunde wächst die Gutschrift der Bewegung um $S$ (höchstens auf 1,5), jede Abfahrt verbraucht 1, bei Rot geht sie auf 0 zurück; es fahren $\lfloor c_m \rfloor$ Fahrzeuge ab (höchstens die Schlange samt den Zugängen dieses Schritts, bei Platzgrenze höchstens der freie Platz der Folgestrecke):

$$Q_m(t+1) = Q_m(t) + z_m(t) - s_m(t), \qquad s_m(t) = \min\bigl(\lfloor c_m(t) \rfloor,\; Q_m(t) + z_m(t),\; \text{Platz}\bigr).$$

**Wartezeit je Fahrzeug** (Little-Gesetz, Summe über alle Strecken, ohne Fahrzeit):

$$\bar W = \frac{\overline{\sum_m Q_m}}{\lambda_{\text{ges}}} .$$

**Rechenmarke für das Mindestgrün.** Wechselt eine übersättigte Steuerung nach jedem Mindestgrün die Phase, bleibt höchstens der Anteil
$$\frac{g_{\min}}{g_{\min} + l}$$
der Kapazität übrig. **Websters Zykluszeit** (Näherung für die Festzeit): $C_0 = \dfrac{1{,}5\,L + 5}{1 - Y}$, Grünzeiten im Verhältnis $y_\varphi$.

**Stabil** (eigene Operationalisierung): Steigung der Gesamtwarteschlange $\le 0{,}01\,\lambda_{\text{ges}}$.

**Literatur:** P. Varaiya, „A universal feedback control policy for arbitrary networks of signalized intersections“, Arbeitspapier vom 10. September 2009 (Autorenseite);
J. Gregoire u. a., „Capacity-aware back-pressure traffic signal control“, arXiv 1309.6484; A. Al Asif u. a., Übersichtsarbeit zu Max-Pressure, arXiv 2611.04029.
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
