# Ampeln im Netz nach Schlangenlänge: Max-Pressure, Max-Queue und die abgestimmte Festzeit – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-max-pressure-demo.streamlit.app/)**

Stück der Verkehrsfluss-Linie in der „Konzepte“-Reihe für die Website „Sebastian Hanisch – Operations Research und Machine Learning“. Vorgänger in der Linie ist eine einzelne Kreuzung mit Websters Zykluszeit (`webster-zykluszeit-demo`); hier wird daraus ein **Raster aus 2 × 2 oder 3 × 3 Kreuzungen**, und die feste Zeit steht gegen Steuerungen, die auf die **Schlangenlänge** reagieren. Verwandt sind `volles-netz-demo` (Lu–Kumar-Netz, Pufferprioritäten) und `gate-demo` (Torzufahrt). Vehikel ist ein eigenes Store-and-forward-Modell mit erfundenen Netzen, die Aufgabe ein Vergleich dreier Steuerarten.

## Kernfrage

Wer lässt Fahrzeuge in einem Netz von Ampeln kürzer warten: **feste Zeiten (hier auf die bekannte Nachfrage abgestimmt, also ein starker Gegner)**, **Max-Pressure** (die Phase mit dem größten Druck, Schlange minus gewichtete Schlange der Folgestrecke) oder **Max-Queue** (nur die Schlangenlänge)? Und was sagt der Stabilitätsbeweis zu Max-Pressure zu, was nicht? Die Demo gibt vier Antworten aus Messreihen mit erfundenen Netzen; eine davon ist ein negativer Befund.

## Befunde und Korrekturen gegenüber dem Plan

Der Plan der Demo stützte sich auf Vormessungen mit eigenen Generatoren; hier ist alles mit dem Generator der Demo (Zufalls-Seeds 21661210 und 21761210, Zufallsgenerator SplitMix64) neu gemessen. Geändert gegenüber dem Plan:

* **Vorsprung gegen die abgestimmte Festzeit:** bei 50 und 60 % −12,8 ± 1,1 und −14,6 ± 1,7 s (Plan −11,4 und −13,0), **bei 70 % −10,3 ± 3,5 s (Plan −6,2 ± 2,8)**, bei **75 und 80 % nicht von null zu trennen** (−4,2 ± 3,8 und −4,0 ± 4,7 s, das Mittel bleibt bei etwa −4 s; der Plan hatte bei 80 % +0,4 ± 4,0). Max-Pressure wartet im Median 26 statt 21 bis 22 % kürzer (Verhältnis 0,74).
* **Gleichmäßige Nachfrage:** in dieser Netzmenge nur 6 von 24 Netzen (Plan 10). Bei 60 % −4,8 ± 3,7 s (Plan −9,9 ± 2,7: hier nicht von null zu trennen), bei 70 % +11,2 ± 8,1 s (Plan +1,8 ± 5,1): kein Vorsprung, aber bei 6 Netzen auch kein Nachteil, der sich von null trennen ließe.
* **Max-Queue gegen Max-Pressure:** gleiche Richtung wie im Plan, kleinere Beträge (+2,3 ± 0,5 bis +15,6 ± 3,6 s für Max-Pressure bei 50 bis 80 %; Plan +3,6 bis +19,3).
* **Stabilitätsgrenze der Festzeit 0,892 ± 0,006** (Plan 0,898); gepaart Max-Pressure abgestimmt minus Festzeit −0,023 ± 0,009 (Plan −0,029 ± 0,007). Max-Pressure mit Mindestgrün 60 s liegt mit 0,904 ± 0,009 auf der Höhe der abgestimmten Festzeit (gepaart +0,012 ± 0,011, höher in 10, gleich in 10, niedriger in 4 Netzen: nicht von null zu trennen).
* **Rand des Rasters:** der Zyklus 320 s wird bei 95 % in 3 von 24 Netzen gewählt (12 %; Plan 21 %); das Kriterium „unter 10 %“ hält damit nur bei 95 % nicht, Aussagen bei 95 % gelten „am Rand“.
* **Wechselverlust:** ohne Wechselverlust ist Max-Pressure bei 80 und 90 % in 12 von 12 Netzen stabil, bei 95 % in 11 von 12 (Plan 12 von 12). Der Satz „bis 95 %“ steht deshalb nicht mehr in der App.
* **Websters Plan** ist in 5 von 24 Netzen instabil (Plan 4); auf der jeweils ersten instabilen Stufe beheben drei einzelne Änderungen alle fünf, Mindestgrün 1 s keinen.

Zum Rückstau (Experiment 4, 24 andere Netze, Platz 30, 20 und 12 Fahrzeuge je innerer Strecke):

* **„Der Druck blockiert bei Platz 20 und 70 % mehr als Max-Queue“** ist nicht belegt: das Mittel liegt auf der Seite „Max-Pressure blockiert mehr“, ist aber von null nicht zu trennen (+880 ± 837 blockierte Bewegungsschritte je Stunde, unter 2 Standardfehlern, mehr in 14 von 24 Netzen, nicht in zwei Dritteln). Die Vormessung hatte +1718 ± 1176 (18 von 24).
* **Max-Pressure minus Max-Queue** bei 70 % ohne Platzgrenze +8,3 ± 1,7 s in der Rückstau-Netzmenge (Vormessung +14,2 ± 2,7); die Richtung stimmt, der Betrag nicht.
* **Zellen mit Dauerrückstau** (Platz 12 ab 70 %, Platz 20 bei 80 %) sind wie im Plan „nicht entscheidbar“; zusätzlich ist bei Platz 12 schon bei 60 % ein Fünftel der Netze für Max-Pressure instabil.
* **Blockierschutz:** Max-Queue mit Blockierschutz (MQB) senkt die blockierten Schritte auf rund ein Fünftel bis gut die Hälfte; der Wartezeit-Unterschied zu Max-Queue liegt in den Zellen mit mindestens 6 gemeinsam stabilen Netzen bei höchstens 0,8 s (Plan: höchstens 0,4 s).
* **Gewichte auf null begrenzt:** −2,1 ± 0,5 s gegen Max-Queue (Vormessung −1,8 ± 0,4); **auf den Platz normierter Druck:** +15,8 ± 2,4 s gegen Max-Queue bei Platz 30 und 50 % (Vormessung +20,4 ± 3,3).

## Modell

Store-and-forward nach Varaiya: ein Raster aus n × n Kreuzungen (n = 2 oder 3), Zeitschritt 1 s. Jede Zufahrt hat drei Bewegungen (geradeaus, links, rechts) mit **eigener Warteschlange** ohne Länge; vier Phasen je Kreuzung (Nord/Süd geradeaus und rechts, Ost/West geradeaus und rechts, Nord/Süd links, Ost/West links). Sättigungsfluss 0,5 Fahrzeuge je Sekunde je Bewegung, ganze Fahrzeuge: in jeder Grünsekunde wächst eine Gutschrift um 0,5, bei Rot fällt sie auf 0 zurück, also fahren in g Grünsekunden g ÷ 2 Fahrzeuge ab (ganzzahlig abgerundet). Jeder Phasenwechsel kostet l = 3 s Alles-Rot (Gesamtverlustzeit je Zyklus L = 4 · 3 = 12 s). Strecken zwischen den Kreuzungen sind ein Fließband mit 10, 12 oder 16 s Fahrzeit. Ankünfte sind Poisson-verteilt an den Rändern, die Abbiegeanteile sind je Netz fest. **Nenn-Kapazität (100 %)** ist der größte Nachfragefaktor, bei dem der am stärksten belastete Knoten Σ_Phasen max_Bewegung (Strom ÷ Sättigungsfluss) = 1 erreicht (die anderen Knoten liegen darunter), also ohne Wechselverlust; jede Steuerung mit Wechselkosten liegt dort darunter.

* **Max-Pressure:** alle g_min Sekunden gilt die Phase mit dem größten Druck, der Summe über ihre Bewegungen von (Schlange der Bewegung minus mit den Abbiegeanteilen gewichtete Schlange der Abnehmerstrecke); das Gewicht wird nicht auf null begrenzt. Gleichstand: laufende Phase behalten.
* **Max-Queue** ist eine **Arbeitsbezeichnung dieser Demo** für „die Phase mit der größten Summe der Warteschlangen“, ohne Abnehmerterm; in der Literatur heißt das Longest-Queue-First. Für eine einzelne Kreuzung, hinter der alle Strecken Ausgänge sind, ist die Regel bei gleichen Sättigungsflüssen dasselbe wie Max-Pressure und dort stabil (Varaiya, Arbeitspapier 2009, Abschnitt 3.1; ohne Wechselverlust); für Netze ist hier keine Zusage belegt.
* **Festzeit abgestimmt:** gemeinsamer Zyklus und Versatz zwischen den Kreuzungen, Grünzeiten im Verhältnis der Last; die Festzeit **kennt die Nachfrage** (Vorteil für sie). **Festzeit nach Webster:** Zykluszeit (1,5 L + 5) ÷ (1 − Y) statt Abstimmung.
* **Wartezeit je Fahrzeug** = mittlere Gesamtwarteschlange ÷ Zufluss (Little-Gesetz, ohne Fahrzeit auf den Strecken). **Stabil** heißt hier: Steigung der Gesamtwarteschlange (Regression ab 2400 s, Horizont 7200 s, Einschwingzeit 1200 s) höchstens 1 % des Zuflusses je Stunde: **eigene Operationalisierung**, das Original meint beschränkte mittlere Warteschlangen.

Formeln im 📐-Expander der App.

## Methodik

* **Netze:** 24 erfundene Netze der Hauptmessreihe (12 mal 2 × 2, 12 mal 3 × 3), Nachfragemuster gleichmäßig (6), Hauptrichtung (10) oder zufällig (8), Geradeausanteil 0,45 bis 0,8; 12 Netze für den Wechselverlust, 24 für Webster, 24 weitere für den Rückstau.
* **Abstimmung getrennt von Bewertung:** Mindestgrün (5, 8, 10, 15, 20, 30, 45, 60, 90 s) und Festzeit (Zyklus 32 bis 320 s, Versatz null oder diagonal) werden je Stufe auf 4 Kalibrier-Seeds gewählt und auf 4 anderen Mess-Seeds bewertet.
* **Gepaarte Vergleiche:** gemeinsame Zufallszahlen für alle Steuerungen; verglichen wird nur in Netzen, in denen beide Steuerungen stabil sind; Mittel ± Standardfehler über Netze; ein Netz zählt einmal. Zellen mit weniger als 6 gemeinsam stabilen Netzen heißen **nicht entscheidbar**, nicht Gleichstand.
* **Stabilitätsgrenze je Netz:** die größte Stufe, bis zu der alle Stufen stabil sind (50, 60, 70, 75, 80, 85, 90, 95 %; 0,45, wenn schon die kleinste Stufe instabil ist).
* **Eingefroren:** die Messreihen (`mxp_frozen.json`, Erzeuger `tools/mxp_make_tables.py`, Stichprobe per `--check`); live gerechnet wird ein einzelnes Netz.

## Befunde (gemessen, keine Behauptungen)

Alle Zahlen: Modell mit unbegrenztem Platz (außer Experiment 4), Wechselverlust 3 s, erfundene Netze, 4 Mess-Seeds je Netz; nachgerechnet in `tests/test_claims.py`.

| Frage | Befund | Test |
|---|---|---|
| Wartet Max-Pressure kürzer als die abgestimmte Festzeit? | Bei 50 % −12,8 ± 1,1 s (24 von 24 Netzen kürzer), bei 60 % −14,6 ± 1,7 s (22 von 24), bei 70 % −10,3 ± 3,5 s (20 von 24); bei 75 % −4,2 ± 3,8 und bei 80 % −4,0 ± 4,7 s: nicht von null zu trennen. Median-Verhältnis bei 50 und 60 % 0,74 (60 %: 52,2 gegen 66,8 s) | `test_max_pressure_gegen_abgestimmte_festzeit`, `test_vorsprung_nur_bis_70_prozent`, `test_median_verhaeltnis_und_absolute_wartezeiten` |
| Wartet Max-Queue kürzer? | Ja, in jeder Zelle mit mindestens 6 gemeinsam stabilen Netzen (50 bis 90 %): Max-Pressure minus Max-Queue +2,3 ± 0,5 (50 %), +4,0 ± 1,0 (60 %), +7,8 ± 2,0 (70 %), +15,6 ± 3,6 s (80 %); Max-Pressure ist nur in 0 bis 3 von 24 Netzen kürzer. Max-Queue minus Festzeit −15,1 bis −20,7 s. **Gilt für unbegrenzten Platz und den hier benutzten, nicht auf die Streckengröße normierten Druck.** | `test_max_pressure_gegen_max_queue`, `test_max_queue_gegen_abgestimmte_festzeit` |
| Unterscheidet sich das zwischen den Netzgruppen mit verschiedenem Nachfragemuster? | Bei 60 % wartet Max-Pressure in Hauptrichtung-Netzen (10) −17,4 ± 1,9 und in zufälligen (8) −18,6 ± 1,6 s kürzer, bei gleichmäßiger Nachfrage (6) −4,8 ± 3,7 s (nicht von null zu trennen); bei 70 % gleichmäßig +11,2 ± 8,1 s (Gegenfall, kein Vorsprung) | `test_nach_muster_60_und_70_prozent` |
| Wie viele Netze bleiben bei hoher Last stabil? | Bei 90 %: Max-Pressure 0,42, Max-Queue und Festzeit 0,75 der Netze; bei 95 % nur 1 von 24 (Max-Pressure); das Max-Pressure-Standardmindestgrün 10 s ist bei 80 % nur in 3 von 24 Netzen stabil | `test_stabile_anteile_bei_hoher_last` |
| Wie hoch liegt die Stabilitätsgrenze? | Max-Pressure mit Mindestgrün 10 s 0,752 ± 0,005, abgestimmt 0,869 ± 0,007, mit 60 s 0,904 ± 0,009; Festzeit abgestimmt 0,892 ± 0,006, nach Webster 0,833 ± 0,021, Max-Queue abgestimmt 0,892 ± 0,006; gepaart Max-Pressure abgestimmt minus Festzeit −0,023 ± 0,009 | `test_stabilitaetsgrenzen` |
| Welche Rolle spielt das Mindestgrün? | Rechenmarke g_min ÷ (g_min + l) für einen Wechsel in jedem Takt: 0,769 (10 s), 0,870 (20 s), 0,909 (30 s), 0,952 (60 s); die mittleren Grenzen liegen darunter (0,752 bei 10 s), aber sie werden nur auf den Stufen 50 bis 95 % bestimmt: bei 10 s sind 3 von 24 Netzen noch auf einer Stufe über der Marke stabil, 2 schon auf einer darunter instabil, bei 19 liegt die Marke zwischen zwei Stufen. Wechsel je Kreuzung und Stunde bei 70 %: 267 (10 s), 108 (30 s), 57 (60 s) | `test_rechenmarke_und_wechselrate`, `test_stabilitaetsgrenzen` |
| Was begrenzt: Wechselverlust oder Verfall der Gutschrift? | Zelle a (Mindestgrün 1 s, kein Wechselverlust, kein Verfall) und f (10 s, kein Wechselverlust) sind bei 95 % in 11 von 12 Netzen stabil, c und d (mit Wechselverlust) in keinem; d = e: bei Mindestgrün 10 s begrenzt der Wechselverlust, der Verfall ändert die Zahl stabiler Netze nicht (die mittlere Steigung ist mit Verfall um 0,003 bis 0,004 höher). Bei 100 % nur 5 von 12 (a, f), bei 105 % keins | `test_wechselverlust_anteile` |
| Warum fällt Websters Plan aus? | In 5 von 24 Netzen instabil bei einer Stufe von 60 bis 80 %; auf der jeweils ersten instabilen Stufe beheben die Formel mit L = 16 s, Zyklus ×1,25 oder Gutschrift ohne Verfall je alle 5, Mindestgrün 1 s keinen; auf allen Stufen stabil sind ohne Verfall 5, mit L = 16 s und mit Zyklus ×1,25 je 4; alle 5 haben Kapazität ÷ Last < 1 (notwendig, nicht hinreichend: bei 17 weiteren Netz-Stufen-Paaren mit Kapazität ÷ Last < 1 ist der Plan stabil) | `test_webster_ursache` |
| Ändert ein endlicher Platz die Rangfolge Max-Queue vor Max-Pressure? | Nein, in den entscheidbaren Zellen: Max-Pressure minus Max-Queue bei 70 % ohne Platzgrenze +8,3 ± 1,7 s, bei Platz 30 +8,3 ± 1,8 s (je 24 Netze), bei Platz 20 +7,6 ± 1,8 s (18 Netze); gepaart ändert der Platz den Abstand um 0,0 ± 0,1 und +0,3 ± 0,3 s. In keiner der 13 Zellen mit mindestens 6 gemeinsam stabilen Netzen schlägt Max-Pressure Max-Queue; 3 Zellen sind nicht entscheidbar (Platz 20 bei 80 %, Platz 12 bei 70 und 80 %) | `test_rueckstau_max_pressure_minus_max_queue`, `test_rueckstau_max_pressure_schlaegt_max_queue_nie`, `test_rueckstau_nicht_entscheidbare_zellen`, `test_rueckstau_platz_aendert_den_abstand_nicht` |
| Blockiert der Druck mehr Bewegungen? | Das Mittel liegt auf der Seite „Max-Pressure blockiert mehr“, ist aber von null nicht zu trennen: bei Platz 20 und 70 % 3601 gegen 2721 blockierte Bewegungsschritte je Stunde (Unterschied +880 ± 837, mehr in 14 von 24 Netzen) | `test_rueckstau_blockierung_bei_platz_20_und_70_prozent` |
| Was geschieht bei Dauerrückstau? | Platz 12 und 70 %: Max-Pressure in 4 %, Max-Queue in 12 %, Max-Queue mit Blockierschutz und Festzeit in 25 % der Netze stabil; Platz 20 bei 80 %: 8, 21, 33 und 38 % | `test_rueckstau_stabile_anteile_bei_dauerrueckstau`, `test_rueckstau_nullspalte_bei_platz_12` |
| Hilft der Blockierschutz? | Max-Queue mit Blockierschutz senkt die blockierten Schritte auf rund ein Fünftel bis gut die Hälfte (Platz 12, 60 %: 4614 gegen 9056; Platz 20, 70 %: 586 gegen 2721) bei −0,3 ± 0,1 bzw. −0,4 ± 0,2 s Wartezeit | `test_rueckstau_blockierschutz_halbiert_die_blockierung` |
| Woran liegt der Rückstand von Max-Pressure? | Am Gewicht, das negativ werden darf (bei 70 % ohne Platzgrenze gezeigt, mit einer eigenen Form „auf null begrenzt“): auf null begrenzt wartet es bei 70 % ohne Platzgrenze 2,1 ± 0,5 s kürzer als Max-Queue (22 von 24 Netzen) und 10,4 ± 1,9 s kürzer als Max-Pressure; auf den Platz normierter Druck ist schlechter: +15,8 ± 2,4 s (Platz 30, 50 %), +50,8 ± 9,6 s bei 70 % (19 Netze, nur 79 % der Netze stabil) | `test_rueckstau_begrenztes_gewicht_und_normierter_druck` |

Zusammen: **Ein Vorsprung von Max-Pressure gegen eine auf die Nachfrage abgestimmte Festzeit ist in diesem Modell bei 50 bis 70 % der Nenn-Kapazität nachweisbar; bei 75 bis 85 % ist er nicht von null zu trennen (das Mittel bleibt bei etwa −4 s), bei 90 % sind nur 7 und bei 95 % nur 1 Netz gemeinsam stabil; Max-Queue schlägt Max-Pressure bei unbegrenztem Platz in jeder Zelle mit mindestens 6 gemeinsam stabilen Netzen (50 bis 90 %); ein Stabilitätsbeweis sagt hier weniger zu, als sein Name hoffen lässt, weil Wechselverlust und Mindestgrün außerhalb seiner Voraussetzungen liegen.**

## Ehrliche Grenzen

* Erfundene Netze, 2 × 2 und 3 × 3, 24 Netze, 4 Mess-Seeds: Aussagen gelten für diese Netzmengen und Raster, nicht für echte Straßen, nicht für größere Netze und nicht für Beratung. Eine Verkehrsplanung ist das nicht.
* Max-Pressure schlägt die Festzeit nur **bei kleinem Mindestgrün (10 s oder je Stufe abgestimmt) und in diesem Lastbereich**; Max-Queue ist besser **für unbegrenzten Platz und den hier benutzten Druck**; wer „der Druckterm bringt nichts“ liest, muss beide Bedingungen mitlesen.
* „Stabil“ ist eine **eigene Operationalisierung** (Steigung ≤ 1 % des Zuflusses je Stunde); Zellen nahe 100 % Last schwanken stark (Tendenz, keine Zahl auf zwei Stellen); bei 95 % liegt die Festzeit am Rand des Rasters.
* Der Satz von Varaiya (hier nach seinem Arbeitspapier von 2009, Satz 2, und der Übersicht arXiv 2611.04029, die dafür die Zeitschriftenfassung von 2013 nennt) setzt unbegrenzten Platz, bekannte Abbiegeanteile und mittlere Sättigungsflüsse und je Zeitschritt beschränkte Zugänge voraus (Poisson-Ankünfte sind nicht beschränkt); Wechselverlust und Mindestgrün kommen dort nicht vor. Dass die gemessene Grenze unter der Nenn-Kapazität liegt, widerlegt den Satz deshalb nicht.
* Ungemessen: Spuren und Meter (die Platzgrenze ist eine Fahrzeugzahl je Strecke), Blockieren anderer Bewegungen (FIFO), wechselnde Abbiegeanteile, Fehlmessung der Warteschlangen, Netze über 3 × 3, Reisezeit statt Wartezeit.
* Die Formen für den Rückstau (normiert, mit Blockierschutz, auf null begrenzt) sind **eigene Anpassungen** an die Bewegungswarteschlangen dieser Demo; die Originale (Gregoire u. a. und andere) sind nicht nachgebaut, daraus folgt keine Aussage über sie.
* Nicht getestet: Browser, echter Mausklick, Linux-CI-Lauf vor dem Push (die Tests laufen mit AppTest und `pytest`).

## Tests

180 Tests, Laufzeit 53 s in einem Lauf (rechnerabhängig; AppTest und eine Live-Rechnung eingeschlossen).

* **Orakel** (`tests/test_oracle_simulation.py`, 19 Tests): eine unabhängige Zweitimplementierung in reinem Python (`tests/reference_sim.py`, eigene Geometrie, Schritt für Schritt) stimmt mit der numpy-Simulation exakt überein: Geometrie, Max-Pressure und Max-Queue in fünf Konfigurationen, Platzgrenze 3 und 6 mit blockierten Bewegungen, Wechselverlust 0 ohne Verfall der Gutschrift, Festzeitplan, ein Fall, in dem Druck und Schlangenlänge verschiedene Phasen wählen. Die Abbiegeanteile (0,5; 0,25; 0,25) sind exakt darstellbar, alle Druckwerte sind exakte Summen.
* **Handbeispiele und Netz** (`tests/test_handbeispiele.py` mit 10 und `tests/test_net.py` mit 23 Tests): Auslastung, Websters Zykluszeit (39,65 s, mit Mindestgrün 43 s), g ÷ 2 Fahrzeuge in g Grünsekunden, Durchsatz g_min ÷ (g_min + l) als Band an der Simulation, Gleichstand (laufende Phase bleibt), Druck 7,8 gegen 10, Platzgrenze 3 mit 3 auf der Strecke und 17 davor, Little in Summenform, Nenn-Kapazität einer Kreuzung gleich Sättigungsfluss ÷ 1,6.
* **Messreihen** (`tests/test_frozen.py`, 7 Tests): Aufbau der eingefrorenen Datei, Stichprobe neu gerechnet (`--check`), unveränderte Kopie des Zufallsgenerators, Erhaltung der Fahrzeuge (eingefahren = ausgefahren + wartend + auf der Strecke).
* **Claims** (`tests/test_claims.py`, 44 Tests): jede Zahl dieser README und der App-Texte über dieselben Auswertungsfunktionen wie die App, auch die Vorab-Kriterien (Vorsprung bis 70 %, Max-Queue vor Max-Pressure, Rand, Wechselverlust, Webster, Rückstau).
* **Verdikte** (`tests/test_verdicts.py`, 15 Tests): jede Schwelle und jede genannte Zahl an handgesetzten Daten, „nicht entscheidbar“ bei weniger als 6 Netzen, Randfälle.
* **Oberfläche** (`tests/test_app.py`, `tests/test_layout.py`, `tests/test_presets.py`, `tests/test_footer.py`, `tests/test_live.py`, `tests/test_runtime_imports.py`): jeder Button, jede Auswahl an ihren Rändern, jede Platz- und Lastzelle des Rückstau-Experiments, Presets, Permalink, fester Kopf, Footer, Live-Rechnung per Klick.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |
| `.gitignore` | venv, Caches, Streamlit-Secrets, Zwischenstände des Erzeugers |
| `.streamlit/config.toml` | Streamlit-Einstellungen (keine Nutzungsstatistik) |
| `app.py` | Streamlit-App: vier Experimente, Absatz zu Websters Plan, Stabilitätssatz, Grenzen, 📐-Expander |
| `modul_frisch.py` | Lädt geänderte Hilfsmodule nach einem Update der Streamlit Cloud neu |
| `mxp_constants.py` | Reglerwerte, feste Annahmen, Farben, Presets |
| `mxp_ctrl.py` | Steuerregeln: Max-Pressure, Max-Queue und Verwandte, Festzeitpläne, Websters Zykluszeit |
| `mxp_evaluation.py` | Einstellungen, Kennzahlen, Verdikte als reine Funktionen, Live-Rechnung eines Netzes |
| `mxp_frozen.json` | Eingefrorene Messreihen (Hauptreihe, Wechselverlust, Webster, Rückstau) |
| `mxp_layout.py` | Fester Kopf (Stylesheet) |
| `mxp_measure.py` | Raster, Abstimmung, Wartezeit, Stabilität, Mittel ± Standardfehler |
| `mxp_net.py` | Netz (Geometrie, Bewegungen, Abbiegeanteile, Nenn-Kapazität), Instanzgenerator, Ankünfte |
| `mxp_presets.py` | Permalink, Presets (Schnellstart in der Seitenleiste, aktives Preset hervorgehoben), Zufalls-Seed-Button |
| `mxp_rng.py` | Zufallsgenerator SplitMix64 (Kopie der Vorlage, Test auf unveränderte Kopie) |
| `mxp_sim.py` | Simulation: ein Stapel von Läufen Schritt für Schritt, Erhaltung der Fahrzeuge |
| `mxp_stats.py` | Auswertung der eingefrorenen Messreihen (gepaarte Vergleiche, Grenzen, Rückstau) |
| `mxp_visualization.py` | Plotly-Abbildungen (Achsen gesperrt) |
| `requirements-dev.txt` | Laufzeit plus pytest |
| `requirements.txt` | Laufzeit-Bibliotheken (ungepinnt) |
| `tools/mxp_make_tables.py` | Erzeuger der Messreihen und Stichprobenprüfung (`--check`) |
| `tests/` | Orakel mit unabhängiger Zweitimplementierung, Netz und Handbeispiele, Claims, Verdikte, Presets, Layout, AppTest, Footer, Laufzeit-Importe |

## Bewusst nicht umgesetzt

* **Lernende Ampeln (Reinforcement Learning):** kein Vergleich in dieser Demo; Verweis auf eine eigene Linie.
* **Spuren, Meter und Blockieren anderer Bewegungen:** der Platz ist eine Fahrzeugzahl je Strecke.
* **Originalformen der Rückstau-Varianten** (etwa Gregoire u. a.): nicht nachgebaut, nur eigene Anpassungen.
* **Netze über 3 × 3, wechselnde Abbiegeanteile, Fehlmessung der Warteschlangen:** nicht modelliert.
* **PDF-Export:** nicht vorgesehen; die Ergebnisse stehen in der App und in der README.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Neu erzeugen der Messreihen (Stunden): `python tools/mxp_make_tables.py --part main --first 0 --last 24` (ebenso `verlust`, `webster`, `rueckstau`), dann `--assemble`; `--check` rechnet eine Stichprobe nach.

Gebaut mit Streamlit, Plotly und NumPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
