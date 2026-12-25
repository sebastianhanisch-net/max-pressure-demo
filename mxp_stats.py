"""Auswertung der eingefrorenen Messreihen (`mxp_frozen.json`): Wartezeiten, Stabilität, gepaarte Vergleiche, Stabilitätsgrenzen, Wechselverlust, Webster-Ursache, Rückstau.

Alle Funktionen sind rein (Daten rein, Zahlen raus) und rechnen nur auf dem eingefrorenen Stand; die App und tests/test_claims.py benutzen dieselben Funktionen.
Zähleinheit: Wartezeit je Fahrzeug in s (Gesamtwarteschlange ÷ Zufluss, Little); je Netz zählt einmal (Mittel über die 4 Mess-Seeds); Mittel ± Standardfehler über Netze.

Steuerungsnamen in `main`: "mp10" = Max-Pressure mit festem Mindestgrün 10 s (ebenso mp5 … mp90, mq10 …), "mp_t"/"mq_t" = je Stufe auf den Kalibrier-Seeds abgestimmtes Mindestgrün,
"ftw" = Festzeit nach Websters Zykluszeit, "ftt" = Festzeit mit abgestimmtem Zyklus und Versatz (kennt die Nachfrage)."""

import json
from pathlib import Path

import numpy as np

from mxp_measure import STABIL_SCHWELLE, mean_se, stability_limit

FROZEN_PATH = Path(__file__).with_name("mxp_frozen.json")
MIN_N = 6   # Zellen mit weniger gemeinsam stabilen Netzen heißen „nicht entscheidbar“

STEUERUNG_NAMEN = {"mp_t": "Max-Pressure (abgestimmt)", "mq_t": "Max-Queue (abgestimmt)", "ftt": "Festzeit (abgestimmt)", "ftw": "Festzeit nach Webster",
                   "mp10": "Max-Pressure, g_min = 10 s", "mq10": "Max-Queue, g_min = 10 s"}
RUECK_NAMEN = {"mp": "Max-Pressure", "mq": "Max-Queue", "mqb": "Max-Queue mit Blockierschutz", "mpn": "Max-Pressure, auf den Platz normiert", "mpc": "Max-Pressure, Gewicht ≥ 0",
               "ftt": "Festzeit (abgestimmt)"}


def load_frozen(path: Path | None = None) -> dict:
    return json.loads((path or FROZEN_PATH).read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------------------------------------------ Hauptmessreihe
def levels_of(daten) -> list:
    return list(daten["main"][0]["levels"])


def stat(rec, name, li):
    """(mittlere Gesamtwarteschlange in Fz, mittlere Steigung in Fz/h) der Steuerung `name` bei Stufe li, Mittel über die Mess-Seeds."""
    if name in ("ftw", "ftt"):
        d = rec[name]
        return d["mq"][li], d["slope"][li]
    c, k = name[:2], name[2:]
    d = rec[c]
    if k == "_t":
        kk = d["choice"][li]
    else:
        kk = int(k)
    ik = rec["K"].index(kk)
    return d["mq"][ik][li], d["slope"][ik][li]


def wait(rec, name, li) -> float:
    return stat(rec, name, li)[0] / rec["lam"][li]


def is_stable(rec, name, li, th=STABIL_SCHWELLE) -> bool:
    return stat(rec, name, li)[1] / (rec["lam"][li] * 3600.0) <= th


def limit(rec, name, th=STABIL_SCHWELLE) -> float:
    return stability_limit([is_stable(rec, name, li, th) for li in range(len(rec["levels"]))], rec["levels"])


def netze(daten, muster=None, groesse=None):
    """Netze der Hauptmessreihe, optional nach Nachfragemuster („gleichmaessig“, „hauptrichtung“, „zufaellig“) und Größe (2 oder 3) gefiltert."""
    return [r for r in daten["main"] if (muster in (None, "alle") or r["kind"] == muster) and (groesse is None or r["n"] == groesse)]


def paired_wait(recs, a, b, li, th=STABIL_SCHWELLE):
    """Gepaarter Vergleich a − b (Wartezeit je Fahrzeug, s) in den Netzen, in denen BEIDE stabil sind. Rückgabe dict: n, von (Zahl der Netze), mean, se, a_besser,
    ratio_median, wait_a, wait_b; bei n < MIN_N steht entscheidbar = False."""
    ok = [r for r in recs if is_stable(r, a, li, th) and is_stable(r, b, li, th)]
    d = [wait(r, a, li) - wait(r, b, li) for r in ok]
    m, se = mean_se(d)
    return dict(n=len(ok), von=len(recs), mean=m, se=se, a_besser=int(sum(x < 0 for x in d)), entscheidbar=len(ok) >= MIN_N,
                ratio_median=float(np.median([wait(r, a, li) / wait(r, b, li) for r in ok])) if ok else float("nan"),
                wait_a=float(np.mean([wait(r, a, li) for r in ok])) if ok else float("nan"), wait_b=float(np.mean([wait(r, b, li) for r in ok])) if ok else float("nan"))


def share_stable(recs, name, li, th=STABIL_SCHWELLE) -> float:
    return float(np.mean([is_stable(r, name, li, th) for r in recs])) if recs else float("nan")


def limits(recs, name, th=STABIL_SCHWELLE):
    """(Mittel, Standardfehler, Liste) der Stabilitätsgrenzen je Netz."""
    lims = [limit(r, name, th) for r in recs]
    m, se = mean_se(lims)
    return m, se, lims


def paired_limit(recs, a, b):
    """Gepaarte Differenz der Stabilitätsgrenzen a − b: Mittel, Standardfehler, (a höher, gleich, niedriger)."""
    d = [limit(r, a) - limit(r, b) for r in recs]
    m, se = mean_se(d)
    return m, se, (sum(x > 1e-9 for x in d), sum(abs(x) <= 1e-9 for x in d), sum(x < -1e-9 for x in d))


def switch_rate(recs, K, li) -> float:
    """Phasenwechsel je Kreuzung und Stunde bei Max-Pressure mit festem Mindestgrün K und Stufe li (Mittel über Netze)."""
    return float(np.mean([r["mp"]["sw"][r["K"].index(K)][li] for r in recs]))


def raster_rand(recs, ctrl, li) -> float:
    """Anteil der Netze, deren abgestimmte Wahl am Rand des Rasters liegt (g_min 5 oder 90; Zyklus 32 oder 320)."""
    if ctrl in ("mp", "mq"):
        return float(np.mean([r[ctrl]["choice"][li] in (5, 90) for r in recs]))
    return float(np.mean([r["ftt"]["choice"][li][0] in (32, 320) for r in recs]))


def gewaehlte_K(recs, ctrl, li) -> dict:
    ch = [r[ctrl]["choice"][li] for r in recs]
    return {k: ch.count(k) for k in sorted(set(ch))}


# ------------------------------------------------------------------------------------------------------------------------------ Wechselverlust
def verlust_anteil(daten, ctrl, variante, li, th=STABIL_SCHWELLE) -> float:
    """Anteil der Netze, in denen Variante a bis f bei Stufe li stabil ist (Steigung ÷ Zufluss ≤ th)."""
    return float(np.mean([r[ctrl][variante][li] <= th for r in daten["verlust"]]))


def verlust_tabelle(daten, ctrl="mp"):
    return {v: [verlust_anteil(daten, ctrl, v, li) for li in range(len(daten["verlust"][0]["levels"]))] for v in daten["verlust"][0]["varianten"]}


# ------------------------------------------------------------------------------------------------------------------------------ Webster-Ursache
def webster_ursache(daten, th=STABIL_SCHWELLE):
    """Netze, in denen Websters Plan bei einer Stufe ≤ 80 % instabil ist, und was davon die Änderungen beheben (gleiche Seeds).
    Rückgabe: dict mit n_netze, n_instabil, behoben (Name → Zahl, gemessen auf der ersten instabilen Stufe), behoben_alle_stufen (Name → Zahl, auf allen Stufen stabil), statisch ({(statisch < 1, instabil): Zahl} über alle Netze und Stufen)."""
    behoben = {k: 0 for k in daten["webster"][0]["varianten"] if k != "Original"}
    alle_stufen = dict(behoben)
    n_inst = 0
    stat_tab = {(True, True): 0, (True, False): 0, (False, True): 0, (False, False): 0}
    for r in daten["webster"]:
        ergebnis = r["ergebnis"]
        orig = ergebnis["Original"]
        first = next((li for li, v in enumerate(orig["rel_slope"]) if v > th), None)
        for li, v in enumerate(orig["rel_slope"]):
            stat_tab[(orig["statisch"][li] < 1.0, v > th)] += 1
        if first is not None:
            n_inst += 1
            for k in behoben:
                behoben[k] += int(ergebnis[k]["rel_slope"][first] <= th)
                alle_stufen[k] += int(all(v <= th for v in ergebnis[k]["rel_slope"]))
    return dict(n_netze=len(daten["webster"]), n_instabil=n_inst, behoben=behoben, behoben_alle_stufen=alle_stufen, statisch=stat_tab)


# ------------------------------------------------------------------------------------------------------------------------------ Rückstau
def rueck_netze(daten):
    return daten["rueckstau"]


def rueck_stat(rec, cap, ctrl, li):
    """Werte der Steuerung ctrl bei Platz cap (None = unbegrenzt) und Stufe li: Wartezeit (s), stabil, blockierte Bewegungs-Schritte je Stunde, Anteil voller Strecken."""
    d = rec["caps"][str(cap)][ctrl]
    lam = rec["lam"][li]
    return dict(wait=d["mq"][li] / lam, stable=d["slope"][li] / (lam * 3600.0) <= STABIL_SCHWELLE, blocked=d["blocked"][li], full=d["full"][li], sw=d["sw"][li])


def rueck_paired(daten, cap, li, a, b, cap_b=None):
    """Gepaarter Vergleich der Wartezeit a − b in den Netzen, in denen beide stabil sind (a bei Platz cap, b bei Platz cap_b, Standard cap). Wie `paired_wait`, mit
    Sieg-Regel: Sieg von a, wenn Mittel < 0 mit Betrag > 2 SE und a kürzer in mindestens 2/3 der n Netze (n ≥ 6); Niederlage entsprechend umgekehrt."""
    cap_b = cap if cap_b is None else cap_b
    recs = rueck_netze(daten)
    ok, d = [], []
    for r in recs:
        sa, sb = rueck_stat(r, cap, a, li), rueck_stat(r, cap_b, b, li)
        if sa["stable"] and sb["stable"]:
            ok.append(r)
            d.append(sa["wait"] - sb["wait"])
    m, se = mean_se(d)
    n = len(ok)
    besser = int(sum(x < 0 for x in d))
    if n < MIN_N:
        urteil = "nicht entscheidbar"
    elif m < 0 and abs(m) > 2 * se and besser >= 2 * n / 3:
        urteil = "Sieg"
    elif m > 0 and abs(m) > 2 * se and (n - besser) >= 2 * n / 3:
        urteil = "Niederlage"
    else:
        urteil = "kein Unterschied"
    return dict(n=n, mean=m, se=se, a_besser=besser, urteil=urteil)


def rueck_platzeffekt(daten, cap, li, a, b):
    """Wirkung der Platzgrenze auf den Abstand a − b (Wartezeit, s): gepaarte Differenz (Abstand bei Platz cap) − (Abstand ohne Platzgrenze) in den Netzen, in denen
    alle vier Läufe stabil sind. Rückgabe n, mean, se (bei n < 2 ist se nan); ohne Platzgrenze (cap None) steht n = 0."""
    if cap is None:
        return dict(n=0, mean=float("nan"), se=float("nan"))
    d = []
    for r in rueck_netze(daten):
        a1, b1, a0, b0 = rueck_stat(r, cap, a, li), rueck_stat(r, cap, b, li), rueck_stat(r, None, a, li), rueck_stat(r, None, b, li)
        if all(x["stable"] for x in (a1, b1, a0, b0)):
            d.append((a1["wait"] - b1["wait"]) - (a0["wait"] - b0["wait"]))
    m, se = mean_se(d)
    return dict(n=len(d), mean=m, se=se)


def rueck_stabilitaetssieg(daten, cap, li, a, b):
    """(b, c): Netze, in denen nur a stabil ist, und Netze, in denen nur b stabil ist. Stabilitätssieg von a, wenn b − c ≥ 3."""
    nur_a = nur_b = 0
    for r in rueck_netze(daten):
        sa, sb = rueck_stat(r, cap, a, li)["stable"], rueck_stat(r, cap, b, li)["stable"]
        nur_a += sa and not sb
        nur_b += sb and not sa
    return int(nur_a), int(nur_b)


def rueck_anteil_stabil(daten, cap, li, ctrl) -> float:
    return float(np.mean([rueck_stat(r, cap, ctrl, li)["stable"] for r in rueck_netze(daten)]))


def rueck_mittel(daten, cap, li, ctrl, feld):
    """Mittel ± Standardfehler eines Feldes (blocked, full, wait) über alle Netze, ohne Rücksicht auf Stabilität."""
    return mean_se([rueck_stat(r, cap, ctrl, li)[feld] for r in rueck_netze(daten)])


def rueck_blockiert_vergleich(daten, cap, li, a="mp", b="mq"):
    """Blockierte Schritte je Stunde a − b über alle Netze: Mittel, Standardfehler, Zahl der Netze mit a > b."""
    d = [rueck_stat(r, cap, a, li)["blocked"] - rueck_stat(r, cap, b, li)["blocked"] for r in rueck_netze(daten)]
    m, se = mean_se(d)
    return m, se, int(sum(x > 0 for x in d)), len(d)
