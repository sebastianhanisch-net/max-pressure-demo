"""Unabhängige Zweitimplementierung des Netzmodells in reinem Python (Schleifen, Wörterbücher, keine Vektorisierung, kein Import aus mxp_*).

Sie baut die Geometrie selbst auf (Himmelsrichtungen als Zeichen, Abbiegetabellen als Wörterbuch) und simuliert Schritt für Schritt dieselben Regeln wie `mxp_sim`:
Ankünfte, Phasenwahl alle g_min Sekunden (Max-Pressure oder Max-Queue, Gleichstand: laufende Phase behalten, sonst kleinste Nummer), Gutschrift +0,5 je Grünsekunde,
Rückstellung bei Rot, Platzgrenze (cap − Warteschlange − Fahrzeuge auf der Strecke am Schrittanfang), Fließband der Länge tau.
Die Tests vergleichen sie mit der numpy-Simulation Schritt für Schritt (Gesamtwarteschlange nach jedem Schritt, Wechselzahl, Abgänge)."""

from math import floor

NORD, OST, SUED, WEST = "N", "O", "S", "W"
SEITEN = (NORD, OST, SUED, WEST)                       # Reihenfolge der Zufahrten je Knoten, wie im Netz: 0 Norden, 1 Osten, 2 Süden, 3 Westen
FAHRTRICHTUNG = {NORD: SUED, OST: WEST, SUED: NORD, WEST: OST}   # wer von Norden her an die Kreuzung kommt, fährt nach Süden weiter
LINKS = {SUED: OST, OST: NORD, NORD: WEST, WEST: SUED}  # Linksabbiegen aus Fahrtrichtung
RECHTS = {SUED: WEST, WEST: NORD, NORD: OST, OST: SUED}
SCHRITT = {NORD: (-1, 0), SUED: (1, 0), OST: (0, 1), WEST: (0, -1)}
GEGENSEITE = {NORD: SUED, SUED: NORD, OST: WEST, WEST: OST}


def phase_von(seite, abbiegen):
    """0: Nord/Süd geradeaus und rechts, 1: Ost/West geradeaus und rechts, 2: Nord/Süd links, 3: Ost/West links."""
    nordsued = seite in (NORD, SUED)
    if abbiegen == 1:
        return 2 if nordsued else 3
    return 0 if nordsued else 1


def geometrie(n):
    """Rückgabe (ziel, rand): ziel[(r, c, seite, k)] = (r2, c2, seite2) der Abnehmerzufahrt oder None (Netz verlassen); rand = Liste der Randzufahrten (r, c, seite)
    in der Reihenfolge Zeile, Spalte, Seite."""
    ziel = {}
    rand = []
    for r in range(n):
        for c in range(n):
            for seite in SEITEN:
                for k in range(3):
                    kurs = FAHRTRICHTUNG[seite]
                    kurs = (kurs, LINKS[kurs], RECHTS[kurs])[k]
                    dr, dc = SCHRITT[kurs]
                    r2, c2 = r + dr, c + dc
                    ziel[(r, c, seite, k)] = (r2, c2, GEGENSEITE[kurs]) if 0 <= r2 < n and 0 <= c2 < n else None
                if {NORD: r == 0, SUED: r == n - 1, OST: c == n - 1, WEST: c == 0}[seite]:
                    rand.append((r, c, seite))
    return ziel, rand


def simuliere(n, p, tau, ankuenfte, abbiegefolgen, T, steuerung, g_min, lost=3, cap=None, plan=None, credit_reset=True):
    """Eine Simulation. ankuenfte[t][e]: Fahrzeuge je Schritt an der e-ten Randzufahrt; abbiegefolgen[(r, c, seite)]: Liste der Abbiegewahl 0/1/2 je Fahrzeug in
    Ankunftsreihenfolge an dieser Zufahrt; steuerung "mp", "mq" oder "ft" (dann plan[(r, c)] = (Zyklusliste mit Phase oder -1, Versatz)).
    Rückgabe dict: qs (Gesamtwarteschlange nach jedem Schritt), wechsel, ausgefahren, blockiert, eingefahren, schlangen, unterwegs."""
    ziel, rand = geometrie(n)
    knoten = [(r, c) for r in range(n) for c in range(n)]
    Q = {(r, c, s, k): 0 for r in range(n) for c in range(n) for s in SEITEN for k in range(3)}
    gut = {m: 0.0 for m in Q}
    band = {}                                           # Ankunftsschritt -> Liste Zufahrten
    n_gesehen = {(r, c, s): 0 for r in range(n) for c in range(n) for s in SEITEN}
    laufend = {kn: 0 for kn in knoten}
    rot = {kn: 0 for kn in knoten}
    gruen = {kn: 0 for kn in knoten}
    qs, wechsel, aus, blockiert, ein = [], 0, 0, 0, 0
    unterwegs = {(r, c, s): 0 for r in range(n) for c in range(n) for s in SEITEN}
    for t in range(T):
        neu = {}
        for zufahrt in band.pop(t, []):
            neu[zufahrt] = neu.get(zufahrt, 0) + 1
            unterwegs[zufahrt] -= 1
        for e, zufahrt in enumerate(rand):
            if ankuenfte[t][e]:
                neu[zufahrt] = neu.get(zufahrt, 0) + ankuenfte[t][e]
                ein += ankuenfte[t][e]
        for zufahrt, anzahl in neu.items():
            for _ in range(anzahl):
                k = abbiegefolgen[zufahrt][n_gesehen[zufahrt]]
                n_gesehen[zufahrt] += 1
                Q[zufahrt + (k,)] += 1
        phase = {}
        for kn in knoten:
            if steuerung == "ft":
                zyklus, versatz = plan[kn]
                phase[kn] = zyklus[(t - versatz) % len(zyklus)]
                continue
            if rot[kn] == 0 and gruen[kn] == 0:
                wert = [0.0] * 4
                for s in SEITEN:
                    for k in range(3):
                        w = Q[kn + (s, k)]
                        if steuerung == "mp":
                            z = ziel[kn + (s, k)]
                            if z is not None:
                                w -= sum(p[kk] * Q[z + (kk,)] for kk in range(3))
                        wert[phase_von(s, k)] += w
                bester = max(wert)
                if wert[laufend[kn]] >= bester:          # Gleichstand: laufende Phase behalten
                    neue = laufend[kn]
                else:
                    neue = wert.index(bester)            # sonst kleinste Nummer
                if neue != laufend[kn]:
                    wechsel += 1
                    rot[kn] = lost
                laufend[kn] = neue
                gruen[kn] = g_min
            phase[kn] = laufend[kn] if rot[kn] == 0 else -1
        platz = {}
        for kn in knoten:
            for s in SEITEN:
                z = kn + (s,)
                platz[z] = None if cap is None else cap - sum(Q[z + (k,)] for k in range(3)) - unterwegs[z]
        abfahrten = []
        for m in Q:
            kn = (m[0], m[1])
            if phase[kn] == phase_von(m[2], m[3]):
                gut[m] = min(gut[m] + 0.5, 1.5)
            else:
                gut[m] = 0.0 if credit_reset else min(gut[m], 1.5)
            wunsch = min(floor(gut[m] + 1e-9), Q[m])
            z = ziel[m]
            tat = wunsch
            if cap is not None and z is not None and z in platz:
                tat = min(wunsch, max(platz[z], 0))
                if tat < wunsch:
                    blockiert += 1
            gut[m] -= tat
            Q[m] -= tat
            abfahrten.append((m, tat))
        for m, tat in abfahrten:
            z = ziel[m]
            if z is None:
                aus += tat
            else:
                for _ in range(tat):
                    band.setdefault(t + tau, []).append(z)
                    unterwegs[z] += 1
        for kn in knoten:
            if steuerung != "ft":
                if phase[kn] != -1:
                    gruen[kn] -= 1
                else:
                    rot[kn] -= 1
        qs.append(sum(Q.values()))
    return dict(qs=qs, wechsel=wechsel, ausgefahren=aus, blockiert=blockiert, eingefahren=ein, schlangen=sum(Q.values()),
                unterwegs=sum(unterwegs.values()))
