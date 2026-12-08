"""Das Netz: Kreuzungsraster, Bewegungen, Nachfrage, Netzgenerator und der Zufallsstrom (Store-and-forward-Modell nach Varaiya, ein Zeitschritt = 1 s).

Aufbau: n × n Kreuzungen. Je Kreuzung 4 Zufahrten (Norden, Osten, Süden, Westen), je Zufahrt 3 Bewegungen (geradeaus, links, rechts) mit eigener
Warteschlange, 4 Phasen (0: Nord/Süd geradeaus und rechts, 1: Ost/West geradeaus und rechts, 2: Nord/Süd links, 3: Ost/West links). Sättigungsfluss je
Bewegung S = 0,5 Fz/s. Abbiegeanteile fest je Netz, Ankünfte Poisson an den Rändern. Alle Daten sind erfunden.

Nenn-Kapazität (100 %): größter Nachfragefaktor, bei dem der am stärksten belastete Knoten Σ_Phasen max_Bewegung f / S = 1 erreicht (die anderen Knoten liegen darunter), also bei Verlustzeit null.

Unabhängige Nachrechnungen stehen in tests/ (reine Python-Simulation `tests/reference_sim.py`, Handrechnung `tests/test_net.py`)."""

import numpy as np

from mxp_rng import MASK, SplitMix64

S_SAT = 0.5      # Sättigungsfluss je Bewegung, Fz/s (= 1800 Fz/h)
LOST = 3         # Verlustzeit je Phasenwechsel l (Alles-Rot), s
NPH = 4          # Phasen je Kreuzung P
SIDES = ("Norden", "Osten", "Süden", "Westen")
TURNS = ("geradeaus", "links", "rechts")
MUSTER = ("gleichmaessig", "hauptrichtung", "zufaellig")
MUSTER_NAMEN = {"gleichmaessig": "gleichmäßig", "hauptrichtung": "Hauptrichtung", "zufaellig": "zufällig"}


def uniform(sm: SplitMix64, lo: float, hi: float) -> float:
    return lo + (hi - lo) * sm.random()


def randint(sm: SplitMix64, lo: int, hi: int) -> int:
    """Gleichverteilt in lo..hi (beide inklusive)."""
    return lo + sm.below(hi - lo + 1)


def np_rng(*labels: int) -> np.random.Generator:
    """numpy-Generator, dessen Anfangszustand nur aus SplitMix64 und den Marken folgt (kein hash())."""
    sm = SplitMix64(0x1234ABCD)
    for lab in labels:
        sm = SplitMix64(sm.next_u64() ^ (int(lab) & MASK))
    return np.random.default_rng(sm.next_u64())


class Net:
    """Knoten r*n+c; Zufahrt a = Knoten*4 + Seite (0 Norden, 1 Osten, 2 Süden, 3 Westen); Bewegung m = a*3 + k (0 geradeaus, 1 links, 2 rechts).

    `out[m]` ist die Abnehmerstrecke (Zufahrt des nächsten Knotens) oder -1 beim Verlassen des Netzes. `tau` ist die Fahrzeit auf den inneren Strecken in s."""

    def __init__(self, n, probs=(0.6, 0.2, 0.2), w_entry=None, tau=12):
        self.n, self.tau, self.N = n, tau, n * n
        self.A, self.M = 4 * self.N, 12 * self.N
        self.p = np.array(probs, float)
        assert abs(self.p.sum() - 1) < 1e-12
        ent = []
        for r in range(n):
            for c in range(n):
                for d in range(4):
                    if (d == 0 and r == 0) or (d == 2 and r == n - 1) or (d == 1 and c == n - 1) or (d == 3 and c == 0):
                        ent.append((r * n + c) * 4 + d)
        self.entry_arcs = np.array(ent)
        self.E = len(ent)
        self.w_entry = np.ones(self.E) if w_entry is None else np.asarray(w_entry, float)
        out = -np.ones(self.M, dtype=int)
        mph = np.zeros(self.M, dtype=int)
        dr = {0: (-1, 0), 1: (0, 1), 2: (1, 0), 3: (0, -1)}
        for node in range(self.N):
            r, c = divmod(node, n)
            for d in range(4):
                a = node * 4 + d
                h = (d + 2) % 4                                 # geradeaus: gegenüberliegende Seite
                for k in range(3):
                    m = a * 3 + k
                    h2 = [h, (h + 3) % 4, (h + 1) % 4][k]
                    rr, cc = r + dr[h2][0], c + dr[h2][1]
                    if 0 <= rr < n and 0 <= cc < n:
                        out[m] = (rr * n + cc) * 4 + (h2 + 2) % 4
                    ns = d in (0, 2)
                    mph[m] = (2 if ns else 3) if k == 1 else (0 if ns else 1)
        self.out, self.move_phase = out, mph
        self.move_node = np.arange(self.M) // 12
        self.is_exit = out < 0
        self.Route = np.zeros((self.M, self.A))
        for m in range(self.M):
            if out[m] >= 0:
                self.Route[m, out[m]] = 1.0
        self.move_turn = np.tile(np.arange(3), self.A)
        self.move_arc = np.arange(self.M) // 3
        P = np.zeros((self.A, self.A))
        for m in range(self.M):
            if out[m] >= 0:
                P[m // 3, out[m]] += self.p[m % 3]
        lam = np.zeros(self.A)
        lam[self.entry_arcs] = self.w_entry
        F = np.linalg.solve(np.eye(self.A) - P.T, lam)          # Strom je Zufahrt bei Einheitszufluss
        self.F_unit = F
        fm = F[self.move_arc] * self.p[self.move_turn]
        Y = np.zeros(self.N)
        for node in range(self.N):
            for ph in range(NPH):
                sel = (self.move_node == node) & (self.move_phase == ph)
                Y[node] += fm[sel].max() / S_SAT
        self.alpha_star = 1.0 / Y.max()                          # Nenn-Kapazität: Faktor auf den Einheitszufluss
        self.lam0 = lam * self.alpha_star                        # Zufluss je Randzufahrt bei 100 % (Fz/s)
        self.f0 = fm * self.alpha_star                           # Strom je Bewegung bei 100 % (Fz/s)
        self.Y0 = Y * self.alpha_star                            # Auslastung je Knoten bei 100 % (Verlustzeit null)

    def flow_ratios(self, alpha):
        """Kritische Verhältnisse y [Knoten, Phase] bei Nachfrage alpha (Anteil der Nenn-Kapazität): größte Last / Sättigungsfluss."""
        y = np.zeros((self.N, NPH))
        for node in range(self.N):
            for ph in range(NPH):
                sel = (self.move_node == node) & (self.move_phase == ph)
                y[node, ph] = alpha * self.f0[sel].max() / S_SAT
        return y

    def inflow(self, alpha):
        """Gesamtzufluss ins Netz in Fz/s bei Nachfrage alpha."""
        return float(self.lam0[self.entry_arcs].sum() * alpha)


def draw_instance(sm: SplitMix64, n: int, kind: str | None = None):
    """Ein Netz aus dem Zufallsstrom: Geradeausanteil 0,45 bis 0,8; Linksanteil 30 bis 70 % des Rests; Fahrzeit 10, 12 oder 16 s;
    Nachfragemuster gleichmäßig / Hauptrichtung (Ost/West-Ränder Faktor 2 bis 4) / zufällig (Faktor 0,3 bis 1,7 je Rand).
    Die Ziehungen stehen immer in derselben Reihenfolge; `kind` überschreibt nur das gezogene Muster."""
    pT = uniform(sm, 0.45, 0.8)
    pL = (1 - pT) * uniform(sm, 0.3, 0.7)
    pR = 1 - pT - pL
    tau = (10, 12, 16)[randint(sm, 0, 2)]
    drawn = MUSTER[randint(sm, 0, 2)]
    ratio = uniform(sm, 2.0, 4.0)
    kind = drawn if kind is None else kind
    probs = (pT, pL, pR)
    net0 = Net(n, probs, tau=tau)
    w = np.ones(net0.E)
    for e, a in enumerate(net0.entry_arcs):
        d = a % 4
        if kind == "hauptrichtung":
            w[e] = ratio if d in (1, 3) else 1.0
        elif kind == "zufaellig":
            w[e] = uniform(sm, 0.3, 1.7)
    return n, probs, tau, kind, w


def make_instance(i: int, sm: SplitMix64):
    """Netz i der Messreihen: gerade i = 2×2, ungerade i = 3×3 (so liegen in jeder Vierergruppe zwei von jeder Größe)."""
    return draw_instance(sm, 2 if i % 2 == 0 else 3)


def make_arrivals(net: Net, seed_ids, alphas, sidx, T, amax=1.1, J=6, tag=0):
    """Ankünfte [T, B, E]: je Seed ein gemeinsamer Poisson-Strom mit der Rate bei amax, für Nachfrage alpha ausgedünnt (gepaart: ein niedrigerer
    Wert enthält nur Ankünfte des höheren). Höchstens J Fahrzeuge je Schritt und Rand."""
    Nmax = np.zeros((T, len(seed_ids), net.E), int)
    U = np.zeros((T, len(seed_ids), net.E, J))
    for si, sd in enumerate(seed_ids):
        rng = np_rng(9001, tag, sd)
        Nmax[:, si, :] = rng.poisson(net.lam0[net.entry_arcs] * amax, size=(T, net.E))
        U[:, si, :, :] = rng.random(size=(T, net.E, J))
    Nmax = np.minimum(Nmax, J)
    B = len(alphas)
    thr = (np.asarray(alphas) / amax)[None, :, None]
    sidx = np.asarray(sidx)
    arr = np.zeros((T, B, net.E), np.int32)
    for j in range(J):
        arr += ((j < Nmax[:, sidx, :]) & (U[:, :, :, j][:, sidx, :] < thr)).astype(np.int32)
    return arr


def make_turn_cum(net: Net, seed_ids, T, amax=1.1, tag=0):
    """Abbiegefolgen vorab gezogen: cum[seed, Zufahrt, Bewegung, j] = wie viele der ersten j Fahrzeuge dieser Zufahrt Bewegung k nehmen.
    Das j-te Fahrzeug einer Zufahrt hat dasselbe Ziel in jedem Lauf desselben Seeds (gemeinsame Zufallszahlen)."""
    Fmax = net.F_unit * net.alpha_star * amax
    S = int(1.6 * Fmax.max() * T) + 400
    cum = np.zeros((len(seed_ids), net.A, 3, S + 1), np.int32)
    for si, sd in enumerate(seed_ids):
        rng = np_rng(9002, tag, sd)
        turn = rng.choice(3, size=(net.A, S), p=net.p)
        for k in range(3):
            cum[si, :, k, 1:] = np.cumsum(turn == k, axis=1)
    return cum
