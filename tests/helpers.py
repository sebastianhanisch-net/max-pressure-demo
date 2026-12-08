"""Hilfen für die Tests: kleine Netze mit exakt darstellbaren Abbiegeanteilen, Abbiegefolgen als Zählfeld, Umrechnung zwischen Netz und Referenz."""

import numpy as np

from mxp_net import Net

P_DYADISCH = (0.5, 0.25, 0.25)   # exakt in Binärdarstellung: alle Druckwerte sind exakte Summen, Gleichstände sind echte Gleichstände


def kleines_netz(n=2, tau=4, probs=P_DYADISCH, w=None):
    return Net(n, probs, w, tau)


def cum_aus_folgen(net: Net, folgen: dict, S: int):
    """cum [1, A, 3, S+1] aus Abbiegefolgen: folgen[a] ist eine Liste von 0/1/2 (Abbiegewahl des j-ten Fahrzeugs der Zufahrt a); wird zyklisch bis S verlängert."""
    cum = np.zeros((1, net.A, 3, S + 1), np.int32)
    for a in range(net.A):
        f = folgen[a]
        seq = np.array([f[j % len(f)] for j in range(S)])
        for k in range(3):
            cum[0, a, k, 1:] = np.cumsum(seq == k)
    return cum


def folgen_aus_cum(net: Net, cum, seed_row=0):
    """Umkehrung: die Abbiegefolge je Zufahrt, wie die Simulation sie aus cum liest."""
    S = cum.shape[3] - 1
    folgen = {}
    for a in range(net.A):
        diff = np.diff(cum[seed_row, a], axis=1)       # [3, S]
        folgen[a] = [int(np.argmax(diff[:, j])) for j in range(S)]
    return folgen


def zufahrt_von_index(net: Net, a: int):
    """(Zeile, Spalte, Seite) der Zufahrt a; Seite als Buchstabe in der Reihenfolge Norden, Osten, Süden, Westen."""
    node, d = divmod(a, 4)
    r, c = divmod(node, net.n)
    return r, c, "NOSW"[d]
