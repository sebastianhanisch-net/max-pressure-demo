"""Steuerregeln: Phasenwahl nach Druck (Max-Pressure), nach Schlangenlänge (Max-Queue) und die Festzeitpläne (Websters Zykluszeit, abgestimmter Zyklus).

Max-Pressure (MP): Gewicht einer Bewegung = ihre Warteschlange minus die mit den Abbiegeanteilen gewichtete Gesamtwarteschlange der Abnehmerstrecke
(0 beim Verlassen des Netzes); Phasendruck = Summe der Gewichte der Bewegungen der Phase (der Sättigungsfluss ist überall gleich und fällt heraus).
Das Gewicht wird nicht auf null begrenzt. Max-Queue (MQ, Arbeitsbezeichnung dieser Demo; in der Literatur „Longest-Queue-First“): Phasendruck = Summe der
Warteschlangen, ohne Abnehmerterm. Alle g_min Sekunden wird die Phase mit dem größten Wert gewählt; Gleichstand: die laufende Phase behalten, sonst die
mit der kleinsten Nummer. Ein Wechsel kostet l = 3 s Alles-Rot.

Zusatzformen für das Experiment Rückstau (eigene Anpassungen an Bewegungswarteschlangen, keine nachgebauten Originalformen):
 mqb: Max-Queue ohne die Bewegungen, deren Abnehmerstrecke voll ist (kein Platz mehr, Ausgänge zählen immer);
 mpn: Druck auf den Platz normiert: Q_m / (cap · s_m) minus Q_b / cap (s_m Abbiegeanteil);
 mpc: wie MP, aber das Gewicht jeder Bewegung auf mindestens 0 begrenzt."""

import numpy as np

from mxp_net import LOST, NPH, Net

STEUERUNGEN = ("mp", "mq", "mqb", "mpn", "mpc")


def phase_scores(net: Net, ctrl: str, Q, infl, cap):
    """Phasenwerte [B, N, NPH]. Q [B, A, 3] Warteschlangen je Bewegung, infl [B, A] Fahrzeuge auf der Strecke (Fließband), cap Platz je innerer Strecke oder None."""
    B = Q.shape[0]
    A, M, N = net.A, net.M, net.N
    Qm = Q.reshape(B, M)
    out_safe = np.where(net.out >= 0, net.out, 0)
    isexit = net.is_exit
    p = net.p
    PM = np.zeros((M, N * NPH))
    PM[np.arange(M), net.move_node * NPH + net.move_phase] = 1.0
    if ctrl == "mq":
        w = Qm
    elif ctrl in ("mp", "mpc"):
        p_arc = np.tile(p, A).reshape(A, 3)
        Qw = (Q * p_arc[None]).sum(axis=2)
        w = Qm - np.where(isexit[None, :], 0.0, Qw[:, out_safe])
        if ctrl == "mpc":
            w = np.maximum(w, 0.0)
    elif ctrl == "mqb":
        if cap is None:
            raise ValueError("mqb braucht eine Platzgrenze")
        is_entry = np.zeros(A, bool)
        is_entry[net.entry_arcs] = True
        free = cap - Q.sum(axis=2) - infl
        free = np.where(is_entry[None, :], 1e9, free)
        ok = np.where(isexit[None, :], True, free[:, out_safe] > 0)
        w = Qm * ok
    elif ctrl == "mpn":
        if cap is None:
            raise ValueError("mpn braucht eine Platzgrenze")
        Qtot = Q.sum(axis=2)
        up = Qm / (cap * p[net.move_turn])[None, :]
        down = np.where(isexit[None, :], 0.0, Qtot[:, out_safe] / cap)
        w = up - down
    else:
        raise ValueError(ctrl)
    return (w @ PM).reshape(B, N, NPH)


def choose_phase(scores, cur):
    """Neue Phase je Knoten aus den Phasenwerten [B, N, NPH] und der laufenden Phase cur [B, N]: größter Wert; Gleichstand: laufende Phase behalten,
    sonst kleinste Nummer (deterministisch; die Bonus-Terme sind weit kleiner als jeder echte Abstand der Werte)."""
    s = scores + 1e-6 * (np.arange(NPH)[None, None, :] == cur[:, :, None]) - 1e-9 * np.arange(NPH)[None, None, :]
    return np.argmax(s, axis=2)


def webster_cycle(net: Net, alpha, cap=150, floor=32):
    """Websters Zykluszeit je Knoten C = (1,5 L + 5) / (1 − Y) mit L = P · l = 12 s; bei Y ≥ 0,9 der Deckel `cap`; auf [floor, cap] begrenzt."""
    y = net.flow_ratios(alpha)
    Y = y.sum(axis=1)
    L = NPH * LOST
    C = np.where(Y < 0.9, (1.5 * L + 5) / np.maximum(1 - Y, 1e-9), cap)
    return np.clip(C, floor, cap), Y


def fixed_schedule(net: Net, alpha, C_node, offsets, lost=LOST, gmin=5):
    """Festzeitplan: Grünzeiten proportional zu den kritischen Verhältnissen y (Nachfrage bekannt: Vorteil für die Festzeit), mindestens gmin s,
    dahinter je Phase `lost` s Alles-Rot. Rückgabe sched [N, Cmax] (Phase oder −1), Zykluslängen Cn [N], Versatz off [N]."""
    y = net.flow_ratios(alpha)
    Cn = np.zeros(net.N, int)
    plans = []
    for node in range(net.N):
        C = float(C_node[node]) if np.ndim(C_node) else float(C_node)
        yy = np.maximum(y[node], 1e-6)
        g = np.maximum(gmin, np.round((C - NPH * lost) * yy / yy.sum())).astype(int)
        plan = []
        for ph in range(NPH):
            plan += [ph] * g[ph] + [-1] * lost
        plans.append(plan)
        Cn[node] = len(plan)
    Cmax = Cn.max()
    sched = -np.ones((net.N, Cmax), int)
    for node, plan in enumerate(plans):
        sched[node, :len(plan)] = plan
    return sched, Cn, np.asarray(offsets, int)


def stack_plans(net: Net, scs, Cns, ofs):
    """Mehrere Pläne (je ein Element des Stapels) auf gemeinsame Länge bringen: sched [B, N, Cmax], Cn [B, N], off [B, N]."""
    Cm = max(s.shape[1] for s in scs)
    S = -np.ones((len(scs), net.N, Cm), int)
    for k, s in enumerate(scs):
        S[k, :, :s.shape[1]] = s
    return S, np.array(Cns), np.array(ofs)


def offsets_for(net: Net, kind: str):
    """Versatz der Festzeitpläne: „zero“ alle Knoten gleichzeitig, „diag“ diagonal (Knoten (Zeile + Spalte) · Fahrzeit versetzt, eine grüne Welle)."""
    n = net.n
    if kind == "zero":
        return np.zeros(net.N, int)
    return np.array([((nd // n + nd % n) * net.tau) for nd in range(net.N)])
