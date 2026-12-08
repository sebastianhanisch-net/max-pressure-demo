"""Die Simulation: ein Zeitschritt (1 s) für einen Stapel unabhängiger Läufe (numpy, vektorisiert über den Stapel).

Ein Schritt in dieser Reihenfolge: (1) Fahrzeuge vom Fließband der Strecken und neue Ankünfte kommen in die Warteschlangen ihrer Bewegung (Abbiegeziel aus der
vorab gezogenen Folge); (2) die Steuerung wählt die Phase (Max-Pressure/Max-Queue alle g_min s, Festzeit nach Plan); (3) Gutschrift: in jeder Grünsekunde
+0,5 (Sättigungsfluss 0,5 Fz/s), bei Rot zurück auf 0, es fährt ab, was ganzzahlig in der Gutschrift steckt (in g Grünsekunden also g ÷ 2 Fahrzeuge); (4) mit
Platzgrenze fährt höchstens ab, was die Abnehmerstrecke noch aufnimmt (Platz = cap − Warteschlange − Fahrzeuge auf der Strecke, am Schrittanfang; Randzufahrten
unbegrenzt); (5) Abgefahrene kommen aufs Fließband (Fahrzeit tau) oder verlassen das Netz.

Erhaltung (in jedem Lauf prüfbar): eingefahren = ausgefahren + in Schlangen + auf dem Fließband.

`credit_reset=False` lässt die Gutschrift bei Rot stehen (kein Anlaufverlust der ganzzahligen Abfahrt); nur für die Messung „Wechselverlust und Verfall getrennt“."""

import numpy as np

from mxp_ctrl import choose_phase, phase_scores
from mxp_net import LOST, S_SAT, Net


def run_batch(net: Net, ctrl, sidx, aidx, arr, cum, T, Kv=None, sched=None, Cn=None, off=None, lost=LOST, cap=None, warm=1200, credit_reset=True):
    """B Läufe gleichzeitig. arr [T, B0, E] (Spalte aidx[b] gehört zu Lauf b), cum [Nseeds, A, 3, S+1] (Zeile sidx[b] gehört zu Lauf b), Kv [B] Mindestgrün
    (nur Max-Pressure und Verwandte), sched/Cn/off für ctrl == "ft" (Festzeit; je Lauf ein Plan). Rückgabe: dict mit qs [T, B] (Gesamtwarteschlange nach
    jedem Schritt), entered, exited, queued, inflight, switches, blocked (Bewegungs-Schritte mit Platzmangel), full (Anteil der Schritte ab `warm`, in denen
    eine innere Strecke voll war, gemittelt über die inneren Strecken)."""
    sidx = np.asarray(sidx)
    aidx = np.asarray(aidx)
    B = len(sidx)
    A, M, N = net.A, net.M, net.N
    Q = np.zeros((B, A, 3))
    credit = np.zeros((B, M))
    pipe = np.zeros((net.tau, B, A))
    infl = np.zeros((B, A))
    cur = np.zeros((B, N), int)
    tm_red = np.zeros((B, N), int)
    tm_green = np.zeros((B, N), int)
    ptr = np.zeros((B, A), np.int64)
    ent_idx = net.entry_arcs
    ar_A = np.arange(A)
    ks = np.arange(3)
    moves_node = net.move_node
    mphase = net.move_phase
    out_safe = np.where(net.out >= 0, net.out, 0)
    isexit = net.is_exit
    is_entry_arc = np.zeros(A, bool)
    is_entry_arc[ent_idx] = True
    qs = np.zeros((T, B))
    entered = np.zeros(B)
    exited = np.zeros(B)
    switches = np.zeros(B)
    blocked = np.zeros(B)
    fullc = np.zeros(B)
    n_inner = int((~is_entry_arc).sum())
    if ctrl != "ft":
        Kcol = np.asarray(Kv, int)[:, None]
    else:
        bidx = np.arange(B)
    for t in range(T):
        a_now = pipe[t % net.tau].copy()
        pipe[t % net.tau] = 0.0
        infl -= a_now
        ar_t = arr[t][aidx]
        a_now[:, ent_idx] += ar_t
        entered += ar_t.sum(axis=1)
        n_new = a_now.astype(np.int64)
        lo = ptr
        hi = ptr + n_new
        c_hi = cum[sidx[:, None, None], ar_A[None, :, None], ks[None, None, :], hi[:, :, None]]
        c_lo = cum[sidx[:, None, None], ar_A[None, :, None], ks[None, None, :], lo[:, :, None]]
        Q += (c_hi - c_lo)
        ptr = hi
        Qm = Q.reshape(B, M)
        if ctrl != "ft":
            PP = phase_scores(net, ctrl, Q, infl, cap)
            decide = (tm_red == 0) & (tm_green == 0)
            newph = choose_phase(PP, cur)
            sw = decide & (newph != cur)
            switches += sw.sum(axis=1)
            cur = np.where(decide, newph, cur)
            tm_red = np.where(sw, lost, tm_red)
            tm_green = np.where(decide, Kcol, tm_green)
            active = tm_red == 0
            ph_act = np.where(active, cur, -1)
        else:
            idx = (t - off) % Cn
            ph_act = sched[bidx[:, None], np.arange(N)[None, :], idx]
            active = ph_act >= 0
        g = mphase[None, :] == ph_act[:, moves_node]
        if credit_reset:
            credit = np.where(g, np.minimum(credit + S_SAT, 1.5), 0.0)
        else:
            credit = np.where(g, np.minimum(credit + S_SAT, 1.5), np.minimum(credit, 1.5))
        want = np.minimum(np.floor(credit + 1e-9), Qm)
        serve = want
        if cap is not None:
            free = cap - Q.sum(axis=2) - infl
            if t >= warm:
                fullc += ((free <= 0) & (~is_entry_arc)[None, :]).sum(axis=1)
            free = np.where(is_entry_arc[None, :], 1e9, free)
            free_m = np.where(isexit[None, :], 1e9, np.maximum(free[:, out_safe], 0.0))
            serve = np.minimum(want, free_m)
            blocked += (serve < want).sum(axis=1)
        credit -= serve
        Q -= serve.reshape(B, A, 3)
        routed = serve @ net.Route
        pipe[t % net.tau] += routed
        infl += routed
        exited += (serve * isexit[None, :]).sum(axis=1)
        if ctrl != "ft":
            tm_green = np.where(active, tm_green - 1, tm_green)
            tm_red = np.where(~active, tm_red - 1, tm_red)
        qs[t] = Q.sum(axis=(1, 2))
    inflight = pipe.sum(axis=(0, 2))
    return dict(qs=qs, entered=entered, exited=exited, queued=Q.sum(axis=(1, 2)), inflight=inflight, switches=switches, blocked=blocked,
                full=fullc / (max(n_inner, 1) * max(T - warm, 1)))


def batch_stats(res, T, warm, slope_from):
    """Je Lauf: mittlere Gesamtwarteschlange nach dem Einschwingen (Fz) und Steigung der Gesamtwarteschlange ab `slope_from` (Fz/h, Regression)."""
    q = res["qs"]
    mq = q[warm:].mean(axis=0)
    x = np.arange(slope_from, T, dtype=float)
    xc = x - x.mean()
    slope = (xc @ q[slope_from:]) / float(xc @ xc) * 3600.0
    return mq, slope


def conserved(res) -> bool:
    """Erhaltung: eingefahren = ausgefahren + in Schlangen + auf dem Fließband, in jedem Lauf des Stapels."""
    return bool(np.all(res["entered"] == res["exited"] + res["queued"] + res["inflight"]))


