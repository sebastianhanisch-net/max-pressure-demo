"""Erzeuger der eingefrorenen Messreihen `mxp_frozen.json` (und ihre Prüfung `--check`).

Aufruf (Teile einzeln, jede Netzgruppe schreibt eine Zeile in tools/parts/<teil>.jsonl; ein vorhandenes Netz wird übersprungen):
    python tools/mxp_make_tables.py --part main      --first 0 --last 4     (Netze 0 bis 3 der Hauptmessreihe)
    python tools/mxp_make_tables.py --part verlust   --first 0 --last 12
    python tools/mxp_make_tables.py --part webster   --first 0 --last 24
    python tools/mxp_make_tables.py --part rueckstau --first 0 --last 4
    python tools/mxp_make_tables.py --assemble                               (alle Teile zu mxp_frozen.json)
    python tools/mxp_make_tables.py --check                                  (Stichprobe neu rechnen und mit der Datei vergleichen; schreibt nichts)

Alle Netze sind erfunden. Seeds: Hauptmessreihe, Wechselverlust und Webster-Ursache Basis 21661210 (= 21061210 + 100000 · 6, anders als die Vormessungen des Plans
mit 9601, 20861210 und 20961210); Rückstau Basis 21761210. Mess-Seeds Basis + 1000 i + s, Kalibrier-Seeds Basis + 500000 + 1000 i + s, Wechselverlust Basis + 900000 + 1000 i + s.

VORAB-KRITERIEN (vor dem ersten Lauf festgelegt, nachträglich nicht geändert; Abweichungen stehen in der README unter „Befunde und Korrekturen“):
 K1  Vorsprung bei 50 und 60 %: Wartezeit MP (abgestimmt) minus Festzeit (abgestimmt) ist negativ mit Betrag > 2 Standardfehler (gemeinsam stabile Netze).
 K2  Kein Vorsprung bei 80 %: Betrag < 2 Standardfehler.
 K3  Druckterm: MP minus Max-Queue ist bei 50 bis 80 % positiv mit Betrag > 2 Standardfehler.
 K4  Rand: Anteil der Netze am Rasterrand (g_min = 5 oder 90; Zyklus 32 oder 320) je Stufe und Steuerung < 10 %, sonst gilt die Aussage dieser Zelle „am Rand“.
 K5  Stabilitätsgrenze MP abgestimmt minus Festzeit abgestimmt (gepaart) ist negativ oder null.
 V   Wechselverlust trennt vom Verfall: bei 95 % ist der Anteil stabil in a und f um mindestens 0,3 höher als in c und d (dann begrenzt der Wechselverlust).
 W   Webster-Ursache: „Anlaufverlust (Verfall der Gutschrift)“ ist hinreichend, wenn NR mindestens so viele der instabilen Netze stabil macht wie L16 und C125 höchstens die Hälfte davon.
 R1  Rückstau: „Max-Pressure schlägt Max-Queue nie“ hält, wenn in keiner entscheidbaren Zelle (n >= 6 gemeinsam stabile Netze) ein Sieg steht (Mittel < 0 mit Betrag > 2 SE
     und kürzer in >= 2/3 der Netze) oder ein Stabilitätssieg (nur MP stabil in b Netzen, nur MQ in c, b − c >= 3).
 R2  „Der Druck blockiert bei Platz 20 und 70 % mehr als Max-Queue“: Mittel der blockierten Schritte MP − MQ > 0 mit Betrag > 2 SE und in >= 2/3 der Netze.
 R3  „Platz ändert die Rangfolge nicht“: MP − MQ bei Platz 30 und 70 % unterscheidet sich vom Wert ohne Platzgrenze (gepaart) um weniger als 2 SE.
 R4  Nullspalten-Test: bei Platz 12 und 70 % wird für jede Steuerung geblockt (> 0), und MQB wählt andere Phasenfolgen als MQ (Wechselzahlen unterscheiden sich).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mxp_ctrl import stack_plans  # noqa: E402
from mxp_measure import (CFGS, KGRID, NCAL, NEV, SLOPE_FROM, T_H, WARM, best_index, grid_arrivals, ids_for, run_ctrl_grid, run_ft_grid, run_ft_plans,  # noqa: E402
                         webster_plans)
from mxp_net import LOST, S_SAT, Net, make_arrivals, make_instance, make_turn_cum  # noqa: E402
from mxp_rng import SplitMix64  # noqa: E402
from mxp_sim import batch_stats, conserved, run_batch  # noqa: E402

BASE = 21661210
BASE_R = 21761210
LEVELS_MAIN = (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)
LEVELS_VERLUST = (0.8, 0.9, 0.95, 1.0, 1.05)
LEVELS_WEBSTER = (0.6, 0.7, 0.75, 0.8)
LEVELS_RUECK = (0.5, 0.6, 0.7, 0.8)
CAPS = (None, 30, 20, 12)
CTRLS_RUECK = {None: ("mp", "mq", "mpc"), 30: ("mp", "mq", "mpn", "mqb", "mpc"), 20: ("mp", "mq", "mpn", "mqb", "mpc"), 12: ("mp", "mq", "mpn", "mqb")}
N_NETZE = {"main": 24, "verlust": 12, "webster": 24, "rueckstau": 24}
VERLUST_VARIANTEN = {  # Name: (g_min, Wechselverlust l in s, Gutschrift verfällt bei Rot)
    "a": (1, 0, False), "b": (1, 0, True), "c": (1, 3, False), "d": (10, 3, False), "e": (10, 3, True), "f": (10, 0, True)}
WEBSTER_VARIANTEN = {  # Name: (Formel-Verlustzeit L, Zyklus-Faktor, Mindestgrün, Gutschrift verfällt bei Rot)
    "Original": (12, 1.0, 5, True), "L16": (16, 1.0, 5, True), "C125": (12, 1.25, 5, True), "NR": (12, 1.0, 5, False), "G1": (12, 1.0, 1, True), "NR+L16": (16, 1.0, 5, False)}
PARTS = ROOT / "tools" / "parts"
FROZEN = ROOT / "mxp_frozen.json"


def r(x, nd):
    return np.round(np.asarray(x, float), nd).tolist()


def instanzen(base: int, count: int):
    sm = SplitMix64(base)
    return [make_instance(i, sm) for i in range(count)]


def netz_meta(i, inst, net):
    n, probs, tau, kind, w = inst
    return dict(i=i, n=n, probs=list(probs), tau=tau, kind=kind, w=r(w, 6), alpha_star=float(net.alpha_star))


# ------------------------------------------------------------------------------------------------------------------------------ Hauptmessreihe
def messe_main(i, inst, T=T_H):
    n, probs, tau, kind, w = inst
    net = Net(n, probs, w, tau)
    levels = LEVELS_MAIN
    nl = len(levels)
    cal, ev = ids_for(BASE, i)
    ids = cal + ev
    ns = len(ids)
    arr, cum = grid_arrivals(net, ids, levels, T, BASE)
    lam = [net.inflow(a) for a in levels]
    rec = netz_meta(i, inst, net)
    rec.update(levels=list(levels), lam=r(lam, 6), K=list(KGRID), cfgs=[list(c) for c in CFGS])
    for ctrl in ("mp", "mq"):
        g = run_ctrl_grid(net, ctrl, arr, cum, ns, nl, KGRID, T)
        best = best_index(g["mq"][:, :, :NCAL].mean(axis=2))
        rec[ctrl] = dict(mq=r(g["mq"][:, :, NCAL:].mean(axis=2), 4), slope=r(g["slope"][:, :, NCAL:].mean(axis=2), 3),
                         sw=r(g["switches"][:, :, NCAL:].mean(axis=2) / net.N / (T / 3600.0), 1), choice=[KGRID[b] for b in best])
    g = run_ft_grid(net, arr, cum, ns, levels, T)
    best = best_index(g["mq"][:, :, :NCAL].mean(axis=2))
    ftt_mq = [g["mq"][b, li, NCAL:].mean() for li, b in enumerate(best)]
    ftt_sl = [g["slope"][b, li, NCAL:].mean() for li, b in enumerate(best)]
    rec["ftt"] = dict(mq=r(ftt_mq, 4), slope=r(ftt_sl, 3), choice=[list(CFGS[b]) for b in best])
    plans, cycles = webster_plans(net, levels)
    gw = run_ft_plans(net, plans, range(nl), ns, arr, cum, T)
    rec["ftw"] = dict(mq=r(gw["mq"][:, NCAL:].mean(axis=1), 4), slope=r(gw["slope"][:, NCAL:].mean(axis=1), 3), cycle=r(cycles, 1))
    return rec


# ------------------------------------------------------------------------------------------------------------------------------ Wechselverlust
def messe_verlust(i, inst, T=T_H):
    n, probs, tau, kind, w = inst
    net = Net(n, probs, w, tau)
    levels = LEVELS_VERLUST
    nl = len(levels)
    ids = [BASE + 900000 + 1000 * i + s for s in range(NEV)]
    al, sidx = np.repeat(levels, NEV), np.tile(np.arange(NEV), nl)
    arr = make_arrivals(net, ids, al, sidx, T, tag=BASE)
    cum = make_turn_cum(net, ids, T, tag=BASE)
    lam3600 = np.array([net.inflow(a) * 3600.0 for a in levels])
    rec = netz_meta(i, inst, net)
    rec.update(levels=list(levels), varianten={k: list(v) for k, v in VERLUST_VARIANTEN.items()})
    for ctrl in ("mp", "mq"):
        rec[ctrl] = {}
        for name, (K, lost, reset) in VERLUST_VARIANTEN.items():
            res = run_batch(net, ctrl, sidx, np.arange(len(sidx)), arr, cum, T, Kv=np.full(len(sidx), K), lost=lost, credit_reset=reset, warm=WARM)
            assert conserved(res)
            _, slope = batch_stats(res, T, WARM, SLOPE_FROM)
            rec[ctrl][name] = r(slope.reshape(nl, NEV).mean(axis=1) / lam3600, 5)
    return rec


# ------------------------------------------------------------------------------------------------------------------------------ Webster-Ursache
def statische_kapazitaet(net, level, sc, Cn):
    """Kleinstes Verhältnis (Kapazität des Plans je Bewegung ÷ Last) über alle Bewegungen mit Last: Handrechnung am Plan, ohne Simulation."""
    worst = 9.0
    for node in range(net.N):
        plan = sc[node][: Cn[node]]
        for ph in range(4):
            credit, tot = 0.0, 0
            for t in range(Cn[node]):
                if plan[t] == ph:
                    credit = min(credit + S_SAT, 1.5)
                    k = int(np.floor(credit + 1e-9))
                    credit -= k
                    tot += k
                else:
                    credit = 0.0
            sel = (net.move_node == node) & (net.move_phase == ph)
            load = level * net.f0[sel].max()
            if load > 1e-9:
                worst = min(worst, tot / Cn[node] / load)
    return worst


def messe_webster(i, inst, T=T_H):
    n, probs, tau, kind, w = inst
    net = Net(n, probs, w, tau)
    levels = LEVELS_WEBSTER
    nl = len(levels)
    ids = [BASE + 1000 * i + s for s in range(NEV)]
    arr, cum = grid_arrivals(net, ids, levels, T, BASE)
    lam3600 = np.array([net.inflow(a) * 3600.0 for a in levels])
    rec = netz_meta(i, inst, net)
    rec.update(levels=list(levels), varianten={k: list(v) for k, v in WEBSTER_VARIANTEN.items()}, ergebnis={})
    for name, (Lform, cyc, gmin, reset) in WEBSTER_VARIANTEN.items():
        plans, cycles = webster_plans(net, levels, gmin=gmin, Lform=Lform, cyc=cyc)
        # je Variante ein eigener Stapel: Gutschrift-Verfall gehört zum Lauf, nicht zum Plan
        il, ss = (a.ravel() for a in np.meshgrid(np.arange(nl), np.arange(NEV), indexing="ij"))
        S, Cn, of = stack_plans(net, [plans[l][0] for l in il], [plans[l][1] for l in il], [plans[l][2] for l in il])
        res = run_batch(net, "ft", ss, il * NEV + ss, arr, cum, T, sched=S, Cn=Cn, off=of, credit_reset=reset, warm=WARM)
        assert conserved(res)
        _, slope = batch_stats(res, T, WARM, SLOPE_FROM)
        entry = dict(rel_slope=r(slope.reshape(nl, NEV).mean(axis=1) / lam3600, 5), cycle=r(cycles, 1))
        if name == "Original":
            entry["statisch"] = r([statische_kapazitaet(net, lv, plans[l][0], plans[l][1]) for l, lv in enumerate(levels)], 4)
        rec["ergebnis"][name] = entry
    return rec


# ------------------------------------------------------------------------------------------------------------------------------ Rückstau
def messe_rueckstau(i, inst, T=T_H):
    n, probs, tau, kind, w = inst
    net = Net(n, probs, w, tau)
    levels = LEVELS_RUECK
    nl = len(levels)
    cal, ev = ids_for(BASE_R, i)
    ids = cal + ev
    ns = len(ids)
    arr, cum = grid_arrivals(net, ids, levels, T, BASE_R)
    lam = [net.inflow(a) for a in levels]
    rec = netz_meta(i, inst, net)
    rec.update(levels=list(levels), lam=r(lam, 6), caps={})
    for cap in CAPS:
        cr = {}
        for ctrl in CTRLS_RUECK[cap]:
            g = run_ctrl_grid(net, ctrl, arr, cum, ns, nl, KGRID, T, cap=cap)
            best = best_index(g["mq"][:, :, :NCAL].mean(axis=2))
            cr[ctrl] = _auswahl(g, best, KGRID, net, T)
        g = run_ft_grid(net, arr, cum, ns, levels, T, cap=cap)
        best = best_index(g["mq"][:, :, :NCAL].mean(axis=2))
        cr["ftt"] = _auswahl(g, best, CFGS, net, T)
        rec["caps"][str(cap)] = cr
    return rec


def _auswahl(g, best, optionen, net, T):
    """Ergebnisse der je Stufe abgestimmten Option, Mittel über die Mess-Seeds."""
    pick = lambda f, nd: r([g[f][b, li, NCAL:].mean() for li, b in enumerate(best)], nd)  # noqa: E731
    return dict(choice=[list(optionen[b]) if isinstance(optionen[b], tuple) else optionen[b] for b in best], mq=pick("mq", 4), slope=pick("slope", 3),
                blocked=pick("blocked", 1), full=pick("full", 5), sw=r([g["switches"][b, li, NCAL:].mean() / net.N / (T / 3600.0) for li, b in enumerate(best)], 1))


MESSEN = {"main": (messe_main, BASE), "verlust": (messe_verlust, BASE + 777), "webster": (messe_webster, BASE), "rueckstau": (messe_rueckstau, BASE_R)}


def lauf(part, first, last):
    fn, base = MESSEN[part]
    insts = instanzen(base, N_NETZE[part])
    PARTS.mkdir(parents=True, exist_ok=True)
    datei = PARTS / f"{part}.jsonl"
    fertig = set()
    if datei.exists():
        fertig = {json.loads(z)["i"] for z in datei.read_text(encoding="utf-8").splitlines() if z.strip()}
    t0 = time.time()
    with open(datei, "a", encoding="utf-8") as f:
        for i in range(first, min(last, N_NETZE[part])):
            if i in fertig:
                print(f"Netz {i}: schon da", flush=True)
                continue
            rec = fn(i, insts[i])
            f.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
            f.flush()
            print(f"{part} Netz {i} (n = {insts[i][0]}, {insts[i][3]}, tau {insts[i][2]}) nach {round(time.time() - t0)} s", flush=True)
    print("fertig", round(time.time() - t0), "s", flush=True)


def zusammensetzen():
    out = dict(meta=dict(base_main=BASE, base_rueckstau=BASE_R, horizont_s=T_H, einschwingzeit_s=WARM, regression_ab_s=SLOPE_FROM, stabil_schwelle=0.01,
                         mindestgruen=list(KGRID), zyklen=list(sorted(set(c for c, _ in CFGS))), mess_seeds=NEV, kalibrier_seeds=NCAL, verlustzeit_s=LOST,
                         saettigungsfluss_fz_s=S_SAT))
    for part in MESSEN:
        datei = PARTS / f"{part}.jsonl"
        recs = sorted((json.loads(z) for z in datei.read_text(encoding="utf-8").splitlines() if z.strip()), key=lambda x: x["i"])
        assert [x["i"] for x in recs] == list(range(N_NETZE[part])), (part, [x["i"] for x in recs])
        out[part] = recs
    FROZEN.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print("geschrieben:", FROZEN, round(FROZEN.stat().st_size / 1024), "KB")


def pruefen(verbose=True):
    """Stichprobe: Netz 0 aus der Datei neu erzeugen (Netzparameter, Mindestgrün 10 bei 60 % für Max-Pressure und Max-Queue, Websters Plan) und mit der
    eingefrorenen Messung vergleichen. Rückgabe: Liste von Abweichungen (leer = in Ordnung). Vergleich als Band (3 % relativ, 0,3 s absolut)."""
    daten = json.loads(FROZEN.read_text(encoding="utf-8"))
    fehler = []
    rec0 = daten["main"][0]
    inst = instanzen(BASE, 1)[0]
    n, probs, tau, kind, w = inst
    if (n, tau, kind) != (rec0["n"], rec0["tau"], rec0["kind"]) or not np.allclose(probs, rec0["probs"]) or not np.allclose(w, rec0["w"], atol=1e-5):
        fehler.append("Netzparameter von Netz 0 weichen vom Erzeuger ab")
    net = Net(n, probs, w, tau)
    li = list(rec0["levels"]).index(0.6)
    cal, ev = ids_for(BASE, 0)
    arr, cum = grid_arrivals(net, ev, [0.6], T_H, BASE)
    lam = net.inflow(0.6)
    for ctrl in ("mp", "mq"):
        g = run_ctrl_grid(net, ctrl, arr, cum, len(ev), 1, (10,), T_H)
        neu = float(g["mq"][0, 0].mean())
        alt = rec0[ctrl]["mq"][list(rec0["K"]).index(10)][li]
        if abs(neu - alt) > 0.03 * abs(alt) + 0.05:
            fehler.append(f"{ctrl}: neu {neu:.3f} gegen eingefroren {alt:.3f}")
    plans, _ = webster_plans(net, [0.6])
    gw = run_ft_plans(net, plans, [0], len(ev), arr, cum, T_H)
    neu, alt = float(gw["mq"].mean()), rec0["ftw"]["mq"][li]
    if abs(neu - alt) > 0.03 * abs(alt) + 0.05:
        fehler.append(f"Webster: neu {neu:.3f} gegen eingefroren {alt:.3f}")
    if verbose:
        print("Stichprobe Netz 0, 60 %, Zufluss", round(lam, 4), "Fz/s:", "in Ordnung" if not fehler else fehler)
    return fehler


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--part", choices=list(MESSEN))
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--last", type=int, default=1)
    ap.add_argument("--assemble", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        sys.exit(1 if pruefen() else 0)
    if a.assemble:
        zusammensetzen()
        return
    if not a.part:
        ap.error("--part, --assemble oder --check angeben")
    lauf(a.part, a.first, a.last)


if __name__ == "__main__":
    main()
