"""Einstellungen, Kennzahlen, Verdikte (reine Funktionen: Daten rein, (Art, Text) raus) und die Live-Rechnung für ein einzelnes Netz.

Jedes Verdikt der App ist eine reine Funktion `verdict_*(...) -> (Art, Text)`; die App ruft `getattr(st, Art)(Text)`. Alle Zahlen im Text kommen aus der Rechnung
(f-Strings), keine ist von Hand eingetippt (tests/test_verdicts.py prüft Schwellen und Zahlen an handgesetzten Daten)."""

from dataclasses import dataclass

import numpy as np

import mxp_constants as C
import mxp_stats as S
from mxp_measure import CFGS, KGRID, NCAL, T_H, grid_arrivals, ids_for, mean_se, run_ctrl_grid, run_ft_grid, run_ft_plans, webster_plans
from mxp_net import LOST, Net, draw_instance
from mxp_rng import SplitMix64


@dataclass(frozen=True)
class Settings:
    last: int = C.DEFAULT_LAST
    muster: str = C.DEFAULT_MUSTER
    gmin: int = C.DEFAULT_GMIN
    zelle: str = C.DEFAULT_ZELLE
    platz: str = C.DEFAULT_PLATZ
    last_rueck: int = C.DEFAULT_LAST_RUECK
    live_n: int = C.DEFAULT_LIVE_N
    live_muster: str = C.DEFAULT_LIVE_MUSTER
    live_seed: int = C.DEFAULT_SEED


def de(x: float, nd: int = 1, signed: bool = False) -> str:
    """Zahl mit Dezimalkomma; signed setzt ein Vorzeichen (Minuszeichen − statt Bindestrich)."""
    s = f"{abs(x):.{nd}f}".replace(".", ",")
    if signed:
        return ("+" if x >= 0 else "−") + s
    return ("−" if x < 0 else "") + s


def pm(m: float, se: float, nd: int = 1) -> str:
    return f"{de(m, nd, signed=True)} ± {de(se, nd)}"


def cap_value(platz: str):
    return None if platz == "unbegrenzt" else int(platz)


# ------------------------------------------------------------------------------------------------------------------------------ Experiment 1
def e1_rows(daten, muster):
    """Je Stufe: mittlere Wartezeit (s) der Steuerungen über die Netze, in denen die Steuerung stabil ist, mit n; plus Anteil stabil."""
    recs = S.netze(daten, muster)
    rows = []
    for li, lv in enumerate(S.levels_of(daten)):
        row = dict(last=int(round(lv * 100)))
        for name in ("mp_t", "mq_t", "ftt", "ftw"):
            ok = [r for r in recs if S.is_stable(r, name, li)]
            row[name] = float(np.mean([S.wait(r, name, li) for r in ok])) if ok else float("nan")
            row[name + "_n"] = len(ok)
        rows.append(row)
    return rows


def verdict_e1(daten, s: Settings):
    recs = S.netze(daten, s.muster)
    li = S.levels_of(daten).index(s.last / 100)
    mp = S.paired_wait(recs, "mp_t", "ftt", li)
    mq = S.paired_wait(recs, "mq_t", "ftt", li)
    ort = f"{C.MUSTER_LABEL[s.muster]}" if s.muster != "alle" else "alle Netze"
    kopf = f"Bei {s.last} % der Nenn-Kapazität ({ort}, {mp['von']} Netze)"
    if not mp["entscheidbar"]:
        return "warning", (f"{kopf}: Max-Pressure und abgestimmte Festzeit sind nur in {mp['n']} Netzen gemeinsam stabil, weniger als {S.MIN_N}: nicht entscheidbar "
                           "(das ist kein Gleichstand).")
    bed = (f"gepaart über die {mp['n']} Netze, in denen beide stabil sind; Mindestgrün und Zyklus auf anderen Seeds abgestimmt als bewertet; "
           "Modell mit unbegrenztem Platz und erfundenen Netzen, nicht echte Straßen")
    zusatz = ""
    if mq["entscheidbar"]:
        zusatz = f" Max-Queue (nur Schlangenlänge) liegt im selben Vergleich bei {pm(mq['mean'], mq['se'])} s gegen die Festzeit (n = {mq['n']})."
    if abs(mp["mean"]) <= 2 * mp["se"]:
        return "info", (f"{kopf}: von null nicht zu trennen. Max-Pressure minus abgestimmte Festzeit: {pm(mp['mean'], mp['se'])} s (innerhalb von 2 Standardfehlern; {bed}).{zusatz}")
    if mp["mean"] < 0:
        return "success", (f"{kopf} wartet ein Fahrzeug mit Max-Pressure im Mittel {de(-mp['mean'])} ± {de(mp['se'])} s kürzer als mit der abgestimmten Festzeit "
                           f"(kürzer in {mp['a_besser']} von {mp['n']} Netzen; {bed}).{zusatz}")
    return "warning", (f"{kopf} wartet ein Fahrzeug mit Max-Pressure im Mittel {de(mp['mean'])} ± {de(mp['se'])} s länger als mit der abgestimmten Festzeit "
                       f"(länger in {mp['n'] - mp['a_besser']} von {mp['n']} Netzen; {bed}).{zusatz}")


# ------------------------------------------------------------------------------------------------------------------------------ Experiment 2
def e2_rows(daten):
    """Je Mindestgrün K: Stabilitätsgrenze von Max-Pressure (Mittel ± SE über die Netze) und die Rechenmarke K / (K + l)."""
    recs = S.netze(daten)
    rows = []
    for K in KGRID:
        m, se, _ = S.limits(recs, f"mp{K}")
        rows.append(dict(gmin=K, grenze=m, se=se, marke=K / (K + LOST), wechsel_h=S.switch_rate(recs, K, S.levels_of(daten).index(0.7))))
    return rows


def marke_vergleich(grenzen, stufen, marke):
    """Zählt je Netz, ob die Rechenmarke belegt über- oder unterschritten ist: (über: letzte stabile Stufe > Marke; unter: erste instabile Stufe < Marke; offen: sonst)."""
    ueber = unter = offen = 0
    for g in grenzen:
        naechste = next((x for x in stufen if x > g + 1e-9), None)
        if g > marke:
            ueber += 1
        elif naechste is not None and naechste < marke:
            unter += 1
        else:
            offen += 1
    return ueber, unter, offen


def verdict_e2(daten, gmin: int):
    recs = S.netze(daten)
    m, se, lims = S.limits(recs, f"mp{gmin}")
    mt, st, _ = S.limits(recs, "mp_t")
    mf, sf, _ = S.limits(recs, "ftt")
    marke = gmin / (gmin + LOST)
    ueber, unter, offen = marke_vergleich(lims, S.levels_of(daten), marke)
    stufen = ", ".join(str(int(round(x * 100))) for x in S.levels_of(daten))
    return "info", (f"Bei Mindestgrün g_min = {gmin} s liegt die Stabilitätsgrenze von Max-Pressure im Mittel bei {de(m, 3)} ± {de(se, 3)} (Netze: {len(recs)}, gemessene Stufen "
                    f"{stufen} % der Nenn-Kapazität; „stabil“ bis zu dieser Stufe, ohne Lücke; ohne stabile Stufe gilt 0,45). Die Rechenmarke für einen Wechsel in jedem Takt ist g_min ÷ (g_min + l) = {de(marke, 3)}; weil nur auf diesen Stufen "
                    f"gemessen wird, zählt der Vergleich je Netz: {ueber} von {len(recs)} Netzen {'ist' if ueber == 1 else 'sind'} noch auf einer Stufe über der Marke stabil, {unter} schon auf einer Stufe darunter instabil, bei {offen} liegt die Marke zwischen der letzten stabilen "
                    f"und der nächsten Stufe oder über der höchsten. Zum Vergleich: je Stufe abgestimmtes "
                    f"g_min {de(mt, 3)} ± {de(st, 3)}, abgestimmte Festzeit {de(mf, 3)} ± {de(sf, 3)} (Modell mit Wechselverlust l = {LOST} s, unbegrenztem Platz, erfundene Netze).")


# ------------------------------------------------------------------------------------------------------------------------------ Experiment 3
def verdict_e3(daten, zelle: str):
    gm, lost, reset = C.ZELLEN_TEXT[zelle]
    tab = S.verlust_tabelle(daten, "mp")
    levels = [int(round(x * 100)) for x in daten["verlust"][0]["levels"]]
    n = len(daten["verlust"])
    teile = ", ".join(f"{lv} %: {de(v, 2)}" for lv, v in zip(levels, tab[zelle]))
    verfall = "mit" if reset else "ohne"
    return "info", (f"Zelle {zelle} (g_min = {gm} s, Wechselverlust l = {lost} s, {verfall} Verfall der Gutschrift): Anteil der {n} Netze, in denen Max-Pressure stabil ist: {teile}. "
                    "Anteile aus wenigen Netzen und nahe 100 % Last schwanken stark: Tendenz, kein Messwert auf zwei Stellen.")


# ------------------------------------------------------------------------------------------------------------------------------ Experiment 4
def e4_rows(daten, cap, last):
    li = daten["rueckstau"][0]["levels"].index(last / 100)
    ctrls = [c for c in ("mp", "mq", "mqb", "mpn", "mpc", "ftt") if c in daten["rueckstau"][0]["caps"][str(cap)]]
    rows = []
    for c in ctrls:
        stab = [S.rueck_stat(r, cap, c, li) for r in S.rueck_netze(daten)]
        ok = [x["wait"] for x in stab if x["stable"]]
        bl_m, bl_se = mean_se([x["blocked"] for x in stab])
        rows.append(dict(ctrl=c, wait=float(np.mean(ok)) if ok else float("nan"), n=len(ok), stabil=len(ok) / len(stab), blockiert=bl_m, blockiert_se=bl_se,
                         voll=float(np.mean([x["full"] for x in stab]))))
    return rows


def verdict_e4(daten, platz: str, last: int):
    cap = cap_value(platz)
    li = daten["rueckstau"][0]["levels"].index(last / 100)
    mpmq = S.rueck_paired(daten, cap, li, "mp", "mq")
    ref = S.rueck_paired(daten, None, li, "mp", "mq")
    ort = "ohne Platzgrenze" if cap is None else f"mit höchstens {cap} Fahrzeugen je innerer Strecke"
    if mpmq["n"] < S.MIN_N:
        stab = {c: S.rueck_anteil_stabil(daten, cap, li, c) for c in ("mp", "mq", "mqb", "ftt")}
        return "warning", (f"Bei {last} % Last {ort}: nur {mpmq['n']} von {len(S.rueck_netze(daten))} Netzen sind für Max-Pressure und Max-Queue gemeinsam stabil, weniger als "
                           f"{S.MIN_N}: nicht entscheidbar, kein Gleichstand. Anteil stabil: " + ", ".join(f"{S.RUECK_NAMEN[c]} {de(v, 2)}" for c, v in stab.items()) + ".")
    text = (f"Bei {last} % Last {ort}: Max-Pressure minus Max-Queue {pm(mpmq['mean'], mpmq['se'])} s (n = {mpmq['n']} gemeinsam stabile Netze, Max-Pressure kürzer in {mpmq['a_besser']}; "
            f"Urteil: {mpmq['urteil'].replace('Niederlage', 'Max-Pressure wartet länger').replace('Sieg', 'Max-Pressure wartet kürzer')}); ")
    if ref["n"] >= S.MIN_N:
        text += f"ohne Platzgrenze {pm(ref['mean'], ref['se'])} s (n = {ref['n']}). "
    eff = S.rueck_platzeffekt(daten, cap, li, "mp", "mq")
    if cap is not None and eff["n"] >= S.MIN_N:
        if abs(eff["mean"]) <= 2 * eff["se"]:
            text += (f"Gepaart ändert die Platzgrenze diesen Abstand um {pm(eff['mean'], eff['se'])} s (n = {eff['n']} Netze, in denen alle vier Läufe stabil sind): von null nicht zu trennen, "
                     "die Rangfolge hängt in diesen Netzen nicht am Platz. ")
        else:
            text += f"Gepaart ändert die Platzgrenze diesen Abstand um {pm(eff['mean'], eff['se'])} s (n = {eff['n']} Netze, in denen alle vier Läufe stabil sind): ein messbarer Platzeffekt. "
    text += "Erfundene Netze, Platz als Fahrzeugzahl je Strecke, keine Spuren."
    return "info", text


# ------------------------------------------------------------------------------------------------------------------------------ Live: ein Netz
def live_compare(n: int, muster: str, net_seed: int, level: float, gmin: int, T: int = T_H):
    """Ein Netz aus dem Zufalls-Seed, vier Steuerungen auf 4 Mess-Seeds, abgestimmt auf 4 anderen Kalibrier-Seeds. Rückgabe dict je Steuerung mit Wartezeit je Mess-Seed."""
    sm = SplitMix64(C.LIVE_BASE + net_seed)
    n_, probs, tau, kind, w = draw_instance(sm, n, muster)
    net = Net(n_, probs, w, tau)
    cal, ev = ids_for(C.LIVE_BASE + 7919 * net_seed, 0)
    ids = cal + ev
    ns = len(ids)
    tag = C.LIVE_BASE + net_seed
    arr, cum = grid_arrivals(net, ids, [level], T, tag)
    lam = net.inflow(level)
    out = dict(lam=lam, tau=tau, probs=probs, kind=kind, alpha_star=net.alpha_star, T=T)

    def pack(mq_ev, slope_ev, extra):
        wt = np.asarray(mq_ev, float) / lam
        return dict(wait=wt, mean=float(wt.mean()), stable=float(np.mean(slope_ev)) / (lam * 3600.0) <= S.STABIL_SCHWELLE, **extra)

    for ctrl in ("mp", "mq"):
        g = run_ctrl_grid(net, ctrl, arr, cum, ns, 1, KGRID, T)
        best = int(np.argmin(g["mq"][:, 0, :NCAL].mean(axis=1)))
        out[ctrl + "_t"] = pack(g["mq"][best, 0, NCAL:], g["slope"][best, 0, NCAL:], dict(gmin=KGRID[best]))
        if ctrl == "mp":
            ik = KGRID.index(gmin)
            out["mp_fix"] = pack(g["mq"][ik, 0, NCAL:], g["slope"][ik, 0, NCAL:], dict(gmin=gmin))
    g = run_ft_grid(net, arr, cum, ns, [level], T)
    best = int(np.argmin(g["mq"][:, 0, :NCAL].mean(axis=1)))
    out["ftt"] = pack(g["mq"][best, 0, NCAL:], g["slope"][best, 0, NCAL:], dict(zyklus=CFGS[best][0], versatz=CFGS[best][1]))
    plans, cycles = webster_plans(net, [level])
    gw = run_ft_plans(net, plans, [0], ns, arr, cum, T)
    out["ftw"] = pack(gw["mq"][0, NCAL:], gw["slope"][0, NCAL:], dict(zyklus=cycles[0]))
    return out


def verdict_live(res, level: float, n_netze: int = 24):
    """Verdikt der Live-Rechnung: Max-Pressure (abgestimmt) gegen abgestimmte Festzeit auf den 4 Mess-Seeds dieses einen Netzes."""
    a, b = res["mp_t"], res["ftt"]
    if not (a["stable"] and b["stable"]):
        wer = " und ".join(n for n, x in (("Max-Pressure", a), ("die abgestimmte Festzeit", b)) if not x["stable"])
        return "warning", (f"In diesem Netz bei {int(round(level * 100))} % ist {wer} nicht stabil (die Warteschlange wächst): ein Vergleich der Wartezeiten ist nicht entscheidbar.")
    d = a["wait"] - b["wait"]
    m, se = mean_se(d)
    kern = f"Max-Pressure minus abgestimmte Festzeit: {pm(m, se)} s (Mittel ± Standardfehler über 4 gepaarte Mess-Seeds)"
    schluss = f" Ein einzelnes Netz belegt keine Rangfolge; dafür steht die Messreihe mit {n_netze} Netzen oben."
    if abs(m) <= 2 * se:
        return "info", f"In diesem Netz bei {int(round(level * 100))} %: von null nicht zu trennen, {kern}.{schluss}"
    if m < 0:
        return "success", f"In diesem Netz bei {int(round(level * 100))} % wartet ein Fahrzeug mit Max-Pressure kürzer: {kern}.{schluss}"
    return "warning", f"In diesem Netz bei {int(round(level * 100))} % wartet ein Fahrzeug mit Max-Pressure länger: {kern}.{schluss}"
