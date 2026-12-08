"""Plotly-Abbildungen (alle Achsen gesperrt: Touch-Scrollen bleibt nicht im Diagramm hängen)."""

import numpy as np
import plotly.graph_objects as go

import mxp_constants as C
import mxp_stats as S

PLOT_HEIGHT = 380


def _fest(fig, x_title, y_title, height=PLOT_HEIGHT):
    fig.update_xaxes(fixedrange=True, title=x_title)
    fig.update_yaxes(fixedrange=True, title=y_title)
    fig.update_layout(height=height, margin=dict(l=50, r=20, t=30, b=50), legend=dict(orientation="h", y=-0.25))
    return fig


def build_wait_chart(rows, last):
    """Wartezeit je Fahrzeug über der Last; je Steuerung nur über die Netze, in denen sie stabil ist (n im Hover)."""
    fig = go.Figure()
    for name in ("mp_t", "mq_t", "ftt", "ftw"):
        x = [r["last"] for r in rows if r[name + "_n"] > 0]
        y = [r[name] for r in rows if r[name + "_n"] > 0]
        n = [r[name + "_n"] for r in rows if r[name + "_n"] > 0]
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines+markers", name=S.STEUERUNG_NAMEN[name], line=dict(color=C.COLORS[name], dash="dot" if name == "ftw" else "solid"),
                                 customdata=n, hovertemplate="%{x} % Last: %{y:.1f} s (n = %{customdata} stabile Netze)<extra>" + S.STEUERUNG_NAMEN[name] + "</extra>"))
    fig.add_vline(x=last, line=dict(color="rgba(120,120,120,0.6)", dash="dash"))
    fig.update_xaxes(tickvals=[r["last"] for r in rows])
    return _fest(fig, "Nachfrage in % der Nenn-Kapazität", "Wartezeit je Fahrzeug (s)")


def build_limit_chart(rows, mt, mf, gmin):
    """Stabilitätsgrenze von Max-Pressure je Mindestgrün gegen die Rechenmarke g_min ÷ (g_min + l); waagerecht die abgestimmten Steuerungen."""
    x = [str(r["gmin"]) for r in rows]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=x, y=[r["grenze"] for r in rows], error_y=dict(type="data", array=[r["se"] for r in rows]), name="Max-Pressure: gemessene Grenze (Mittel ± SE)",
                         marker_color=[C.COLORS["mp_t"] if r["gmin"] != gmin else "#7f0000" for r in rows]))
    fig.add_trace(go.Scatter(x=x, y=[r["marke"] for r in rows], mode="lines+markers", name="Rechenmarke g_min ÷ (g_min + l)", line=dict(color="#333333", dash="dot")))
    fig.add_hline(y=mf, line=dict(color=C.COLORS["ftt"], dash="dash"), annotation_text="abgestimmte Festzeit", annotation_position="bottom right")
    fig.add_hline(y=mt, line=dict(color=C.COLORS["mp_t"], dash="dash"), annotation_text="Max-Pressure, je Stufe abgestimmt", annotation_position="top right")
    fig.update_yaxes(range=[0.4, 1.0])
    return _fest(fig, "Mindestgrün g_min (s)", "Stabilitätsgrenze (Anteil der Nenn-Kapazität)")


def build_verlust_chart(tab, levels, zelle):
    """Anteil stabiler Netze je Zelle a bis f und Stufe als Karte."""
    cells = list(tab)
    z = [[tab[c][li] for li in range(len(levels))] for c in cells]
    text = [[f"{v:.2f}".replace(".", ",") for v in row] for row in z]
    fig = go.Figure(go.Heatmap(z=z, x=[f"{int(round(lv * 100))} %" for lv in levels], y=[f"Zelle {c}" + (" ◀" if c == zelle else "") for c in cells], zmin=0, zmax=1,
                               colorscale="RdYlGn", text=text, texttemplate="%{text}", showscale=False, hoverongaps=False))
    fig.update_yaxes(autorange="reversed")
    return _fest(fig, "Nachfrage in % der Nenn-Kapazität", "Zelle", height=330)


def build_rueck_chart(rows, last, platz):
    """Wartezeit je Steuerung bei gewähltem Platz und Last (Mittel über die stabilen Netze, n im Text)."""
    names = [S.RUECK_NAMEN[r["ctrl"]] for r in rows]
    y = [None if np.isnan(r["wait"]) else r["wait"] for r in rows]
    fig = go.Figure(go.Bar(x=names, y=y, text=[f"n = {r['n']}" for r in rows], textposition="outside", marker_color=[C.COLORS[r["ctrl"]] for r in rows]))
    return _fest(fig, f"Steuerung (Platz: {platz}, Last {last} %)", "Wartezeit je Fahrzeug (s)", height=360)
