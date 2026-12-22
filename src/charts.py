import numpy as np
import plotly.graph_objects as go
import streamlit as st

from .config import COLORS, GRADES
from .metrics_data import epsilon
from .ui_components import stretch

ACCENT = "#38BDF8"
PALETTE = [ACCENT, "#34D399", "#A78BFA", "#FBBF24", "#FB7185", "#5EEAD4"]


def show(fig: go.Figure, height: int = 345) -> None:
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(16,24,41,0.55)",
        font={"family": "Plus Jakarta Sans", "color": "#CBD5E1"},
        colorway=PALETTE,
        margin={"l": 12, "r": 25, "t": 45, "b": 10},
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom"},
        hoverlabel={"bgcolor": "#162033"},
        bargap=0.28,
    )
    for update in [fig.update_xaxes, fig.update_yaxes]:
        update(
            gridcolor="rgba(148,163,184,0.12)",
            tickfont_family="JetBrains Mono",
            zeroline=False,
            automargin=True,
        )
    st.plotly_chart(
        fig,
        **stretch(),
        theme=None,
        config={"displaylogo": False, "scrollZoom": False},
    )


def bars(frame) -> None:
    fig = go.Figure()
    for col in frame:
        if frame[col].notna().any():
            fig.add_bar(
                x=frame.index.tolist(),
                y=frame[col].tolist(),
                name=col,
                hovertemplate="%{x} · %{y:.4f}",
            )
    show(fig)


def ladder(p: list, t: float) -> None:
    fig = go.Figure(
        go.Bar(
            y=[f"≥ {i}  {g}" for i, g in enumerate(GRADES)],
            x=p,
            orientation="h",
            marker_color=COLORS,
            text=[f"{v:.2%}" for v in p],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(range=[0, 1.22], tickformat=".0%")
    fig.add_vline(x=t, line_color="rgba(56,189,248,.15)", line_width=8)
    fig.add_vline(
        x=t, line_color=ACCENT, line_dash="dash", annotation_text=f"T {t:.2f}"
    )
    show(fig, 285)


def trade(frame) -> None:
    fig = go.Figure()
    for i, col in enumerate(frame):
        fig.add_scatter(
            x=frame.index.tolist(),
            y=frame[col].tolist(),
            name=col,
            mode="lines+markers",
            yaxis="y" if i == 0 else "y2",
        )
    fig.update_layout(
        yaxis2={"overlaying": "y", "side": "right", "showgrid": False},
        hovermode="x unified",
    )
    for x, label, color in [
        (3, "Sweet spot", "#34D399"),
        (4, "Instability cliff", "#FB7185"),
    ]:
        fig.add_vline(x=x, line_color=color, line_dash="dot")
        fig.add_annotation(
            x=x,
            y=0.12,
            yref="paper",
            text=label,
            font_color=color,
            showarrow=False,
            bgcolor="#101829",
            xanchor="right",
        )
    show(fig)


def scaling(k: int, r: int, d: float, s: float) -> None:
    x = np.geomspace(3, 10000, 300)
    fig = go.Figure(go.Scatter(x=x, y=epsilon(x, r, d, s), name="ε", mode="lines"))
    fig.add_scatter(
        x=[k],
        y=[epsilon(k, r, d, s)],
        marker={"size": 13, "color": "#34D399"},
        name="Selected consortium",
    )
    fig.add_hline(
        y=10, line_dash="dash", line_color="#F59E0B", annotation_text="ε = 10"
    )
    fig.update_xaxes(type="log", title="Hospitals · K")
    fig.update_yaxes(type="log", title="Privacy budget · ε")
    show(fig)
