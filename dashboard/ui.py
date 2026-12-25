"""Shared layout and interactive charts."""
import plotly.graph_objects as go
import streamlit as st

INK, TEAL, MINT, ORANGE = "#143B38", "#087D70", "#93D6C0", "#ED825A"


def title(text, note):
    st.title(text)
    st.caption(note)


def download(label, data, name, key=None):
    if hasattr(data, "to_csv"):
        data = data.to_csv(index=False).encode("utf-8-sig")
    mime = {"pdf": "application/pdf", "html": "text/html", "csv": "text/csv"}
    st.download_button(label, data, name, mime[name.rsplit(".", 1)[-1]],
                       key=key, on_click="ignore", icon=":material/download:")


def metrics(*items):
    for col, (name, value) in zip(st.columns(len(items)), items):
        col.metric(name, value, border=True)


def show(fig, height=275, margin=None):
    fig.update_layout(
        template="plotly_white", height=height,
        margin=margin or dict(l=10, r=16, t=12, b=12),
        font=dict(family="Segoe UI, sans-serif", color=INK, size=13),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        hoverlabel=dict(bgcolor=INK, font_color="white"),
    )
    st.plotly_chart(fig, theme=None, config={"displaylogo": False,
                    "displayModeBar": False, "scrollZoom": False})


def donut(total, left):
    fig = go.Figure(go.Pie(
        labels=["Stayed", "Left"], values=[total-left, left], hole=.76,
        sort=False, textinfo="none", showlegend=False,
        marker=dict(colors=[TEAL, ORANGE], line=dict(width=3, color="white")),
        hovertemplate="%{label}<br>%{value:,} people · %{percent:.1%}<extra></extra>",
    ))
    fig.add_annotation(x=.5, y=.5, text=f"<b>{left/total:.1%}</b><br>"
                       "<span style='font-size:13px;color:#56716D'>Attrition</span>",
                       showarrow=False, font_size=27)
    show(fig, 211)
    st.html(f'<div class="legend"><span>● Stayed &nbsp; <b>{total-left:,}</b></span>'
            f'<span>● Left &nbsp; <b>{left:,}</b></span></div>')


def rates(table):
    order = table.iloc[::-1]
    names = [str(g).replace("Research & Development", "R&D") for g in order.Group]
    fig = go.Figure(go.Bar(
        y=names, x=order.rate, orientation="h", width=.48,
        marker=dict(color=[TEAL if x == table.rate.max() else MINT for x in order.rate],
                    cornerradius=6),
        text=order.rate.map("{:.2%}".format), textposition="outside", cliponaxis=False,
        textfont=dict(color=INK, size=13), customdata=order[["left","employees"]].values,
        hovertemplate="%{y}<br>%{customdata[0]} left out of %{customdata[1]}<extra></extra>",
    ))
    fig.update_xaxes(range=[0, max(.1, 1.32 * table.rate.max())], tickformat=".0%",
                     gridcolor="#E8EFED", nticks=5, zeroline=False, fixedrange=True)
    fig.update_yaxes(type="category", showgrid=False, fixedrange=True, automargin=True)
    show(fig, max(250, 43 * len(table)+55), dict(l=5, r=30, b=30, t=10))


def gauge(score, cutoff):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=100*score, number=dict(suffix="%", valueformat=".2f"),
        gauge=dict(axis=dict(range=[0, 100], tickvals=[0, 20, round(100*cutoff, 2), 100]),
                   bar=dict(color=INK, thickness=.28), borderwidth=0,
                   steps=[dict(range=[0, 20], color=MINT),
                          dict(range=[20, cutoff*100], color="#F3D286"),
                          dict(range=[cutoff*100, 100], color="#F5A98D")],
                   threshold=dict(value=cutoff*100, line=dict(color=INK, width=3))),
    ))
    show(fig, 230, dict(l=32, t=36, r=32, b=8))
