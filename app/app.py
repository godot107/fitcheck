"""fitcheck web app: upload a CSV, pick a column, get the report. Local only.

  pip install -r requirements-app.txt
  PYTHONPATH=src python app/app.py          # http://127.0.0.1:8050
"""
import base64
import io
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, dcc, html, no_update

from fitcheck import analyze
from fitcheck.report import to_markdown
from fitcheck.selfcheck import recommend  # noqa: F401  (documents where the pass rule lives)

# Reference data-viz palette: one series (slot 1), recessive ink and grid.
INK, INK_2, MUTED, GRID, SURFACE, SERIES = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1", "#fcfcfb", "#2a78d6"
PASS_MARK = 0.935
EXAMPLES = {
    "Skewed sample (100 incomes-like values)": lambda r: pd.DataFrame({"value": r.lognormal(0, 1.5, 100)}),
    "Rare event (1 conversion in 50 visits)": lambda r: pd.DataFrame({"converted": [1] + [0] * 49}),
    "Streaky daily series (365 days)": lambda r: pd.DataFrame({"value": np.convolve(r.normal(0, 1, 371), np.ones(7) / 7, "valid") + 0.3}),
}

app = Dash(__name__, title="fitcheck")
box = {"maxWidth": "980px", "margin": "0 auto", "padding": "16px", "fontFamily": "system-ui, sans-serif", "color": INK}
app.layout = html.Div(style={"background": SURFACE, "minHeight": "100vh"}, children=html.Div(style=box, children=[
    html.H2("fitcheck: error bars you can check"),
    html.P("Upload a CSV, pick a column. fitcheck fits candidate distributions, then simulates data like yours to count "
           "how often each 95% interval really catches the truth, and recommends the narrowest one that keeps its promise.",
           style={"color": INK_2}),
    html.Div(style={"display": "flex", "gap": "12px", "flexWrap": "wrap", "alignItems": "center"}, children=[
        dcc.Upload(id="upload", children=html.Button("Upload CSV"), multiple=False),
        dcc.Dropdown(id="example", options=list(EXAMPLES), placeholder="...or try an example", style={"minWidth": "320px"}),
    ]),
    html.Div(id="file-info", style={"color": INK_2, "margin": "8px 0"}),
    html.Div(style={"display": "flex", "gap": "12px", "flexWrap": "wrap", "alignItems": "end"}, children=[
        html.Label(["Column", dcc.Dropdown(id="column", style={"minWidth": "200px"})]),
        html.Label(["Kind of data", dcc.Dropdown(id="kind", value="auto", clearable=False, style={"minWidth": "160px"},
                                                 options=["auto", "positive", "real", "count", "binary"])]),
        html.Label(["Simulations", dcc.Input(id="sims", type="number", value=1000, min=200, max=5000, step=100)]),
        dcc.Checklist(id="ordered", options=[{"label": " rows are in time order", "value": "ordered"}], value=["ordered"]),
        html.Button("Run", id="run", n_clicks=0),
    ]),
    dcc.Store(id="data"),
    dcc.Loading(html.Div(id="result", style={"marginTop": "16px"})),
]))


@app.callback(Output("data", "data"), Output("file-info", "children"), Output("column", "options"), Output("column", "value"),
              Input("upload", "contents"), Input("example", "value"), State("upload", "filename"), prevent_initial_call=True)
def load(contents, example, filename):
    from dash import ctx

    if ctx.triggered_id == "example" and example:
        df, name = EXAMPLES[example](np.random.default_rng(0)), example
    elif contents:
        try:
            df = pd.read_csv(io.StringIO(base64.b64decode(contents.split(",", 1)[1]).decode("utf-8")))
        except Exception as e:
            return no_update, f"Could not read that file as CSV: {e}", [], None
        name = filename
    else:
        return no_update, no_update, no_update, no_update
    numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if not numeric:
        return no_update, f"{name}: no numeric columns found.", [], None
    return df[numeric].to_json(orient="split"), f"{name}: {len(df)} rows, numeric columns: {', '.join(numeric)}", numeric, numeric[0]


def coverage_figure(r):
    res = r["self_check"]["results"]
    names = list(res)[::-1]  # first candidate on top
    cov = [res[k]["coverage"] for k in names]
    se = [res[k]["mc_se"] for k in names]
    ok = [c >= PASS_MARK for c in cov]
    # A dot plot, not bars: the axis is zoomed in on the 60-100% region, and bars would need a zero baseline.
    fig = go.Figure(go.Scatter(
        x=cov, y=names, mode="markers", marker={"color": SERIES, "size": 11, "line": {"color": SURFACE, "width": 2}},
        error_x={"type": "data", "array": se, "color": INK_2, "thickness": 1.5, "width": 5},
        customdata=np.c_[se, [res[k]["median_width"] or np.nan for k in names]],
        hovertemplate="<b>%{y}</b><br>coverage %{x:.1%} ± %{customdata[0]:.1%}<br>typical width %{customdata[1]:.4g}<extra></extra>"))
    for name, c, s_, o in zip(names, cov, se, ok):  # label just past the whisker, so they never collide
        fig.add_annotation(x=c + s_ + 0.006, y=name, text=f"{'✓' if o else '✗'} {c:.1%}", showarrow=False,
                           xanchor="left", font={"color": INK, "size": 12})
    lo = max(0.0, min(cov) - 0.08)
    for x, label, dash in ((0.95, "95% promised", "dash"), (PASS_MARK, "93.5% pass mark", "dot")):
        fig.add_vline(x=x, line={"color": MUTED, "width": 1.5, "dash": dash})
        fig.add_annotation(x=x, y=1.02, yref="paper", text=label, showarrow=False, font={"color": INK_2, "size": 11},
                           xanchor="right" if x < 0.95 else "left")
    fig.update_layout(
        title={"text": "How often each interval caught the true mean in simulated data like yours", "font": {"size": 15}},
        xaxis={"range": [lo, 1.07], "tickformat": ".0%", "gridcolor": GRID, "zeroline": False, "color": INK_2},
        yaxis={"color": INK, "automargin": True, "gridcolor": GRID}, plot_bgcolor=SURFACE, paper_bgcolor=SURFACE,
        height=90 + 40 * len(names), margin={"l": 10, "r": 30, "t": 60, "b": 30}, font={"family": "system-ui, sans-serif"})
    return fig


@app.callback(Output("result", "children"), Input("run", "n_clicks"),
              State("data", "data"), State("column", "value"), State("kind", "value"), State("sims", "value"),
              State("ordered", "value"), prevent_initial_call=True)
def run(_, data, column, kind, sims, ordered):
    if not data or not column:
        return html.P("Upload a CSV or pick an example first.")
    x = pd.read_json(io.StringIO(data), orient="split")[column].values
    with tempfile.TemporaryDirectory() as tmp:
        fig_path = Path(tmp) / "fit.png"
        try:
            r = analyze(x, kind=None if kind == "auto" else kind, sims=int(sims or 1000),
                        ordered="ordered" in (ordered or []), figure_path=fig_path)
        except Exception as e:
            return html.P(f"Analysis failed: {e}")
        img = base64.b64encode(fig_path.read_bytes()).decode() if fig_path.exists() else None
    rec = r["recommended"]
    lo, hi = rec["range"]
    verdict = ("keeps its 95% promise for data like yours" if rec["keeps_promise"]
               else "is the closest, but NO interval kept its 95% promise. Treat it with caution")
    if not rec.get("level_stable", True):
        verdict += ". The level drifts over time, so this is the average over this window only"
    md = to_markdown(r, column).split("\n", 1)[1]  # drop the title; the page has one
    md = md.replace(f"![QQ plot and PIT histogram]({Path(r['figure']).name})", "") if r.get("figure") else md
    return [
        html.Div(style={"border": f"1px solid {GRID}", "borderRadius": "8px", "padding": "12px 16px", "marginBottom": "12px"}, children=[
            html.Div("Recommended 95% interval for the mean", style={"color": INK_2, "fontSize": "14px"}),
            html.Div(f"{lo:.4g} to {hi:.4g}", style={"fontSize": "32px", "fontWeight": 600}),
            html.Div(f"{'✓' if rec['keeps_promise'] else '⚠'} {rec['interval']} {verdict}.", style={"color": INK_2}),
        ]),
        dcc.Graph(figure=coverage_figure(r), config={"displayModeBar": False}),
        html.Img(src=f"data:image/png;base64,{img}", style={"maxWidth": "100%"}) if img else None,
        dcc.Markdown(md, style={"overflowX": "auto"}),
    ]


if __name__ == "__main__":
    app.run(debug=False)
