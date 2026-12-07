"""The pages. Each function returns a page's components; :mod:`.callbacks`
picks the page from the URL and makes it work.

* ``/``                         — choose the data source.
* ``/experiments``              — the Supabase experiments, by walk (the
  recordings made on several phones at once); a walk opens to its
  recordings.
* ``/experiments/<id>``         — an experiment's analysis screen; under
  its graphs, its walk (where and when, the other phones, every phone's
  barometer and the walk's GT) and the gramushka: the building's plan (the
  PDF), the floors read off it and the GT rides walked over them.

* ``/production``               — the recent production runs, "+" adds one.
* ``/production/<run>``         — a run's house entrances on a map (a row
  or a pin shows one), its PDF report.
* ``/production/<run>/<k>``     — an entrance's analysis screen.
"""
from __future__ import annotations

from typing import Any

import dash_ag_grid as dag
from dash import dcc, html

from pyramidElevatorApp.data.uiData.gramushka import SNAP_FLAG_M, Extraction, FloorWalk
from pyramidElevatorApp.data.uiData.rides import DEFAULT_PREDICTOR, DEFAULT_SEGMENTOR

from .configTypes import (
    DEFAULT_GRAPH_ROWS,
    DEFAULT_RECONSTRUCT,
    PREDICTORS,
    RECONSTRUCTS,
    SEGMENTORS,
)
from . import tables
from .figures import BAND_LABELS, BAND_STYLES, GRAPH_ROWS, emptyFigure
from .mapLayers import DEFAULT_ENTRANCE_LAYERS, ENTRANCE_LAYERS

__all__ = [
    "root", "header", "homePage", "experimentsPage", "experimentsCount", "productionPage",
    "runPage", "analysisPage", "messagePage", "walkSection",
    "gramushkaPdfUrl", "gramushkaRideColumns", "gramushkaHow", "gramushkaFloorsNote",
]

_NUMBER_2 = {"function": "params.value == null ? '' : d3.format('.2f')(params.value)"}
_SIGNED_2 = {"function": "params.value == null ? '' : d3.format('+.2f')(params.value)"}


def root() -> html.Div:
    return html.Div([
        dcc.Location(id="url", refresh="callback-nav"),
        dcc.Loading(html.Div(id="page"), target_components={"page": "children"},
                    type="circle", delay_show=300),
        _newRunModal(),
    ])


def header(active: str | None, crumbs: list[tuple[str, str | None]] = ()) -> html.Div:
    """The top bar: home, the breadcrumbs, the source switch and "+"."""
    parts: list[Any] = [html.A("Elevator analysis", href="/", className="brand")]
    for label, href in crumbs:
        parts.append(html.Span("›", className="crumb-sep"))
        parts.append(html.A(label, href=href) if href else html.Span(label, className="crumb"))
    parts.append(html.Div(className="spacer"))
    for source in ("experiments", "production"):
        parts.append(html.A(source.capitalize(), href=f"/{source}",
                            className="source-tab active" if active == source else "source-tab"))
    production = active == "production"
    parts.append(html.Button(
        "+", id="new-run-open", className="plus", disabled=not production,
        title="New production run" if production
        else "Adding a run is for production only (for now)"))
    return html.Div(parts, className="topbar")


def messagePage(text: str, active: str | None = None) -> html.Div:
    return html.Div([header(active), html.Div(text, className="message")])


def homePage() -> html.Div:
    def card(source: str, text: str) -> html.A:
        return html.A([html.H2(source.capitalize()), html.P(text)],
                      href=f"/{source}", className="card")
    return html.Div([
        header(None),
        html.Div([
            html.H1("Choose the data source"),
            html.Div([
                card("experiments", "The experiments in Supabase / the Firebase "
                                    "bucket, with their GT (pyramidElevatorApp/data)."),

                card("production", "Runs over a user's data: GPS → house "
                                   "entrances → elevator rides."),
            ], className="cards"),
        ], className="home"),
    ])


def _grid(gridId: str, columns: list[dict], rows: list[dict], *,
          height: str = "70vh", options: dict | None = None,
          rowClassRules: dict | None = None) -> dag.AgGrid:
    return dag.AgGrid(
        id=gridId, rowData=rows, columnDefs=columns,
        defaultColDef={"sortable": True, "filter": True, "resizable": True},
        dashGridOptions={"rowSelection": "single", "animateRows": False,
                         "tooltipShowDelay": 300, **(options or {})},
        rowClassRules=rowClassRules or {},
        getRowId="params.data.id", columnSize="responsiveSizeToFit",
        style={"height": height}, className="ag-theme-alpine")


def experimentsCount(experiments: list[dict], walks: list[dict]) -> str:
    return (f"{len(walks)} walks, {len(experiments)} experiments — click a walk to see its "
            "recordings (the phones carried together), a recording to analyse it")


def experimentsPage(experiments: list[dict], walks: list[dict], error: str = "") -> html.Div:
    """The experiments by walk (:func:`tables.experimentTree`): every walk
    closed; a click opens it."""
    columns = [
        {"field": "name", "headerName": "walk / experiment", "minWidth": 230,
         "cellClassRules": {"tree-child": "params.data.kind == 'experiment' && params.data.walk"}},
        {"field": "start", "headerName": "start (local)", "sort": "desc", "minWidth": 150},
        {"field": "minutes", "maxWidth": 100, "filter": "agNumberColumnFilter"},
        {"field": "device", "headerName": "phone(s)", "minWidth": 150},
        {"field": "user"},
        {"field": "building", "minWidth": 150},
        {"field": "temperature_c", "headerName": "°C", "maxWidth": 75,
         "filter": "agNumberColumnFilter",
         "headerTooltip": "the air temperature there and then (Open-Meteo archive), "
                          "else the one typed in with the experiment (the "
                          "barometer's altitude depends on it)"},
        {"field": "gt", "headerName": "GT", "minWidth": 120,
         "headerTooltip": "a walk: its GT step and how many rides land on a floor; "
                          "an experiment: whether its GT is edited locally"},
        {"field": "sensors", "maxWidth": 120},
        {"field": "approved", "maxWidth": 100},
        {"field": "local", "headerName": "on disk", "maxWidth": 90,
         "headerTooltip": "sensor data already downloaded"},
        {"field": "flags", "minWidth": 120, "hide": True},
    ]
    rows = tables.experimentTree(experiments, walks)
    return html.Div([
        header("experiments", [("Experiments", None)]),
        dcc.Store(id="experiments-data", data={"experiments": experiments, "walks": walks}),
        dcc.Store(id="experiments-open", data=[]),
        html.Div([
            html.Button("Refresh from Supabase", id="experiments-refresh"),
            html.Button("Open all", id="experiments-open-all"),
            html.Button("Close all", id="experiments-close-all"),
            html.Span(error or experimentsCount(experiments, walks),
                      id="experiments-status", className="status"),
        ], className="toolbar"),
        html.Div(_grid("experiments-grid", columns, rows,
                       options={"postSortRows": {"function": "walkOrder(params)"}},
                       rowClassRules={"walk-row": "params.data.kind == 'walk'"}),
                 className="panel"),
    ])


def productionPage(rows: list[dict], note: str) -> html.Div:
    columns = [
        {"field": "created", "sort": "desc"},
        {"field": "user"},
        {"field": "start", "headerName": "from"},
        {"field": "end", "headerName": "to"},
        {"field": "center"},
        {"field": "entrances", "maxWidth": 120},
        {"field": "data", "headerName": "Data", "minWidth": 150, **_DATA_TAG_CELL,
         "headerTooltip": "entrances whose sensor fetch came back empty (no data) or "
                          "without some streams (partial); no GPS at all"},
        {"field": "rides", "maxWidth": 100},
        {"field": "note"},
    ]
    users = sorted({str(r["user"]) for r in rows if r.get("user")})
    search = [
        dcc.Input(id="runs-search", type="search", placeholder="Search by user id",
                  list="runs-users", autoComplete="off", debounce=False,
                  className="search"),
        html.Datalist(id="runs-users", children=[html.Option(value=u) for u in users]),
        html.Span(tables.runsCount(len(rows), len(rows), len(users)), id="runs-status",
                  className="status"),
    ] if rows else []
    return html.Div([
        header("production", [("Production", None)]),
        html.Div([
            *search,
            html.Span("Recent runs (local cache) — press + to add one. ",
                      className="status"),
            html.Span(note, className="warn") if note else None,
        ], className="toolbar"),
        html.Div(_grid("runs-grid", columns, rows) if rows
                 else html.Div("No runs yet. Press + at the top right.", className="message"),
                 className="panel"),
    ])



#: A data column's cells: red when nothing can be found there, amber when a
#: stream is missing.
_DATA_TAG_CELL = {"cellClassRules": {"data-bad": "params.data.data_level == 'bad'",
                                     "data-warn": "params.data.data_level == 'warn'"}}


#: What the temperature under the GT title is, by its source.
_TEMPERATURE_NOTES = {
    "weather": "the air there and then (Open-Meteo archive)",
    "typed": "recorded with the experiment",
}


def _temperatureFact(temperatureC: float | None, source: str = "typed",
                     usedC: float | None = None) -> html.Div:
    """The experiment's temperature, large, under the GT title: what the
    barometer's height change is worked out at in the gramushka's floor
    walk (its group's weather temperature, else
    ``recording_settings.temperature_c``; 15 °C without either)."""
    if temperatureC is None:
        value, note = "—", "no temperature recorded (the barometer assumes 15 °C)"
    else:
        value = f"{temperatureC:g} °C"
        note = _TEMPERATURE_NOTES.get(source, _TEMPERATURE_NOTES["typed"])
        if usedC is not None and abs(usedC - temperatureC) > 0.05:
            note += (f"; the walk's GT worked its heights out at {usedC:g} °C, which "
                     "fits the floors better (the air in the shaft)")
    return html.Div([
        html.Span("Temperature", className="fact-label"),
        html.Span(value, className="fact-value"),
        html.Span(note, className="status"),
    ], className="gt-fact")


def dataTagSpans(tags: list[tuple[str, str]]) -> list[html.Span]:
    """``(text, level)`` data tags as chips."""
    return [html.Span(text, className=f"data-tag {level}") for text, level in tags]


def runPage(run: Any, rows: list[dict]) -> html.Div:
    """A run's entrances: the table on the left, the map on the right. A
    row or a pin shows that entrance on the map; "Open analysis" (or a
    double-click) opens its analysis screen."""
    columns = [
        {"field": "index", "headerName": "#", "minWidth": 50},
        {"field": "time", "minWidth": 160},
        {"field": "event", "minWidth": 95},
        {"field": "data", "headerName": "Data", "minWidth": 130, **_DATA_TAG_CELL,
         "headerTooltip": "what the fetch brought nothing of in the entrance's "
                          "±20 min window (empty: everything came)"},
        {"field": "rides", "headerName": "elevator rides", "minWidth": 110,
         "headerTooltip": "the rides found around the entrance, as edited",
         "cellClass": "rides-cell"},
        {"field": "accepted", "minWidth": 90},
        {"field": "net_m", "headerName": "net Δh m", "valueFormatter": _SIGNED_2,
         "minWidth": 95},
        {"field": "note", "minWidth": 120},
    ]
    from .times import formatLocal
    facts = [
        f"user {run.user_id}",
        f"{formatLocal(run.start_ms)} → {formatLocal(run.end_ms)}",
        f"{run.gps_fixes} GPS fixes",
        f"{len(run.entrances)} house entrance(s)",
        f"{run.segmentor} → {run.predictor}",
    ]
    if run.center_lat is not None:
        facts.append(f"centre {run.center_lat:.5f}, {run.center_lon:.5f} (1 km)")
    withRides = sum(1 for r in rows if r["rides"])
    noData = sum(1 for r in rows if r["data_level"] == "bad")
    return html.Div([
        header("production", [("Production", "/production"), (run.run_id, None)]),
        dcc.Store(id="run-id", data=run.run_id),
        dcc.Store(id="run-selected"),
        html.Div([
            html.Span(" · ".join(facts), className="status"),
            html.Span(run.source_note, className="warn") if run.source_note else None,
            html.Span(run.error, className="error") if run.error else None,
            html.Span(f"{noData} of {len(rows)} entrance(s) came back without sensor data",
                      className="data-tag bad") if noData else None,
        ], className="toolbar"),
        html.Div([
            dcc.Checklist(id="only-rides", value=[], className="radio",
                          options=[{"label": f" only entrances with elevator rides "
                                             f"({withRides} of {len(rows)})",
                                    "value": "on"}]),
            html.Button("Open analysis", id="open-entrance", className="primary",
                        disabled=True, title="Open the picked entrance's analysis "
                                             "screen (or double-click its row) — its "
                                             "PDF report is there"),
        ], className="toolbar wrap run-bar"),
        html.Div([
            html.Div([
                html.Div([html.H3("House entrances"),
                          html.Span("click one to see it on the map",
                                    className="status")], className="section-head"),
                _grid("entrances-grid", columns, rows, height="62vh",
                      rowClassRules={"no-rides": "params.data.rides == 0"}),
            ], className="panel"),
            html.Div([
                html.Div([
                    html.Span("Entrance", className="status"),
                    dcc.Checklist(id="entrance-layers", value=DEFAULT_ENTRANCE_LAYERS,
                                  inline=True, className="radio",
                                  options=[{"label": f" {label}", "value": key}
                                           for key, label in ENTRANCE_LAYERS.items()]),
                ], className="toolbar wrap layers-bar"),
                dcc.Graph(id="run-map", style={"height": "56vh"},
                          config={"scrollZoom": True, "displaylogo": False}),
                html.Div(id="entrance-summary", className="entrance-summary"),
            ], className="panel"),
        ], className="two-columns"),
    ])


def analysisPage(target: dict, crumbs: list[tuple[str, str | None]], info: str,
                 active: str, initialFocus: list[float] | None = None,
                 dataTags: list[tuple[str, str]] = (),
                 temperatureC: float | None = None,
                 temperatureSource: str = "typed",
                 gtTemperatureC: float | None = None) -> html.Div:
    """The analysis screen of an experiment or a production entrance.
    ``dataTags`` (``(text, level)``) say what a production entrance's fetch
    came back without; ``temperatureC`` is an experiment's recorded
    temperature, shown under the GT title."""
    experiment = target["kind"] == "experiment"
    hidden = {} if experiment else {"display": "none"}
    rideColumns = [
        {"field": "time", "headerName": "start", "minWidth": 82, "tooltipField": "start"},
        {"field": "source", "headerName": "by", "minWidth": 72,
         "headerTooltip": "found: the segmentor · edited: a found one moved by hand "
                          "· manual: marked by hand"},
        {"field": "duration_s", "headerName": "dur s", "minWidth": 62},
        {"field": "direction", "headerName": "dir", "minWidth": 56},
        {"field": "height_m", "headerName": "Δh m", "valueFormatter": _SIGNED_2, "minWidth": 66},
        {"field": "ci_m", "headerName": "±CI", "valueFormatter": _NUMBER_2, "minWidth": 56},
        {"field": "accepted", "headerName": "ok", "minWidth": 48, "tooltipField": "reason"},
        {"field": "gt_m", "headerName": "GT m", "valueFormatter": _SIGNED_2,
         "minWidth": 64, "hide": not experiment},
    ]
    # start / end show the time of day (the full time when edited, and on hover),
    # so the barometer and floor columns fit next to them
    clock = {"function": "params.value ? params.value.slice(11) : ''"}
    gtColumns = [
        {"field": "start", "editable": True, "minWidth": 100, "valueFormatter": clock,
         "tooltipField": "start"},
        {"field": "end", "editable": True, "minWidth": 100, "valueFormatter": clock,
         "tooltipField": "end"},
        {"field": "height_diff_m", "headerName": "Δh m", "editable": True,
         "cellEditor": "agNumberCellEditor", "valueFormatter": _SIGNED_2, "minWidth": 70},
        {"field": "baro_m", "headerName": "baro Δh", "valueFormatter": _SIGNED_2,
         "minWidth": 74, "hide": not experiment,
         "headerTooltip": "the barometer's height change over the ride (m; level to level, "
                          "at the walk's temperature); filled when the GT is saved"},
        {"field": "floors", "headerName": "floors", "minWidth": 160, "hide": not experiment,
         "tooltipField": "floors", "cellClassRules": {"flagged": "params.data.flagged"},
         "headerTooltip": "the plan's floors the ride goes between, walked from the start "
                          "floor with the barometer (red: it landed over 1.5 m off)"},
        {"field": "snap_m", "headerName": "off floor m", "valueFormatter": _NUMBER_2,
         "minWidth": 82, "hide": not experiment,
         "cellClassRules": {"flagged": "params.data.flagged"},
         "headerTooltip": "how far the barometer's estimate landed from that floor"},
        {"field": "type", "editable": True, "minWidth": 70,
         "cellEditor": "agSelectCellEditor", "cellEditorParams": {"values": ["up", "down"]}},
        {"field": "description", "editable": True, "minWidth": 120},
    ]
    suggestionColumns = [
        {"field": "time", "headerName": "start", "minWidth": 82, "tooltipField": "start"},
        {"field": "duration_s", "headerName": "dur s", "minWidth": 62},
        {"field": "direction", "headerName": "dir", "minWidth": 56},
        {"field": "height_m", "headerName": "Δh baro m", "valueFormatter": _SIGNED_2,
         "minWidth": 90},
    ]
    left = html.Div([
        html.Div(dcc.Graph(id="map", style={"height": "340px"},
                           config={"scrollZoom": True, "displaylogo": False}),
                 className="panel map-panel"),
        html.Div([
            html.Div([html.H3("Segments"), html.Span(id="rides-summary", className="status")],
                     className="section-head"),
            _grid("rides-grid", rideColumns, [], height="260px",
                  options={"rowSelection": "multiple"}),
            html.Div([
                html.Button("Edit", id="seg-edit",
                            title="Change the selected segment's start and end"),
                html.Button("Delete", id="seg-delete", className="danger",
                            title="Delete the selected segments (ctrl / cmd-click "
                                  "selects several)"),
                html.Button("Restore found", id="seg-restore",
                            title="Undo every delete and edit of the segments the "
                                  "segmentor found (the ones added by hand stay)"),
                html.Span("to add one: Mark segment, then drag on the graphs",
                          className="status hint-right"),
            ], className="buttons"),
        ], className="panel"),
        html.Div([
            html.Div([html.H3("Ground truth"), html.Span(id="gt-badge", className="badge")],
                     className="section-head"),
            _temperatureFact(temperatureC, temperatureSource, gtTemperatureC),
            _grid("gt-grid", gtColumns, [], height="260px",
                  options={"rowSelection": "multiple",
                           "stopEditingWhenCellsLoseFocus": True}),
            html.Div([
                html.Button("Delete selected", id="gt-delete"),
                html.Button("Save locally", id="gt-save", className="primary"),
                html.Button("Discard local edits", id="gt-discard"),
                html.Button("Push to Supabase…", id="gt-push", className="danger"),
            ], className="buttons"),
            dcc.ConfirmDialog(id="gt-push-confirm"),
            html.Div(id="gt-status", className="status"),
        ], className="panel", style=hidden),
        html.Div([
            html.Div([html.H3("GT suggestions (barometer)"),
                      html.Span("rides the barometer finds that the GT lacks",
                                className="status")], className="section-head"),
            _grid("sugg-grid", suggestionColumns, [], height="200px"),
            html.Div([html.Button("Add selected to GT", id="sugg-add")], className="buttons"),
        ], className="panel", style=hidden),
    ], className="left-column")

    def dropdown(dropdownId: str, options, value, width: str, label: str) -> html.Label:
        return html.Label([label, dcc.Dropdown(
            id=dropdownId, options=list(options), value=value, clearable=False,
            style={"width": width})], className="field")

    def group(label: str, *buttons: html.Button) -> html.Div:
        return html.Div([html.Span(label, className="group-label"), *buttons],
                        className="btn-group")

    bandKinds = (["found", "edited", "manual"] + (["gt", "suggestion"] if experiment else [])
                 + ["mark"])
    right = html.Div([
        html.Div([
            dropdown("segmentor", SEGMENTORS, DEFAULT_SEGMENTOR, "190px", "segmentor"),
            dropdown("predictor", PREDICTORS, DEFAULT_PREDICTOR, "190px", "predictor"),
            html.Button("Re-run", id="rerun", title="Recompute the analysis (ignore the cache)"),
            dropdown("reconstruct", RECONSTRUCTS, DEFAULT_RECONSTRUCT, "140px",
                     "vertical a filter"),
            html.Span(id="analysis-status", className="status"),
        ], className="toolbar wrap settings-bar"),
        html.Div([
            dcc.RadioItems(
                id="drag-mode", value="zoom", inline=True, className="segmented",
                options=[{"label": "Zoom", "value": "zoom"},
                         {"label": "Pan", "value": "pan"},
                         {"label": "Mark segment", "value": "mark"}]),
            group("time",
                  html.Button("◀", id="pan-left", title="Move left (half a view)"),
                  html.Button("▶", id="pan-right", title="Move right (half a view)"),
                  html.Button("−", id="zoom-x-out", title="Zoom the time axis out"),
                  html.Button("+", id="zoom-x-in", title="Zoom the time axis in")),
            group("values",
                  html.Button("−", id="zoom-y-out", title="Zoom every graph's y axis out"),
                  html.Button("+", id="zoom-y-in", title="Zoom every graph's y axis in"),
                  html.Button("Fit", id="zoom-y-auto", title="Fit every y axis to its data")),
            html.Button("Show all", id="reset-zoom", title="The whole session"),
            html.Div(className="spacer"),
            dcc.Checklist(
                id="graph-rows", value=list(DEFAULT_GRAPH_ROWS), inline=True,
                className="chips", persistence="graph-rows", persistence_type="local",
                options=[{"label": label, "value": key} for key, label in GRAPH_ROWS.items()]),
        ], className="toolbar wrap graph-bar"),
        html.Div([
            html.Div([_swatch(kind) for kind in bandKinds], className="band-legend"),
            html.Div(className="spacer"),
            html.Span(id="mark-status", className="status"),
            html.Span(id="mode-hint", className="status mode-hint"),
        ], className="toolbar legend-bar"),
        dcc.Loading(dcc.Graph(id="sensors", config={
            "displaylogo": False, "scrollZoom": True,
            # dragging is set by the mode switch above; zoom / pan by the buttons
            "modeBarButtonsToRemove": ["zoom2d", "pan2d", "select2d", "lasso2d",
                                       "zoomIn2d", "zoomOut2d", "autoScale2d"]}),
                    type="dot", delay_show=400),
        html.Div([
            html.Div([html.H3("Ride detail"), html.Span(id="detail-status", className="status")],
                     className="section-head"),
            dcc.Loading(dcc.Graph(id="ride-detail", config={"displaylogo": False}),
                        type="dot", delay_show=300),
        ], className="detail"),
        _walkShell(hidden),
        _gramushkaSection(hidden),
        _markDialog(),
    ], className="right-column panel")

    production = target["kind"] == "production"
    return html.Div([
        header(active, crumbs),
        html.Div([
            html.Span(info, className="status"),
            *dataTagSpans(list(dataTags)),
            html.Div(className="spacer"),
            dcc.Loading(html.Span(id="entrance-pdf-status", className="status"),
                        type="dot", delay_show=200),
            # a production entrance's report; experiments have none (yet)
            html.Button("Download PDF report", id="entrance-pdf",
                        style={} if production else {"display": "none"},
                        title="This entrance's report (Hebrew): its segments as shown "
                              "here — the segmentor / predictor picked, the deletes, "
                              "edits and manual segments — a page per ride"),
        ], className="toolbar info-bar"),
        dcc.Download(id="entrance-pdf-download"),
        dcc.Store(id="target", data=target),
        dcc.Store(id="analysis-store"),
        dcc.Store(id="segments-store"),
        dcc.Store(id="editing-store"),
        dcc.Store(id="mark-store"),
        dcc.Store(id="view-store", data={"x0": None, "x1": None, "rev": 0}),
        dcc.Store(id="focus-store", data=initialFocus),
        dcc.Store(id="initial-focus", data=initialFocus),
        dcc.Store(id="gt-saved-store"),
        dcc.Store(id="detail-store"),
        dcc.Store(id="graph-action"),
        html.Div([left, right], className="analysis"),
    ])


def _gramushkaSection(style: dict) -> html.Div:
    """Under the graphs (experiments only): the building's plan next to the
    floors read off it, then the experiment's GT rides walked over the
    floors. Filled (or folded away, without a gramushka) by a callback."""
    floors = html.Div([
        html.Div([html.H4("Floors read off the plan"),
                  html.Span(id="gramushka-floors-note", className="status")],
                 className="section-head"),
        html.P(id="gramushka-floors-empty", className="status"),
        html.Div(_grid("gramushka-floors", [
            {"field": "floor", "minWidth": 120},
            {"field": "elevation_m", "headerName": "elevation m",
             "valueFormatter": _SIGNED_2, "minWidth": 90},
            {"field": "step_m", "headerName": "up from below m",
             "valueFormatter": _NUMBER_2, "minWidth": 100},
            {"field": "page", "minWidth": 60,
             "headerTooltip": "the PDF page it was read from — click to show it"},
            {"field": "note", "minWidth": 90},
        ], [], height="520px"), id="gramushka-floors-box"),
    ], className="gramushka-floors")
    walk = html.Div([
        html.Div([html.H4("The GT rides on the floors"),
                  html.Span(id="gramushka-rides-count", className="status")],
                 className="section-head"),
        html.Div(id="gramushka-how"),
        dcc.Graph(id="gramushka-walk", figure=emptyFigure(""),
                  config={"displaylogo": False, "scrollZoom": True}),
        _grid("gramushka-rides", gramushkaRideColumns(False), [], height="300px",
              rowClassRules={"flagged": "params.data.flagged"}),
    ], className="gramushka-walk-box")
    return html.Div([
        html.Div([html.H3("Gramushka"),
                  dcc.Loading(html.Span("loading…", id="gramushka-status",
                                        className="status"), type="dot", delay_show=300)],
                 className="section-head"),
        html.Div([
            html.Div([
                html.Div(html.Iframe(id="gramushka-pdf", className="gramushka-pdf"),
                         className="pdf-box"),
                floors,
            ], className="gramushka"),
            walk,
        ], id="gramushka-body"),
    ], id="gramushka-section", className="detail", style=style)


def gramushkaRideColumns(snapped: bool) -> list[dict]:
    """The walk table's columns; the floor ones only once there are floors."""
    return [
        {"field": "ride", "headerName": "#", "minWidth": 46, "tooltipField": "start"},
        {"field": "time", "headerName": "start", "minWidth": 76, "tooltipField": "start"},
        {"field": "direction", "headerName": "dir", "minWidth": 54},
        {"field": "gap_m", "headerName": "before m", "valueFormatter": _SIGNED_2,
         "minWidth": 72, "hide": not snapped,
         "cellClassRules": {"walked": "params.data.walked"},
         "headerTooltip": "the barometer's change since the previous ride; bold "
                          "when it reached another floor (stairs)"},
        {"field": "gt_m", "headerName": "GT Δh", "valueFormatter": _SIGNED_2,
         "minWidth": 70},
        {"field": "barometer_m", "headerName": "baro Δh", "valueFormatter": _SIGNED_2,
         "minWidth": 74, "headerTooltip": "at the experiment's temperature"},
        {"field": "floors", "headerName": "from → to", "minWidth": 150, "hide": not snapped},
        {"field": "height_m", "headerName": "floors Δh", "valueFormatter": _SIGNED_2,
         "minWidth": 76, "hide": not snapped},
        {"field": "snap_m", "headerName": "snap m", "valueFormatter": _NUMBER_2,
         "minWidth": 66, "hide": not snapped},
        {"field": "to_m", "headerName": "at m", "valueFormatter": _SIGNED_2,
         "minWidth": 64, "headerTooltip": "the height after the ride"},
    ]


def gramushkaFloorsNote(extraction: Extraction | None) -> tuple[Any, str]:
    """What the floors part says next to its title, and in place of the
    table while nothing was extracted."""
    if extraction is None:
        return (html.Span("not extracted yet", className="badge"),
                "Once the floors are read off this plan — each floor's name, its "
                "elevation from the plan's ±0.00 and the page it is on — they are "
                "listed here, drawn on the profile below, and every GT ride is placed "
                "on the floors it went between.")
    made = " · ".join(x for x in (extraction.method, extraction.extracted_by,
                                   extraction.extracted_at) if x)
    return made or f"{len(extraction.floors)} floors", ""


def gramushkaHow(walk: FloorWalk, temperatureC: float | None) -> list[Any]:
    """How the walk was made, and what went wrong on the way."""
    temperature = (f"at {temperatureC:g} °C" if temperatureC is not None
                   else "at 15 °C: the experiment has no temperature")
    how = (f"From the start floor, {walk.start_floor} ({walk.start_m:+.2f} m), at the "
           f"recording's start: the barometer's height change ({temperature}) is added "
           f"and snapped to the nearest floor, over each ride and between rides "
           f"(stairs). A ride's Δh is the floor it ends at minus the floor it starts "
           f"at; ride ends snapped further than {SNAP_FLAG_M:g} m are flagged (red). "
           f"Click a ride to see it on the graphs." if walk.snapped else
           f"No floors to snap to yet: the line adds up the GT's Δh from the start "
           f"(0 m); a circle is where the barometer ({temperature}) puts the ride's "
           f"end. Click a ride to see it on the graphs.")
    return [html.P(how, className="status")] + [html.Div(n, className="warn")
                                                for n in walk.notes]


def gramushkaPdfUrl(experimentId: int, page: int | None = None) -> str:
    """Where the browser gets the experiment's gramushka PDF (served by the
    app); ``page`` opens it at that page."""
    url = f"/gramushka/{int(experimentId)}.pdf"
    return f"{url}?page={int(page)}#page={int(page)}" if page else url


def _swatch(kind: str) -> html.Span:
    """One entry of the band legend: a swatch drawn like the band, its name."""
    style = BAND_STYLES[kind]
    line = style.get("line", {})
    width = line.get("width", 0)
    border = (f"{width}px {'dashed' if line.get('dash') in ('dash', 'dot') else 'solid'} "
              f"{line.get('color')}" if width else "1px solid transparent")
    return html.Span([html.Span(className="swatch", style={
        "background": style["fillcolor"], "border": border}), BAND_LABELS[kind]],
        className="legend-item")


def _markDialog() -> html.Div:
    """The popup that approves the interval just marked on the graphs (or a
    segment being edited): its start and end can be typed (a time of day;
    Enter shows it on the graphs), then it is added as a segment (or saved
    as the edited one's new interval), or for an experiment added to the
    GT. Shown only while there is something to approve."""
    def timeField(label: str, inputId: str) -> html.Label:
        return html.Label([label, dcc.Input(
            id=inputId, type="text", debounce=True, placeholder="HH:MM:SS.mmm",
            autoComplete="off", spellCheck=False, className="time-field")],
            className="field block")

    return html.Div(html.Div([
        html.Div([html.H2(id="mark-title"), html.Span(id="mark-date", className="status")],
                 className="modal-head"),
        html.Div([timeField("Start", "mark-start"), timeField("End", "mark-end")],
                 className="row"),
        html.Div(id="mark-range", className="status mark-length"),
        html.Div([
            html.Span("Direction", className="field-label"),
            dcc.RadioItems(id="mark-direction", value="auto", inline=True,
                           className="segmented small",
                           options=[{"label": "auto", "value": "auto"},
                                    {"label": "↑ up", "value": "up"},
                                    {"label": "↓ down", "value": "down"}]),
        ], className="direction-row"),
        dcc.Loading(html.Div(id="mark-error", className="error"), type="dot",
                    delay_show=150),
        html.Div([
            html.Button("Add to ground truth", id="mark-add-gt",
                        title="Add the interval to this experiment's GT "
                              "(Save locally to keep it)"),
            html.Div(className="spacer"),
            html.Button("Cancel", id="mark-cancel"),
            html.Button("Save changes", id="mark-save-edit", className="primary",
                        title="Move the segment to this interval and predict its Δh again"),
            html.Button("Add segment", id="mark-add", className="primary",
                        title="Add the interval as a segment, with its Δh"),
        ], className="buttons mark-actions"),
    ], className="modal mark-modal"), id="mark-dialog", className="modal-backdrop mark-backdrop",
        style={"display": "none"})


def _newRunModal() -> html.Div:
    def field(label: str, inputId: str, placeholder: str, **kw) -> html.Label:
        return html.Label([label, dcc.Input(id=inputId, placeholder=placeholder,
                                            type="text", **kw)], className="field block")
    return html.Div(html.Div([
        html.H2("New production run"),
        field("User id", "new-run-user", "the production user id"),
        field("Start time (local)", "new-run-start", "YYYY-MM-DD HH:MM"),
        field("End time (local)", "new-run-end", "YYYY-MM-DD HH:MM"),
        html.Div([
            field("Lat (optional)", "new-run-lat", "32.0853"),
            field("Long (optional)", "new-run-lon", "34.7818"),
        ], className="row"),
        html.P("With lat/long, only house entrances within 1 km of it are kept.",
               className="status"),
        dcc.Checklist(id="new-run-refetch", value=[], className="radio",
                      options=[{"label": " fetch and analyse again (otherwise the "
                                         "stored run of the same request opens, and "
                                         "earlier runs' data is reused)",
                                "value": "on"}]),
        dcc.Loading(html.Div(id="new-run-status", className="status"), type="dot"),
        html.Div([
            html.Button("Cancel", id="new-run-cancel"),
            html.Button("Run", id="new-run-submit", className="primary"),
        ], className="buttons right"),
    ], className="modal"), id="new-run-modal", className="modal-backdrop",
        style={"display": "none"})


# --------------------------------------------------------------------------
# An experiment's walk (its experiment group)
# --------------------------------------------------------------------------

#: A step's status that needs a look.
_STEP_WARN = {"flagged", "failed", "manual", "pending"}


def _walkShell(style: dict) -> html.Div:
    """Under the graphs (experiments only): the walk the experiment was
    recorded in. Filled by a callback (:func:`walkSection`)."""
    return html.Div([
        html.Div([html.H3("Walk"),
                  dcc.Loading(html.Span("loading…", id="walk-status", className="status"),
                              type="dot", delay_show=300)], className="section-head"),
        html.Div(id="walk-body"),
    ], id="walk-section", className="detail", style=style)


def _fact(label: str, value: Any, note: Any = "") -> html.Div:
    return html.Div([html.Span(label, className="fact-label"),
                     html.Span(value, className="fact-value"),
                     html.Span(note, className="status")], className="gt-fact")


def _small(label: str, value: Any) -> html.Div:
    return html.Div([html.Span(label + " ", className="fact-label"), html.Span(value)],
                    style={"marginBottom": "4px", "fontSize": "13px"})


def walkSection(view: Any, figure: Any, current: int) -> tuple[str, list]:
    """The walk (:class:`~pyramidElevatorApp.data.uiData.groups.WalkView`)
    of experiment ``current``: ``(status line, children)``."""
    record, building, gt = view.record, view.building, view.record.gt
    group = record.group
    position = record.location.position if record.location else None
    temperature = record.temperature

    if position:
        placed = f"{position.lat:.5f}, {position.lon:.5f} ({position.source})"
    elif building is not None and building.lat is not None:
        placed = f"{building.lat:.5f}, {building.lon:.5f} (its building's: no GPS)"
    else:
        placed = "none: no GPS fix, and no neighbouring walk"
    where = [_small("Position", placed)]
    if record.location and record.location.started_outdoors is not None:
        where.append(_small("Started", "outdoors" if record.location.started_outdoors
                            else "indoors"))
    if building is not None:
        where += [
            _small("Building", building.name or building.id),
            _small("Address", ", ".join(x for x in (building.address, building.city) if x)),
            _small("Block / parcel", f"{building.block or '?'} / {building.parcel or '?'}"),
        ]
    else:
        where.append(_small("Building", "not found yet"))
    if temperature and temperature.value_c is not None:
        tValue = f"{temperature.value_c:g} °C"
        tNote = (f"{temperature.min_c:g}–{temperature.max_c:g} °C over the walk; "
                 if temperature.min_c is not None else "")
        tNote += "the air there and then (Open-Meteo archive)"
        if record.typed.get("temperature_c") is not None:
            tNote += f"; typed {record.typed['temperature_c']} °C"
        if gt and gt.temperature_c is not None and abs(gt.temperature_c - temperature.value_c) > 0.05:
            tNote += f"; the GT used {gt.temperature_c:g} °C (fits the floors better)"
    else:
        tValue, tNote = "—", "none yet"
    steps = html.Div([
        html.Span(f"{s} {record.status.get(s) or '—'}",
                  className="warn" if record.status.get(s) in _STEP_WARN else "status",
                  style={"marginRight": "12px"})
        for s in ("locate", "weather", "building", "plan", "floors", "gt")])
    whereBox = html.Div([
        html.H4("Where and when"),
        _fact("Temperature", tValue, tNote),
        *where,
        _small("Flags", ", ".join(record.flags) or "none"),
        steps,
    ])

    memberColumns = [
        {"field": "id", "maxWidth": 75}, {"field": "phone", "minWidth": 100},
        {"field": "user", "minWidth": 100},
        {"field": "barometer", "maxWidth": 115},
        {"field": "offset_s", "headerName": "clock s", "maxWidth": 85,
         "headerTooltip": "its clock against the GT's reference phone"},
        {"field": "gt_rides", "headerName": "GT rides", "maxWidth": 90,
         "headerTooltip": "the walk's GT rides inside this recording"},
        {"field": "local_gt", "headerName": "GT", "maxWidth": 75,
         "headerTooltip": "edited: the walk's GT is saved as its local GT edit (not pushed)"},
    ]
    membersBox = html.Div([
        html.Div([html.H4("Its recordings"),
                  html.Span("click one to open it", className="status")],
                 className="section-head"),
        _grid("walk-recordings", memberColumns, view.members,
              height=f"{60 + 42 * max(1, len(view.members))}px",
              rowClassRules={"walked": f"params.data.id == {int(current)}"}),
    ])

    if gt and gt.rides:
        ok, n = view.fit
        gtFacts = html.Div([
            _fact("Start floor", gt.start_floor or "—", gt.start_floor_source),
            _fact("Rides", str(n), f"{ok} land within 0.7 m of a floor"
                  if gt.snapped else "not snapped: no floors yet"),
        ], style={"display": "flex", "gap": "32px", "flexWrap": "wrap"})
    else:
        gtFacts = html.Div("No walk GT yet: " + ("; ".join(gt.notes) if gt and gt.notes else
                           "it is made once the building's floors are read off its plan."),
                           className="status")
    rideColumns = [
        {"field": "ride", "headerName": "#", "maxWidth": 60},
        {"field": "time", "headerName": "start", "maxWidth": 95},
        {"field": "seconds", "headerName": "s", "maxWidth": 65},
        {"field": "direction", "headerName": "dir", "maxWidth": 75},
        {"field": "floors", "minWidth": 170},
        {"field": "height_m", "headerName": "Δh m", "maxWidth": 90, "valueFormatter": _SIGNED_2},
        {"field": "source", "headerName": "Δh from", "maxWidth": 105,
         "headerTooltip": "floors: the plan's floor difference (the ride ends on a floor); "
                          "barometer: the barometer's height at the walk's temperature (no "
                          "floor within 1.5 m, or no floors yet)"},
        {"field": "snap_m", "headerName": "snap m", "maxWidth": 90, "valueFormatter": _NUMBER_2,
         "cellClassRules": {"flagged": "params.value > 0.7"}},
        {"field": "phones", "maxWidth": 85,
         "headerTooltip": "phones whose walk lands on this floor / phones that saw the ride"},
    ]
    rideRows = tables.walkGtRows(gt.rides if gt else [])
    lists = []
    if gt and gt.dropped:
        lists.append(html.Details([html.Summary(f"Left out ({len(gt.dropped)})"),
                                   html.Ul([html.Li(d) for d in gt.dropped])]))
    if gt and gt.notes:
        lists.append(html.Details([html.Summary(f"Notes ({len(gt.notes)})"),
                                   html.Ul([html.Li(n) for n in gt.notes])]))
    if view.problems:
        lists.append(html.Ul([html.Li(p, className="error") for p in view.problems]))
    lists.append(html.Details([
        html.Summary(f"Log ({len(record.log)} lines)"),
        html.Pre("\n".join(record.log), style={"whiteSpace": "pre-wrap", "fontSize": "12px"}),
    ]))

    phones = len({m.device for m in group.members})
    status = " · ".join(x for x in (
        record.id, f"{phones} phone{'s' if phones != 1 else ''}",
        f"{round((group.end_ms - group.start_ms) / 60000.0, 1)} min",
        "old lab walk" if group.legacy else "") if x)
    return status, [
        html.Div([html.Div(whereBox, style={"paddingRight": "12px"}), membersBox],
                 className="two-columns"),
        html.Div([html.H4("Every phone's barometer and the walk's GT"),
                  html.Span("on the walk's clock; a copied recording starts hidden",
                            className="status")], className="section-head"),
        gtFacts,
        dcc.Graph(id="walk-graph", figure=figure, config={"displaylogo": False}),
        _grid("walk-rides", rideColumns, rideRows,
              height=f"{60 + 42 * max(1, len(rideRows))}px") if rideRows else html.Div(),
        *lists,
    ]
