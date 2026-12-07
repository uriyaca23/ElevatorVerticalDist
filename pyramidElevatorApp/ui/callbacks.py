"""What each click does: the routing, the lists, the analysis screen.

Only UI here: every result comes from :mod:`pyramidElevatorApp.data` (which calls the
``pyramidElevatorDist`` library for the algorithms)."""
from __future__ import annotations

import logging
import re
import time
from typing import Any

from dash import ClientsideFunction, Dash, Input, Output, State, ctx, dcc, html, no_update
from dash.exceptions import PreventUpdate

from pyramidElevatorDist.exceptions import DataNotFoundError
from pyramidElevatorApp.data.uiData import groups as walks
from pyramidElevatorApp.data.uiData import gt as gtData
from pyramidElevatorApp.data.uiData import sessions
from pyramidElevatorApp.data.dbFetching import dbFetchProd
from pyramidElevatorApp.data.dbFetching.dbFetchingExperiment import (
    RemoteFetchError, getExperiments, getMetadata,
)
from pyramidElevatorApp.data.uiData.gramushka import experimentPlan
from pyramidElevatorApp.data.uiData.production import report, runs
from pyramidElevatorApp.data.uiData.rides import Analysis, Ride, summary

from . import layout, tables, times
from .configTypes import (
    DEFAULT_GRAPH_ROWS, DEFAULT_RECONSTRUCT, MAP_PAD_MIN, TIMEZONE, ZOOM_PAD_S,
)
from .figures import emptyFigure, floorWalkFigure, rideDetailFigure, sensorFigure, walkFigure
from .mapLayers import gpsMap, pinId

__all__ = ["register", "route", "gramushkaPdf", "gramushkaSection"]

log = logging.getLogger(__name__)

_X_RANGE = re.compile(r"^xaxis\d*\.range\[([01])\]$")


def _error(text: str) -> html.Span:
    return html.Span(text, className="error")


def _describe(e: Exception) -> str:
    return str(e) if isinstance(e, (ValueError, DataNotFoundError, RemoteFetchError,
                                    PermissionError)) else f"{type(e).__name__}: {e}"


# --------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------

def route(path: str | None):
    """The page at ``path``."""
    parts = [p for p in (path or "/").split("/") if p]
    try:
        if not parts:
            return layout.homePage()
        if parts[0] == "experiments" and len(parts) <= 2:
            return _experimentsPage() if len(parts) == 1 else _experimentScreen(parts[1])
        if parts[0] == "production" and len(parts) <= 3:
            if len(parts) == 1:
                return layout.productionPage(
                    tables.runRows([sessions.currentRun(r) for r in runs.listRuns()]),
                    dbFetchProd.sourceNote())
            if len(parts) == 2:
                return _runPage(parts[1])
            return _entranceScreen(parts[1], parts[2])
    except (ValueError, DataNotFoundError, RemoteFetchError) as e:
        return layout.messagePage(_describe(e), parts[0] if parts else None)
    except Exception as e:  # keep the app up; show what broke
        log.exception("rendering %s", path)
        return layout.messagePage(_describe(e), parts[0] if parts else None)
    return layout.messagePage(f"There is no page at {path}.")


def _experimentsPage(forceUpdate: bool = False):
    return layout.experimentsPage(tables.experimentRows(getExperiments(forceUpdate)),
                                  walks.listWalks())


def _experimentScreen(idText: str):
    if not idText.isdigit():
        raise ValueError(f"{idText!r} is not an experiment id")
    meta = getMetadata(int(idText))
    row = tables.experimentRows(_oneRow(meta))[0]
    info = " · ".join(x for x in (
        f"experiment {row['id']}", row["user"], row["device"], row["start"],
        f"{row['minutes']} min" if row["minutes"] is not None else "",
        row["sensors"]) if x)
    return layout.analysisPage(
        sessions.experimentTarget(int(idText)),
        [("Experiments", "/experiments"), (f"#{idText} {row['user']}", None)],
        info, "experiments", temperatureC=row["temperature_c"],
        temperatureSource=row["temperature_source"], gtTemperatureC=row["gt_temperature_c"])


#: What the gramushka section's callback fills, in its order.
_GRAMUSHKA_OUTPUTS = (
    ("gramushka-status", "children"), ("gramushka-body", "style"),
    ("gramushka-pdf", "src"), ("gramushka-floors-note", "children"),
    ("gramushka-floors-empty", "children"), ("gramushka-floors-box", "style"),
    ("gramushka-floors", "rowData"), ("gramushka-rides-count", "children"),
    ("gramushka-how", "children"), ("gramushka-walk", "figure"),
    ("gramushka-rides", "rowData"), ("gramushka-rides", "columnDefs"),
)


def gramushkaSection(target: dict, currentSrc: str | None = None) -> dict:
    """What an experiment's gramushka section shows, by (component id,
    property) of :data:`_GRAMUSHKA_OUTPUTS`; what is left out stays. The
    PDF is not loaded again while it shows (``currentSrc``, maybe at a
    page)."""
    hidden = {"display": "none"}
    try:
        view = sessions.gramushkaView(target)
    except Exception as e:
        log.exception("the gramushka of %s", target)
        return {("gramushka-status", "children"):
                _error(f"couldn't load the gramushka: {_describe(e)}"),
                ("gramushka-body", "style"): hidden}
    if view.pdf is None:
        return {("gramushka-status", "children"):
                "none: no PDF was uploaded for this experiment in the Shaft Lab web "
                "app, and its metadata names no building plan",
                ("gramushka-body", "style"): hidden}
    walk, extraction = view.walk, view.extraction
    note, empty = layout.gramushkaFloorsNote(extraction)
    src = layout.gramushkaPdfUrl(view.experiment_id)
    status = " · ".join((   # the temperature is under the GT title
        f"plan {view.name}",
        f"start floor {view.start_floor}" if view.start_floor else "no start floor"))
    return {
        ("gramushka-status", "children"): status,
        ("gramushka-body", "style"): {},
        ("gramushka-pdf", "src"): no_update if (currentSrc or "").startswith(src) else src,
        ("gramushka-floors-note", "children"): note,
        ("gramushka-floors-empty", "children"): empty,
        ("gramushka-floors-box", "style"): {} if extraction else hidden,
        ("gramushka-floors", "rowData"): tables.floorRows(extraction),
        ("gramushka-rides-count", "children"): f"{len(walk.steps)} rides",
        ("gramushka-how", "children"): layout.gramushkaHow(walk, view.temperature_c),
        ("gramushka-walk", "figure"): floorWalkFigure(
            walk, extraction.floors if extraction else None),
        ("gramushka-rides", "rowData"): tables.walkRows(walk),
        ("gramushka-rides", "columnDefs"): layout.gramushkaRideColumns(walk.snapped),
    }


def gramushkaPdf(experimentId: int):
    """The experiment's gramushka PDF (``/gramushka/<id>.pdf``), for the
    gramushka section's viewer; 404 when it has none."""
    from flask import Response, abort
    try:
        plan = experimentPlan(experimentId)
    except (DataNotFoundError, RemoteFetchError) as e:
        log.warning("the gramushka of experiment %s: %s", experimentId, e)
        abort(404)
    if plan is None:
        abort(404)
    return Response(plan.data, mimetype="application/pdf", headers={
        "Content-Disposition": f'inline; filename="{plan.name}.pdf"',
        "Cache-Control": "private, max-age=86400"})


def _oneRow(meta: dict):
    import pandas as pd
    return pd.DataFrame([meta])


def _runPage(runId: str):
    run = sessions.currentRun(runs.loadRun(runId))
    return layout.runPage(run, tables.entranceRows(run.entrances))


def _entranceMarker(entrance) -> dict:
    event = tables.eventName(entrance)
    return {"lat": entrance.lat, "lon": entrance.lon,
            "label": f"#{entrance.index} {event}",
            "hover": f"#{entrance.index} {event} {times.formatLocal(entrance.timestamp_ms)}",
            "color": "#d62728" if event == "arrival" else "#9467bd"}


def _entranceScreen(runId: str, indexText: str):
    if not indexText.isdigit():
        raise ValueError(f"{indexText!r} is not an entrance number")
    run = runs.loadRun(runId)
    entrance = next((e for e in run.entrances if e.index == int(indexText)), None)
    if entrance is None:
        raise DataNotFoundError(f"run {runId} has no entrance {indexText}")
    event = tables.eventName(entrance)
    info = " · ".join(x for x in (
        f"user {run.user_id}", f"entrance #{entrance.index}: {event} at "
        f"{times.formatLocal(entrance.timestamp_ms)}",
        f"sensors ±{runs.ENTRANCE_WINDOW_MIN} min", run.source_note, entrance.error) if x)
    pad = MAP_PAD_MIN * 60_000
    return layout.analysisPage(
        sessions.entranceTarget(runId, entrance.index),
        [("Production", "/production"), (runId, f"/production/{runId}"),
         (f"entrance #{entrance.index}", None)],
        info, "production",
        initialFocus=[entrance.timestamp_ms - pad, entrance.timestamp_ms + pad],
        dataTags=tables.dataTags(entrance))


# --------------------------------------------------------------------------
# Registration
# --------------------------------------------------------------------------

def register(app: Dash) -> None:
    """Wire every callback into ``app``."""

    @app.callback(Output("page", "children"), Input("url", "pathname"))
    def _route(path):
        return route(path)

    app.server.add_url_rule("/gramushka/<int:experimentId>.pdf", "gramushka-pdf",
                            gramushkaPdf)

    @app.callback([Output(i, prop) for i, prop in _GRAMUSHKA_OUTPUTS],
                  Input("gt-saved-store", "data"), State("target", "data"),
                  State("gramushka-pdf", "src"))
    def _gramushka(_saved, target, src):
        """The experiment's gramushka, walked again whenever its GT is saved."""
        if (target or {}).get("kind") != "experiment":
            raise PreventUpdate
        shown = gramushkaSection(target, src)
        return [shown.get(key, no_update) for key in _GRAMUSHKA_OUTPUTS]

    @app.callback(Output("gramushka-pdf", "src", allow_duplicate=True),
                  Input("gramushka-floors", "cellClicked"),
                  State("gramushka-floors", "rowData"), State("target", "data"),
                  prevent_initial_call=True)
    def _gramushkaPage(cell, rows, target):
        """A floor clicked: the PDF at the page it was read from."""
        row = _row(cell, rows)
        if not row or not row.get("page") or (target or {}).get("kind") != "experiment":
            raise PreventUpdate
        return layout.gramushkaPdfUrl(int(target["id"]), row["page"])

    # ---------------- lists and navigation ----------------

    @app.callback(Output("experiments-data", "data"),
                  Output("experiments-status", "children"),
                  Input("experiments-refresh", "n_clicks"), prevent_initial_call=True)
    def _refreshExperiments(_):
        try:
            experiments = tables.experimentRows(getExperiments(forceUpdate=True))
            walkRows = walks.listWalks()
        except Exception as e:
            return no_update, _error(_describe(e))
        return ({"experiments": experiments, "walks": walkRows},
                layout.experimentsCount(experiments, walkRows) + " (refreshed)")

    @app.callback(Output("experiments-grid", "rowData"), Output("experiments-open", "data"),
                  Input("experiments-grid", "cellClicked"),
                  Input("experiments-open-all", "n_clicks"),
                  Input("experiments-close-all", "n_clicks"),
                  Input("experiments-data", "data"),
                  State("experiments-open", "data"), prevent_initial_call=True)
    def _walkTree(cell, _all, _none, data, opened):
        """A walk clicked opens (or closes) it to its recordings."""
        data = data or {}
        experiments, walkRows = data.get("experiments", []), data.get("walks", [])
        opened = set(opened or [])
        trigger = ctx.triggered_id
        if trigger == "experiments-grid":
            rowId = str((cell or {}).get("rowId") or "")
            if not rowId.startswith("walk:"):
                raise PreventUpdate
            opened ^= {rowId[len("walk:"):]}
        elif trigger == "experiments-open-all":
            opened = {w["id"] for w in walkRows}
        elif trigger == "experiments-close-all":
            opened = set()
        return tables.experimentTree(experiments, walkRows, opened), sorted(opened)

    @app.callback(Output("url", "pathname", allow_duplicate=True),
                  Input("experiments-grid", "cellClicked"), prevent_initial_call=True)
    def _openExperiment(cell):
        if not cell or cell.get("rowId") is None or str(cell["rowId"]).startswith("walk:"):
            raise PreventUpdate
        return f"/experiments/{cell['rowId']}"

    @app.callback(Output("url", "pathname", allow_duplicate=True),
                  Input("walk-recordings", "cellClicked"), prevent_initial_call=True)
    def _openWalkRecording(cell):
        if not cell or cell.get("rowId") is None:
            raise PreventUpdate
        return f"/experiments/{cell['rowId']}"

    @app.callback(Output("walk-status", "children"), Output("walk-body", "children"),
                  Input("target", "data"))
    def _walk(target):
        """The experiment's walk: where and when, its other recordings, every
        phone's barometer and the walk's GT."""
        if (target or {}).get("kind") != "experiment":
            raise PreventUpdate
        eid = int(target["id"])
        try:
            view = walks.walkOfExperiment(eid)
        except Exception as e:
            log.exception("the walk of %s", eid)
            return _error(f"couldn't load the walk: {_describe(e)}"), []
        if view is None:
            return "this experiment isn't in a walk yet (the recordings haven't been grouped " \
                   "since it was made)", []
        return layout.walkSection(view, walkFigure(view), eid)

    @app.callback(Output("url", "pathname", allow_duplicate=True),
                  Input("runs-grid", "cellClicked"), prevent_initial_call=True)
    def _openRun(cell):
        if not cell or cell.get("rowId") is None:
            raise PreventUpdate
        return f"/production/{cell['rowId']}"

    # ---------------- a run's entrances ----------------

    @app.callback(Output("run-selected", "data"),
                  Input("entrances-grid", "cellClicked"), Input("run-map", "clickData"),
                  State("run-id", "data"), State("only-rides", "value"),
                  prevent_initial_call=True)
    def _pickEntrance(cell, clicked, runId, only):
        if ctx.triggered_id == "run-map":
            run = sessions.currentRun(runs.loadRun(runId))
            picked = pinId(clicked, [_runMarker(e, False) for e in run.entrances
                                     if e.rides or not only])
        else:
            picked = (cell or {}).get("rowId")
        if picked is None or not str(picked).isdigit():
            raise PreventUpdate
        return int(picked)

    @app.callback(Output("entrances-grid", "selectedRows"), Input("run-selected", "data"),
                  prevent_initial_call=True)
    def _selectEntranceRow(index):
        if index is None:
            raise PreventUpdate
        return {"ids": [str(index)]}

    @app.callback(Output("entrances-grid", "rowData"), Input("only-rides", "value"),
                  State("run-id", "data"), prevent_initial_call=True)
    def _entranceRows(only, runId):
        run = sessions.currentRun(runs.loadRun(runId))
        return tables.entranceRows([e for e in run.entrances if e.rides or not only])

    @app.callback(Output("run-map", "figure"), Output("entrance-summary", "children"),
                  Output("open-entrance", "disabled"),
                  Input("run-id", "data"), Input("run-selected", "data"),
                  Input("entrance-layers", "value"), Input("only-rides", "value"))
    def _runMap(runId, selected, layers, only):
        try:
            run = sessions.currentRun(runs.loadRun(runId))
            shown = [e for e in run.entrances if e.rides or not only]
            picked = next((e for e in shown if e.index == selected), None)
            context = runs.entranceContexts(runId).get(picked.index) if picked else None
            # Nothing picked: the run as its stays and movements (its fixes,
            # thinned, without the gps_stay detector); picked: that entrance only.
            timeline = None if picked else runs.runTimeline(runId)
            gps = runs.runGps(runId) if picked is None and timeline is None else None
        except Exception as e:
            log.exception("the map of run %s", runId)
            return emptyFigure(f"couldn't draw the map: {_describe(e)}"), "", True
        # the picked pin last, so it is drawn on top
        markers = [_runMarker(e, e is picked)
                   for e in sorted(shown, key=lambda e: e is picked)]
        if run.center_lat is not None:
            markers.append({"lat": run.center_lat, "lon": run.center_lon,
                            "label": "centre", "color": "#111111", "size": 10})
        figure = gpsMap(
            gps, markers=markers, entrance=context, entranceLayers=layers or [],
            timeline=timeline,
            uirevision=f"{runId}:{picked.index if picked else ''}:{bool(only)}")
        return figure, _entranceSummary(picked, context, timeline), picked is None

    @app.callback(Output("url", "pathname", allow_duplicate=True),
                  Input("open-entrance", "n_clicks"),
                  Input("entrances-grid", "cellDoubleClicked"),
                  State("run-selected", "data"), State("run-id", "data"),
                  prevent_initial_call=True)
    def _openEntrance(_open, doubled, selected, runId):
        index = ((doubled or {}).get("rowId") if ctx.triggered_id == "entrances-grid"
                 else selected)
        if index is None:
            raise PreventUpdate
        return f"/production/{runId}/{index}"


    @app.callback(Output("runs-grid", "filterModel"), Output("runs-status", "children"),
                  Input("runs-search", "value"), State("runs-grid", "rowData"),
                  prevent_initial_call=True)
    def _searchRuns(text, rows):
        """Only the runs of users whose id contains the search text (any case)."""
        rows = rows or []
        users = len({r.get("user") for r in rows})
        text = (text or "").strip()
        if not text:
            return {}, tables.runsCount(len(rows), len(rows), users)
        shown = len(_userMatches(rows, text))
        model = {"user": {"filterType": "text", "type": "contains", "filter": text}}
        return model, (tables.runsCount(shown, len(rows), users, searching=True) if shown
                       else f"no runs of a user matching {text!r} · ")

    # ---------------- new production run ----------------

    @app.callback(Output("new-run-modal", "style"),
                  Output("new-run-status", "children"),
                  Output("url", "pathname", allow_duplicate=True),
                  Input("new-run-open", "n_clicks"), Input("new-run-cancel", "n_clicks"),
                  Input("new-run-submit", "n_clicks"),
                  State("new-run-user", "value"), State("new-run-start", "value"),
                  State("new-run-end", "value"), State("new-run-lat", "value"),
                  State("new-run-lon", "value"), State("new-run-refetch", "value"),
                  prevent_initial_call=True)
    def _newRun(opened, _cancel, submitted, user, start, end, lat, lon, refetch):
        shown, hidden = {"display": "flex"}, {"display": "none"}
        trigger = ctx.triggered_id
        if trigger == "new-run-open":
            if not opened:
                raise PreventUpdate
            return shown, "", no_update
        if trigger == "new-run-cancel":
            return hidden, "", no_update
        if trigger != "new-run-submit" or not submitted:
            raise PreventUpdate
        try:
            startMs, endMs = times.parseLocal(start), times.parseLocal(end)
            center = _center(lat, lon)
            run = runs.findOrCreateRun(user, startMs, endMs, center,
                                       forceFetch="on" in (refetch or []))
        except ValueError as e:
            return shown, _error(str(e)), no_update
        except Exception as e:
            log.exception("creating a run")
            return shown, _error(_describe(e)), no_update
        return hidden, "", f"/production/{run.run_id}"

    # ---------------- analysis screen ----------------

    @app.callback(Output("analysis-store", "data"), Output("analysis-status", "children"),
                  Input("target", "data"), Input("segmentor", "value"),
                  Input("predictor", "value"), Input("rerun", "n_clicks"))
    def _analysis(target, segmentor, predictor, _):
        started = time.monotonic()
        try:
            result = sessions.getAnalysis(target, segmentor, predictor,
                                          forceUpdate=ctx.triggered_id == "rerun")
        except Exception as e:
            log.exception("analysing %s", target)
            return (Analysis(segmentor=segmentor, predictor=predictor,
                             error=_describe(e)).model_dump(), _error(_describe(e)))
        if result.error:
            return result.model_dump(), _error(result.error)
        took = time.monotonic() - started
        return result.model_dump(), (f"{len(result.rides)} rides found"
                                     + (f" ({took:.1f} s)" if took > 0.5 else ""))

    @app.callback(Output("segments-store", "data"), Output("mark-status", "children"),
                  Output("mark-error", "children"),
                  Output("editing-store", "data", allow_duplicate=True),
                  Output("mark-store", "data", allow_duplicate=True),
                  Output("mark-direction", "value", allow_duplicate=True),
                  Output("detail-store", "data", allow_duplicate=True),
                  Input("analysis-store", "data"), Input("mark-add", "n_clicks"),
                  Input("mark-save-edit", "n_clicks"),
                  Input("seg-delete", "n_clicks"), Input("seg-restore", "n_clicks"),
                  State("target", "data"), State("mark-store", "data"),
                  State("mark-start", "value"), State("mark-end", "value"),
                  State("mark-direction", "value"),
                  State("rides-grid", "selectedRows"), State("editing-store", "data"),
                  prevent_initial_call=True)
    def _segments(analysis, _add, _save, _delete, _restore, target, mark, startText,
                  endText, direction, selected, editing):
        """The screen's segments (:func:`sessions.segments`), after adding the
        approved marked interval, saving an edit, deleting or restoring. A
        segment just added or saved shows in the ride detail."""
        if not analysis:
            raise PreventUpdate
        result = Analysis.model_validate(analysis)
        seg, pred = result.segmentor, result.predictor
        trigger = ctx.triggered_id
        status = ""
        editingOut = markOut = directionOut = detailOut = no_update
        try:
            if trigger == "mark-add":
                start, end = _typedSpan(startText, endText, mark)
                ride = sessions.addManualSegment(target, start, end, direction or "auto",
                                                 pred)
                status, markOut, directionOut = f"added {_shortRideText(ride)}", None, "auto"
                detailOut = _detailOf(ride)
            elif trigger == "mark-save-edit":
                if not editing:
                    raise ValueError("pick a segment and press Edit first")
                start, end = _typedSpan(startText, endText, mark)
                ride = sessions.editSegment(target, seg, pred, editing["id"], start, end,
                                            direction or "auto")
                status, editingOut, markOut, directionOut = (
                    f"saved {_shortRideText(ride)}", None, None, "auto")
                detailOut = _detailOf(ride)
            elif trigger == "seg-delete":
                ids = [r.get("id") for r in selected or [] if r.get("id")]
                if not ids:
                    raise ValueError("select segments in the Segments table first")
                n = sessions.deleteSegments(target, seg, pred, ids)
                status = f"deleted {n} segment(s)"
                if editing and editing.get("id") in ids:
                    editingOut, markOut = None, None
            elif trigger == "seg-restore":
                sessions.restoreFound(target, seg, pred)
                status = "the found segments are back as the segmentor found them"
        except ValueError as e:
            if trigger in ("mark-add", "mark-save-edit"):    # said on the card
                return (no_update, no_update, str(e)) + (no_update,) * 4
            return (no_update, _error(str(e)), "") + (no_update,) * 4
        return ([r.model_dump() for r in sessions.segmentsOf(target, result)], status, "",
                editingOut, markOut, directionOut, detailOut)

    @app.callback(Output("rides-grid", "rowData"), Output("rides-summary", "children"),
                  Input("segments-store", "data"), Input("gt-grid", "rowData"))
    def _ridesTable(segments, gtRows):
        rides = [Ride.model_validate(r) for r in segments or []]
        totals = summary(rides)
        text = (f"{totals.rides} rides, {totals.accepted} accepted · net Δh "
                f"{totals.net_height_m:+.2f} m ≈ {totals.floors:+d} floors "
                f"({totals.floor_height_m:g} m each)")
        return tables.rideRows(rides, tables.gtFrame(gtRows)), text

    @app.callback(Output("gt-grid", "rowData"), Output("gt-saved-store", "data"),
                  Output("gt-status", "children"),
                  Input("target", "data"),
                  Input("gt-delete", "n_clicks"), Input("gt-save", "n_clicks"),
                  Input("gt-discard", "n_clicks"), Input("sugg-add", "n_clicks"),
                  Input("gt-push-confirm", "submit_n_clicks"),
                  State("gt-grid", "rowData"), State("gt-grid", "selectedRows"),
                  State("sugg-grid", "selectedRows"))
    def _gt(target, _delete, _save, _discard, _sugg, _push, rows, selected,
            suggestions):
        if target.get("kind") != "experiment":
            return [], [], ""
        eid = int(target["id"])
        trigger = ctx.triggered_id
        rows = list(rows or [])
        try:
            if trigger == "gt-delete":
                ids = {r.get("id") for r in selected or []}
                if not ids:
                    return no_update, no_update, _error("select GT rows first")
                return [r for r in rows if r.get("id") not in ids], no_update, \
                    f"deleted {len(ids)} row(s) — Save to keep it"
            if trigger == "sugg-add":
                if not suggestions:
                    return no_update, no_update, _error("select a suggestion first")
                added = [tables.gtRow(s["start_ms"], s["end_ms"], s["direction"],
                                      s.get("height_m"), "barometer suggestion")
                         for s in suggestions]
                return _sorted(rows + added), no_update, \
                    f"added {len(added)} suggestion(s) — Save to keep it"
            if trigger == "gt-save":
                saved = tables.gtRows(gtData.saveLocal(eid, tables.gtFrame(rows, strict=True)),
                                      _floorWalk(target))
                return saved, saved, "saved locally (not in Supabase until you push)"
            if trigger == "gt-discard":
                gtData.discardLocal(eid)
                fresh = tables.gtRows(gtData.loadGt(eid), _floorWalk(target))
                return fresh, fresh, "local edits discarded"
            if trigger == "gt-push-confirm":
                pushed = tables.gtRows(gtData.push(eid, tables.gtFrame(rows, strict=True)),
                                       _floorWalk(target))
                return pushed, pushed, f"pushed {len(pushed)} rides to Supabase"
        except (ValueError, PermissionError, RemoteFetchError) as e:
            return no_update, no_update, _error(_describe(e))
        except Exception as e:
            log.exception("GT action %s", trigger)
            return no_update, no_update, _error(_describe(e))
        fresh = tables.gtRows(gtData.loadGt(eid), _floorWalk(target))
        return fresh, fresh, ""

    @app.callback(Output("gt-grid", "rowData", allow_duplicate=True),
                  Output("gt-status", "children", allow_duplicate=True),
                  Output("mark-store", "data", allow_duplicate=True),
                  Output("mark-error", "children", allow_duplicate=True),
                  Output("mark-direction", "value", allow_duplicate=True),
                  Input("mark-add-gt", "n_clicks"),
                  State("target", "data"), State("mark-store", "data"),
                  State("mark-start", "value"), State("mark-end", "value"),
                  State("mark-direction", "value"), State("predictor", "value"),
                  State("gt-grid", "rowData"), prevent_initial_call=True)
    def _gtAddMark(clicked, target, mark, startText, endText, direction, predictor, rows):
        """The approved marked interval, added to the experiment's GT table."""
        if not clicked or target.get("kind") != "experiment":
            raise PreventUpdate
        try:
            start, end = _typedSpan(startText, endText, mark)
            row, note = _markedGtRow(target, start, end, direction, predictor)
        except ValueError as e:
            return no_update, no_update, no_update, str(e), no_update
        return _sorted(list(rows or []) + [row]), note, None, "", "auto"

    @app.callback(Output("gt-push-confirm", "displayed"),
                  Output("gt-push-confirm", "message"),
                  Input("gt-push", "n_clicks"), State("gt-grid", "rowData"),
                  State("target", "data"), prevent_initial_call=True)
    def _confirmPush(clicked, rows, target):
        if not clicked or target.get("kind") != "experiment":
            raise PreventUpdate
        return True, (f"Replace the GT of experiment {target['id']} in Supabase "
                      f"(shaft_labels) with the {len(rows or [])} rides in this table? "
                      f"The Shaft Lab web app will show the change.")

    @app.callback(Output("gt-badge", "children"), Input("gt-grid", "rowData"),
                  Input("gt-saved-store", "data"), State("target", "data"))
    def _gtBadge(rows, saved, target):
        if target.get("kind") != "experiment":
            return ""
        parts = []
        if gtData.isEdited(int(target["id"])):
            parts.append("edited locally — not in Supabase")
        if not tables.gtFrame(rows).equals(tables.gtFrame(saved)):
            parts.append("unsaved changes")
        return " · ".join(parts) or "as in Supabase"

    @app.callback(Output("sugg-grid", "rowData"), Input("gt-grid", "rowData"),
                  State("target", "data"))
    def _suggestions(rows, target):
        if target.get("kind") != "experiment":
            return []
        try:
            found = sessions.gtSuggestions(target, tables.gtFrame(rows))
        except Exception:
            log.exception("GT suggestions of %s", target)
            return []
        return tables.suggestionRows(found)

    @app.callback(Output("view-store", "data"), Output("focus-store", "data"),
                  Output("detail-store", "data"),
                  Input("sensors", "relayoutData"), Input("rides-grid", "cellClicked"),
                  Input("gt-grid", "cellClicked"), Input("sugg-grid", "cellClicked"),
                  Input("gramushka-rides", "cellClicked"),
                  Input("reset-zoom", "n_clicks"),
                  State("view-store", "data"), State("rides-grid", "rowData"),
                  State("gt-grid", "rowData"), State("sugg-grid", "rowData"),
                  State("gramushka-rides", "rowData"),
                  State("initial-focus", "data"), prevent_initial_call=True)
    def _view(relayout, rideCell, gtCell, suggCell, walkCell, _reset, view, rideRows,
              gtRows, suggRows, walkRows, initialFocus):
        view = dict(view or {"x0": None, "x1": None, "rev": 0})
        trigger = ctx.triggered_id
        if trigger == "sensors":
            x = _relayoutRange(relayout)
            if x is None:
                raise PreventUpdate
            if x == "auto":   # double-click: show everything again
                return {"x0": None, "x1": None, "rev": view["rev"] + 1}, no_update, no_update
            return {"x0": x[0], "x1": x[1], "rev": view["rev"]}, no_update, no_update
        if trigger == "reset-zoom":
            return {"x0": None, "x1": None, "rev": view["rev"] + 1}, initialFocus, no_update
        cell, rows = {"rides-grid": (rideCell, rideRows), "gt-grid": (gtCell, gtRows),
                      "sugg-grid": (suggCell, suggRows),
                      "gramushka-rides": (walkCell, walkRows)}.get(trigger, (None, None))
        span = _rowSpan(cell, rows)
        if span is None:
            raise PreventUpdate
        start, end = span
        pad, mapPad = ZOOM_PAD_S * 1000.0, MAP_PAD_MIN * 60_000.0
        row = _row(cell, rows) or {}
        direction = row.get("direction") or row.get("type")
        detail = ({"start_ms": start, "end_ms": end, "direction": direction,
                   "label": {"rides-grid": "segment", "gt-grid": "GT ride",
                             "sugg-grid": "suggestion",
                             "gramushka-rides": "GT ride"}[trigger]}
                  if direction in ("up", "down") else None)
        return ({"x0": start - pad, "x1": end + pad, "rev": view["rev"] + 1},
                [start - mapPad, end + mapPad], detail)

    @app.callback(Output("sensors", "figure"),
                  Input("target", "data"), Input("view-store", "data"),
                  Input("segments-store", "data"),
                  Input("gt-grid", "rowData"), Input("sugg-grid", "rowData"),
                  Input("reconstruct", "value"), Input("drag-mode", "value"),
                  Input("mark-store", "data"), Input("graph-rows", "value"))
    def _sensors(target, view, segments, gtRows, suggRows, reconstruct,
                 dragMode, mark, graphRows):
        try:
            session = sessions.loadSession(target)
            recon = sessions.reconstructed(target, reconstruct)
        except Exception as e:
            log.exception("loading %s", target)
            return emptyFigure(f"couldn't load the sensor data: {_describe(e)}")
        bands = [{"start_ms": r["start_ms"], "end_ms": r["end_ms"], "kind": r["source"],
                  "label": _bandLabel(Ride.model_validate(r))} for r in segments or []]
        gt = tables.gtFrame(gtRows)
        bands += [{"start_ms": g.start_ms, "end_ms": g.end_ms, "kind": "gt"}
                  for g in gt.itertuples()]
        bands += [{"start_ms": s["start_ms"], "end_ms": s["end_ms"], "kind": "suggestion"}
                  for s in suggRows or []]
        view = view or {}
        xrange = ((view["x0"], view["x1"]) if view.get("x0") is not None
                  and view.get("x1") is not None else None)
        rows = graphRows if graphRows is not None else list(DEFAULT_GRAPH_ROWS)
        return sensorFigure(
            session, recon, reconstruct=reconstruct, rows=rows, bands=bands,
            xrange=xrange, mark=_markOrNone(mark), dragMode=dragMode or "zoom",
            viewRevision=view.get("rev", 0),
            # the zoom of one set of graphs means nothing to another
            uiRevision=f"{sorted(target.items())}:{sorted(rows)}")

    @app.callback(Output("map", "figure"), Input("target", "data"),
                  Input("focus-store", "data"))
    def _map(target, focus):
        markers = []
        try:
            session = sessions.loadSession(target)
            if target.get("kind") == "production":
                run = runs.loadRun(target["run"])
                markers = [_entranceMarker(e) for e in run.entrances
                           if e.index == int(target["entrance"])]
        except Exception as e:
            log.exception("loading %s", target)
            return emptyFigure(f"couldn't load the GPS: {_describe(e)}")
        empty = ("this experiment has no GPS fixes (the phone recorded none)"
                 if target.get("kind") == "experiment" else "no GPS for this time")
        return gpsMap(session.gps, focus=tuple(focus) if focus else None,
                      markers=markers, emptyMessage=empty)

    @app.callback(Output("ride-detail", "figure"), Output("detail-status", "children"),
                  Input("detail-store", "data"), Input("reconstruct", "value"),
                  State("target", "data"))
    def _detail(selected, reconstruct, target):
        if not selected:
            return (emptyFigure("click a segment, a GT ride or a suggestion to see "
                                "its trapezoid fit"), "")
        try:
            detail = sessions.rideDetail(target, selected["start_ms"], selected["end_ms"],
                                         selected["direction"])
            session = sessions.loadSession(target)
            recon = sessions.reconstructed(target, reconstruct)
        except Exception as e:
            log.exception("ride detail of %s", selected)
            return emptyFigure(f"couldn't fit this ride: {_describe(e)}"), ""
        figure = rideDetailFigure(detail, recon, reconstruct=reconstruct,
                                  hasGyro=session.gyroscope is not None
                                  and len(session.gyroscope) > 0)
        return figure, _detailText(selected, detail)

    app.clientside_callback(
        ClientsideFunction(namespace="graph", function_name="move"),
        Output("graph-action", "data"),
        Input("pan-left", "n_clicks"), Input("pan-right", "n_clicks"),
        Input("zoom-x-in", "n_clicks"), Input("zoom-x-out", "n_clicks"),
        Input("zoom-y-in", "n_clicks"), Input("zoom-y-out", "n_clicks"),
        Input("zoom-y-auto", "n_clicks"), prevent_initial_call=True)

    @app.callback(Output("mark-store", "data"),
                  Output("editing-store", "data", allow_duplicate=True),
                  Output("mark-direction", "value"),
                  Output("mark-error", "children", allow_duplicate=True),
                  Output("mark-status", "children", allow_duplicate=True),
                  Output("mark-start", "value"), Output("mark-end", "value"),
                  Input("sensors", "selectedData"), Input("mark-cancel", "n_clicks"),
                  Input("seg-edit", "n_clicks"),
                  Input("mark-start", "value"), Input("mark-end", "value"),
                  State("rides-grid", "selectedRows"), State("mark-store", "data"),
                  prevent_initial_call=True)
    def _markedSegment(selectedData, _cancel, _edit, startText, endText, selectedRows,
                       mark):
        """The interval waiting to be approved and the popup's start / end
        fields: dragged on the graphs, a segment's own interval when Edit is
        pressed, or typed in the popup (shown on the graphs on Enter);
        Cancel drops it."""
        trigger = ctx.triggered_id
        keep = no_update
        if trigger == "mark-cancel":
            return None, None, "auto", "", "", keep, keep
        if trigger == "seg-edit":
            rows = selectedRows or []
            if len(rows) != 1:
                return (keep,) * 4 + (_error("select one segment in the table to edit"),
                                      keep, keep)
            row = rows[0]
            editing = {"id": row["id"], "source": row["source"], "time": row["time"]}
            direction = row.get("direction") if row.get("direction") in ("up", "down") \
                else "auto"
            return ({"start_ms": row["start_ms"], "end_ms": row["end_ms"]}, editing,
                    direction, "", "", times.formatClock(row["start_ms"]),
                    times.formatClock(row["end_ms"]))
        if trigger in ("mark-start", "mark-end"):
            if _markOrNone(mark) is None:          # the popup is closed
                raise PreventUpdate
            try:
                lo, hi = _typedSpan(startText, endText, mark)
            except ValueError as e:
                return keep, keep, keep, str(e), keep, keep, keep
            # written back in full, so "9:23:50" reads 09:23:50.000
            return ({"start_ms": lo, "end_ms": hi}, keep, keep, "", keep,
                    times.formatClock(lo), times.formatClock(hi))
        span = (selectedData or {}).get("range") or {}
        xs = next((v for k, v in span.items() if k.startswith("x")), None)
        if not xs or len(xs) < 2:
            raise PreventUpdate
        lo, hi = sorted(times.localToMs(x) for x in xs[:2])
        if hi <= lo:
            raise PreventUpdate
        return ({"start_ms": lo, "end_ms": hi}, keep, keep, "", "",
                times.formatClock(lo), times.formatClock(hi))

    @app.callback(Output("mark-dialog", "style"), Output("mark-title", "children"),
                  Output("mark-date", "children"), Output("mark-range", "children"),
                  Output("mark-add", "style"), Output("mark-save-edit", "style"),
                  Output("mark-add-gt", "style"), Output("mode-hint", "children"),
                  Input("mark-store", "data"), Input("editing-store", "data"),
                  Input("drag-mode", "value"), State("target", "data"))
    def _markDialog(mark, editing, mode, target):
        """The approval popup: shown while an interval waits to be approved
        (or a segment is being edited); and the hint for the drag mode."""
        shown, hidden = {"display": "flex"}, {"display": "none"}
        hint = _MODE_HINTS.get(mode or "zoom", "")
        span = _markOrNone(mark)
        if span is None:
            return hidden, "", "", "", hidden, hidden, hidden, hint
        title = f"Edit the segment at {editing['time']}" if editing else "Add a segment"
        experiment = target.get("kind") == "experiment"
        return (shown, title, times.formatLocal(span[0])[:10], _lengthText(*span),
                hidden if editing else shown, shown if editing else hidden,
                shown if experiment and not editing else hidden, hint)

    @app.callback(Output("entrance-pdf-download", "data"),
                  Output("entrance-pdf-status", "children"),
                  Input("entrance-pdf", "n_clicks"), State("target", "data"),
                  State("analysis-store", "data"), State("reconstruct", "value"),
                  prevent_initial_call=True)
    def _entrancePdf(clicked, target, analysis, reconstruct):
        """The entrance's report, with what the screen shows: the analysis
        picked (its segmentor and predictor), as edited."""
        if not clicked or target.get("kind") != "production" or not analysis:
            raise PreventUpdate
        result = Analysis.model_validate(analysis)
        started = time.monotonic()
        try:
            pdf = report.entranceReport(
                target["run"], target["entrance"], segmentor=result.segmentor,
                predictor=result.predictor, tz=TIMEZONE,
                reconstruct=reconstruct or DEFAULT_RECONSTRUCT)
        except Exception as e:
            log.exception("the PDF of %s", target)
            return no_update, _error(f"couldn't build the PDF: {_describe(e)}")
        return (dcc.send_bytes(pdf, report.reportFileName(target["run"], target["entrance"])),
                f"PDF downloaded ({time.monotonic() - started:.0f} s)")

# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def _center(lat: Any, lon: Any) -> tuple[float, float] | None:
    given = [str(v).strip() for v in (lat, lon) if v is not None and str(v).strip()]
    if not given:
        return None
    if len(given) == 1:
        raise ValueError("give both lat and long, or neither")
    try:
        return float(given[0]), float(given[1])
    except ValueError:
        raise ValueError("lat and long must be numbers") from None


def _detailOf(ride: Ride) -> dict | None:
    """The ride-detail selection for a segment (none without a direction)."""
    if ride.direction not in ("up", "down"):
        return None
    return {"start_ms": ride.start_ms, "end_ms": ride.end_ms,
            "direction": ride.direction, "label": "segment"}


def _shortRideText(ride: Ride) -> str:
    """``↑ +3.58 m ± 0.66 · accepted``: a segment just added or saved."""
    text = _bandLabel(ride).removesuffix(" ✕")
    if ride.ci_m is not None and ride.height_m is not None:
        text += f" ± {ride.ci_m:.2f}"
    return text + (" · accepted" if ride.accepted else f" · rejected: {ride.reject_reason}")


def _runMarker(entrance, picked: bool) -> dict:
    """An entrance's pin on the run map: blue with elevator rides, grey
    without, red when picked."""
    event = tables.eventName(entrance)
    rides = entrance.rides
    hover = (f"#{entrance.index} {event} {times.formatLocal(entrance.timestamp_ms)}"
             f"<br>{rides} elevator ride(s), {entrance.accepted} accepted")
    if rides and entrance.net_height_m is not None:
        hover += f"<br>net Δh {entrance.net_height_m:+.2f} m ≈ {entrance.floors:+d} floors"
    tags = tables.dataTags(entrance)
    if tags:
        hover += "<br>" + " · ".join(text for text, _ in tags)
    noData = runs.hasNoSensorData(entrance)
    label = ("no data" if noData else f"{rides} ride{'' if rides == 1 else 's'}")
    return {"lat": entrance.lat, "lon": entrance.lon, "id": str(entrance.index),
            "label": f"#{entrance.index} · {label}",
            "hover": hover, "size": 18 if picked else 14,
            "color": "#d50000" if picked else ("#1f6feb" if rides else "#9aa5b1")}


def _entranceSummary(entrance, context, timeline=None) -> Any:
    """The line under the run map: the picked entrance, or the run's stays
    and movements when none is picked."""
    if entrance is None:
        hint = "Click an entrance in the table or on the map to see it."
        if timeline is None or not (timeline.stays or timeline.movements):
            return html.Span(hint, className="status")
        places = len(timeline.places())
        return html.Span(
            f"{len(timeline.stays)} stays at {places} place{'' if places == 1 else 's'} · "
            f"{len(timeline.movements)} movements, {timeline.distance_m() / 1000.0:,.1f} km "
            f"· {hint}", className="status")
    event = tables.eventName(entrance)
    parts = [f"#{entrance.index} {event} at {times.formatLocal(entrance.timestamp_ms)}",
             f"stay {entrance.stay_duration_s / 60.0:.0f} min"]
    if context is not None:
        parts[-1] += (f" ({context.stayFixes:,} fixes, hull "
                      f"{context.hull.area_m2:,.0f} m²)")
        if len(context.movement):
            side = "before" if context.arriving else "after"
            parts.append(f"movement {side}: {len(context.movement):,} of "
                         f"{context.movement_total:,} fixes (the "
                         f"{context.movement_minutes:g} min nearest the entrance)")
    if entrance.rides:
        rides = (f"{entrance.rides} elevator ride(s), {entrance.accepted} accepted")
        if entrance.net_height_m is not None and entrance.floors is not None:
            rides += (f" · net Δh {entrance.net_height_m:+.2f} m ≈ "
                      f"{entrance.floors:+d} floors")
    else:
        rides = "no elevator rides"
    lines = [html.Div([html.Span(" · ".join(parts)), " · ",
                       html.B(rides, className="rides" if entrance.rides else ""),
                       *layout.dataTagSpans(tables.dataTags(entrance))])]
    notes = list(context.notes if context is not None else
                 ["no GPS surroundings for this entrance"])
    if entrance.error:
        notes.append(entrance.error)
    lines += [html.Div(note, className="warn") for note in notes]
    return lines


def _markedGtRow(target: dict, startMs: float, endMs: float, direction: str,
                 predictor: str) -> tuple[dict, str]:
    """The GT row for the marked interval (:func:`pyramidElevatorApp.data.uiData.sessions.gtRide`)."""
    ride = sessions.gtRide(target, startMs, endMs, direction or "auto", predictor)
    note = (f"added {ride.direction} ride, Δh from {ride.predictor}"
            + ("" if ride.height_m is not None else " (none — fill it in)")
            + " — Save to keep it")
    return tables.gtRow(startMs, endMs, ride.direction, ride.height_m), note


def _floorWalk(target: dict):
    """The experiment's saved GT walked over its plan's floors with its
    barometer (for the GT table's barometer and floor columns); ``None``
    when that can't be worked out."""
    try:
        return sessions.gramushkaView(target).walk
    except Exception:
        log.exception("the floor walk of %s", target)
        return None


def _sorted(rows: list[dict]) -> list[dict]:
    def key(row):
        try:
            return tables.rowTime(row, "start")
        except ValueError:
            return float("inf")
    return sorted(rows, key=key)


def _relayoutRange(relayout: dict | None):
    """The x range a zoom / pan set, ``"auto"`` for a reset, else ``None``."""
    if not relayout:
        return None
    if any(k.startswith("xaxis") and k.endswith(".autorange") and v
           for k, v in relayout.items()):
        return "auto"
    bounds: dict[str, Any] = {}
    for k, v in relayout.items():
        m = _X_RANGE.match(k)
        if m:
            bounds[m.group(1)] = v
        elif k.startswith("xaxis") and k.endswith(".range") and isinstance(v, list):
            bounds = {"0": v[0], "1": v[1]}
    if "0" not in bounds or "1" not in bounds:
        return None
    lo, hi = times.localToMs(bounds["0"]), times.localToMs(bounds["1"])
    return (min(lo, hi), max(lo, hi))


def _row(cell: dict | None, rows: list[dict] | None) -> dict | None:
    """The row of ``rows`` a cell click was on."""
    if not cell or rows is None:
        return None
    return next((r for r in rows if str(r.get("id")) == str(cell.get("rowId"))), None)


def _detailText(selected: dict, detail) -> str:
    """One line over the detail graphs: the ride, its fit and its Δh."""
    parts = [f"{selected.get('label', 'ride')} {detail.direction} "
             f"{times.formatLocal(detail.start_ms)[11:]}"
             f"–{times.formatLocal(detail.end_ms)[11:]}"]
    if detail.lobes:
        lobe = detail.lobes[0]
        parts.append(f"template fit: joint R² {detail.joint_r2:.3f}, W {lobe.half_width_s:.2f} s, "
                     f"f {lobe.frac_flat:.2f}, |A| {abs(lobe.a_peak):.2f} m/s²")
    if detail.height_m is not None:
        verdict = "accepted" if detail.accepted else f"rejected: {detail.reject_reason}"
        ci = f" ± {detail.ci_m:.2f}" if detail.ci_m is not None else ""
        parts.append(f"trapezoid Δh {detail.height_m:+.2f}{ci} m ({verdict})")
    return " · ".join(parts)


def _rowSpan(cell: dict | None, rows: list[dict] | None) -> tuple[float, float] | None:
    row = _row(cell, rows)
    if row is None:
        return None
    try:
        if "start" in row and "end" in row:       # a GT row: maybe edited
            return tables.rowTime(row, "start"), tables.rowTime(row, "end")
        return float(row["start_ms"]), float(row["end_ms"])
    except (KeyError, TypeError, ValueError):
        return None


#: What dragging on the graphs does, said next to the mode switch.
_MODE_HINTS = {
    "zoom": "drag a box to zoom in · double-click to see all",
    "pan": "drag to move along the time · scroll to zoom",
    "mark": "drag across the graphs to mark a segment (scroll to zoom)",
}


def _markOrNone(mark: Any) -> tuple[float, float] | None:
    """The marked interval in the store as ``(start_ms, end_ms)``; ``None``
    when there is none (or it is malformed)."""
    try:
        s, e = float(mark["start_ms"]), float(mark["end_ms"])
    except (TypeError, KeyError, ValueError):
        return None
    return (s, e) if e > s else None


def _userMatches(rows: list[dict], text: str) -> list[dict]:
    """The run rows whose user id contains ``text``, ignoring case (what the
    grid's "contains" filter keeps)."""
    needle = text.strip().lower()
    return [r for r in rows if needle in str(r.get("user") or "").lower()]


def _typedSpan(startText: Any, endText: Any, mark: Any) -> tuple[float, float]:
    """The interval typed in the popup, as epoch ms: each a time of day
    (on the marked interval's day, see :func:`times.parseNear`) or a full
    date and time. Raises :class:`ValueError` with a message for the user."""
    span = _markOrNone(mark)
    if span is None:
        raise ValueError("drag across the graphs to mark a segment first")
    try:
        start = times.parseNear(startText, span[0])
    except ValueError as e:
        raise ValueError(f"start: {e}") from None
    try:
        end = times.parseNear(endText, span[1])
    except ValueError as e:
        raise ValueError(f"end: {e}") from None
    if end <= start:
        raise ValueError("the end must be after the start")
    return float(start), float(end)


def _lengthText(startMs: float, endMs: float) -> str:
    """``7.6 s long`` (``ends 2026-04-10`` too when it ends on another day)."""
    text = f"{(endMs - startMs) / 1000.0:.1f} s long"
    endDay = times.formatLocal(endMs)[:10]
    return text if endDay == times.formatLocal(startMs)[:10] else f"{text}, ends {endDay}"


def _bandLabel(ride: Ride) -> str:
    """A segment's label over the graphs: its direction and Δh, ✕ when
    rejected."""
    arrow = {"up": "↑", "down": "↓"}.get(ride.direction, "")
    text = arrow if ride.height_m is None else f"{arrow} {ride.height_m:+.2f} m"
    return text + ("" if ride.accepted else " ✕")
