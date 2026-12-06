"""The Dash UI: ``pyramid-elevator-ui`` (or ``python -m pyramidElevatorApp.ui``),
then open http://127.0.0.1:8050.

Only the UI lives here; the data and the algorithms come from
:mod:`pyramidElevatorApp.data` (sessions, GT, production runs, the workspace store), which
calls the ``pyramidElevatorDist`` library.

* :mod:`.app` builds the app; :mod:`.layout` draws the pages and
  :mod:`.callbacks` says what each click does.
* :mod:`.get_real_world_map` is the map, :mod:`.figures` the sensor graphs.
* :mod:`.tables` turns results into table rows (and the edited GT table
  back into a GT frame); :mod:`.times` shows and reads local times.
* :mod:`.configTypes` holds the display settings.
"""
