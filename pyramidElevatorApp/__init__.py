"""The app on top of the ``pyramidElevatorDist`` library: the data layer
(experiments and production) and the Dash UI.

* :mod:`.data` — ``dbFetching`` (the experiments from Supabase / Firebase,
  cached locally, and production data, dummy for now) and
  ``uiData`` (what the UI shows: sessions, GT, production runs, reports).
* :mod:`.ui` — the Dash UI (``pyramid-elevator-ui``).
* :mod:`.pipeline` — a script: one experiment's sensors → every ride's Δh,
  printed (``python -m pyramidElevatorApp.pipeline``).

It ships in the same wheel as the library, but its libraries (dash, plotly,
matplotlib, reportlab, …) only come with ``pip install
"pyramidElevatorDist[all]"``. The library never imports this package.
"""
