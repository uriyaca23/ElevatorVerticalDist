"""Build and run the Dash app."""
from __future__ import annotations

import argparse
import logging
import warnings
from pathlib import Path

from dash import Dash

from . import callbacks, layout

__all__ = ["create_app", "main"]


def create_app() -> Dash:
    app = Dash(
        __name__,
        title="Elevator analysis",
        assets_folder=str(Path(__file__).with_name("assets")),
        # the pages are built by a callback, so most components are not in
        # the first layout
        suppress_callback_exceptions=True,
    )
    app.layout = layout.root()
    callbacks.register(app)
    return app


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="The elevator analysis UI.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8050)
    parser.add_argument("--debug", action="store_true",
                        help="Dash dev tools and reload on code change")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    # google-cloud-storage warns on every import that Python 3.10 is old.
    warnings.filterwarnings("ignore", category=FutureWarning, module="google")
    create_app().run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
