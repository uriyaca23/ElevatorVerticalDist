"""``pyramid-elevator-ui [--port 8050] [--debug]`` or
``python -m pyramidElevatorApp.ui``, then open http://127.0.0.1:8050."""
import sys


def run() -> None:
    """Start the UI, or say what to install when its libraries are missing."""
    try:
        from .app import main
    except ImportError as e:
        sys.exit(f"The UI needs its libraries ({e.name or e} is missing): "
                 'pip install "pyramidElevatorDist[all]"')
    main()


if __name__ == "__main__":
    run()
