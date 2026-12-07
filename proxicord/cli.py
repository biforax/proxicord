"""CLI entrypoint for `proxicord` installed via pip."""

from __future__ import annotations

import sys

from . import cli_run


def main() -> None:
    """Forward command-line arguments to `proxicord_cli_run`."""
    raise SystemExit(cli_run(sys.argv[1:]))


if __name__ == "__main__":
    main()
