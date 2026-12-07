"""Verify an installed platform wheel loads and searches through its native library."""

from __future__ import annotations

import importlib
import json
import os
import sys
import tempfile
from pathlib import Path


def main() -> None:
    project = Path(sys.argv[1]).resolve()
    os.chdir(tempfile.gettempdir())
    sys.path = [
        entry
        for entry in sys.path
        if not Path(entry or os.getcwd()).resolve().is_relative_to(project)
    ]
    proxicord = importlib.import_module("proxicord")
    package_file = Path(proxicord.__file__).resolve()
    if project in package_file.parents:
        raise RuntimeError(
            f"Imported the source tree instead of the installed wheel: {package_file}"
        )

    fixture = project / "exports" / "fixture"
    index_path = fixture / "ffi_tiny.index"
    query_data = json.loads((fixture / "ffi_tiny.query.json").read_text(encoding="utf-8"))
    query = [float(value) for value in query_data["query"]]
    expected_id = int(query_data["row"])
    library_path = proxicord.resolve_library_path()
    if not library_path.is_file():
        raise RuntimeError(f"Wheel is missing its native library: {library_path}")
    native_libraries = {
        path.name
        for path in library_path.parent.iterdir()
        if path.suffix.lower() in {".dll", ".dylib", ".so"}
    }
    if native_libraries != {library_path.name}:
        raise RuntimeError(
            f"Wheel contains unexpected native libraries: {native_libraries}"
        )

    with proxicord.open(index_path) as index:
        results = index.search(query, k=int(query_data["k"]))
    if not results or results[0][0] != expected_id:
        raise AssertionError(
            f"Native search returned {results!r}; expected row {expected_id} first"
        )

    version = proxicord.version()
    if "0.2.3" not in version:
        raise AssertionError(f"Unexpected installed engine version: {version}")
    print(f"Installed wheel smoke passed: {package_file}; {library_path}; {version}")


if __name__ == "__main__":
    main()
