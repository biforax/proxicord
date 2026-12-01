#!/usr/bin/env python3
"""Export-artifact smoke proof (ctypes): load a shipped proxicord library,
resolve the full C ABI, run the embedded CLI, and do ONE REAL SEARCH.

Works against every export artifact on its native platform:
  product_x86_64.dll  (Windows x86_64, python/ctypes on the host)
  product_arm64.dll   (Windows ARM64: same script on ARM hardware/VM)
  product_x86_64.so   (Linux x86_64: on the host, or inside WSL:
                       wsl -e python3 /mnt/c/proxicord/scripts/ffi_smoke_ctypes.py ...)
  product_aarch64.so  (Linux aarch64: same script on ARM hardware)
  product.dylib       (macOS universal: same script on either arch)

Checks, in order:
  1. proxicord_cli_run --version            -> rc 0, the version banner on stdout
  2. proxicord_cli_run --stats --json       -> rc 0
  3. proxicord_cli_run --benchmark          -> rc 1 AND the named refusal on
     stderr ("the benchmark pipeline is not included in this library build")
  4. proxicord_open on the tiny fixture     -> non-NULL handle
  5. proxicord_search, k=10                 -> rc 10, ids[0] == 7 (the query
     IS corpus row 7), dists[0] ~ 0, unique ids, ascending distances
  6. error codes: dim mismatch -> -2, k <= 0 -> -4, NULL handle -> -1
  7. proxicord_close, plus the documented close(NULL) no-op

Each CLI check runs in its OWN subprocess: the CLI's output must be captured
at the OS level, and Rust initializes its stdout/stderr Win32 handles once
per process — a subprocess per call keeps every capture exact and the host
process clean (also the honest pattern for an embedder).

Exit code 0 = all checks passed; nonzero = number of failed checks.

Usage:
  python scripts/ffi_smoke_ctypes.py <library> <fixture-dir>
  # e.g.
  python scripts/ffi_smoke_ctypes.py exports/product_x86_64.dll exports/fixture
  wsl -e python3 /mnt/c/proxicord/scripts/ffi_smoke_ctypes.py \
      /mnt/c/proxicord/exports/product_x86_64.so /mnt/c/proxicord/exports/fixture
"""

import ctypes
import json
import os
import subprocess
import sys

ERROR = 1  # the export build's named-refusal exit code

CLI_CHILD = r"""
import ctypes, sys
lib = ctypes.CDLL(sys.argv[1])
lib.proxicord_cli_run.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
lib.proxicord_cli_run.restype = ctypes.c_int
args = sys.argv[3:]
arr = (ctypes.c_char_p * len(args))(*[a.encode("utf-8") for a in args])
sys.exit(lib.proxicord_cli_run(len(args), arr))
"""


def fail(check, detail):
    print(f"FAIL [{check}] {detail}")
    return 1


def run_cli(lib_path, *args):
    """One embedded-CLI call in its own subprocess: (rc, stdout, stderr)."""
    exe = sys.executable or "python"
    p = subprocess.run(
        [exe, "-c", CLI_CHILD, lib_path, "proxicord_cli_run", *args],
        capture_output=True, text=True,
    )
    return p.returncode, p.stdout, p.stderr


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    lib_path, fixture_dir = sys.argv[1], sys.argv[2]

    lib = ctypes.CDLL(lib_path)
    print(f"loaded: {lib_path}")

    # --- bind the engine ABI (include/proxicord.h) ---
    lib.proxicord_open.argtypes = [ctypes.c_char_p]
    lib.proxicord_open.restype = ctypes.c_void_p
    lib.proxicord_search.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.proxicord_search.restype = ctypes.c_int
    lib.proxicord_close.argtypes = [ctypes.c_void_p]
    lib.proxicord_close.restype = None

    errors = 0

    # 1. The embedded CLI is alive and prints the version banner.
    rc, out, err = run_cli(lib_path, "--version")
    if rc != 0:
        errors += fail("cli --version rc", f"rc={rc} stderr={err!r}")
    elif "proxicord" not in out:
        errors += fail("cli --version out", f"stdout={out!r} (want the version banner)")
    else:
        print(f"PASS [cli --version] rc=0, banner: {out.splitlines()[0].strip()!r}")

    # 2. --stats --json: the offline stats command through the library.
    rc, out, err = run_cli(lib_path, "--stats", "--json")
    if rc != 0:
        errors += fail("cli --stats rc", f"rc={rc} stderr={err!r}")
    elif '"dbpedia-openai"' not in out:
        errors += fail("cli --stats out", f"stdout={out[:200]!r} (want the dataset table)")
    else:
        print('PASS [cli --stats --json] rc=0, dataset table present')

    # 3. The export gate: --benchmark refuses BY NAME (rc 1 + stderr text).
    rc, out, err = run_cli(lib_path, "--benchmark")
    if rc != ERROR:
        errors += fail("cli --benchmark rc", f"rc={rc} (want {ERROR} in an export build)")
    elif "not included in this library build" not in err:
        errors += fail("cli --benchmark msg", f"stderr={err!r} (want the named refusal)")
    else:
        print("PASS [cli --benchmark] named export refusal present, rc=1")

    # 4. open the fixture.
    sidecar = json.load(open(os.path.join(fixture_dir, "ffi_tiny.query.json")))
    dim, k, row = sidecar["dim"], sidecar["k"], sidecar["row"]
    query = (ctypes.c_float * dim)(*sidecar["query"])
    ids = (ctypes.c_uint32 * k)()
    dists = (ctypes.c_float * k)()

    handle = lib.proxicord_open(os.path.join(fixture_dir, "ffi_tiny.index").encode())
    if not handle:
        errors += fail("open", "proxicord_open returned NULL for the fixture")
        return errors
    print(f"PASS [open] handle=0x{handle:x} (dim={dim}, n={sidecar['n_vectors']})")

    # 5. ONE REAL SEARCH: the query is corpus row 7 -> must rank 1.
    rc = lib.proxicord_search(handle, query, dim, k, ids, dists)
    if rc != k:
        errors += fail("search rc", f"rc={rc} (want {k})")
    elif ids[0] != row:
        errors += fail("search rank1", f"ids[0]={ids[0]} (want {row})")
    elif abs(dists[0]) > 1e-4:
        errors += fail("search self-dist", f"dists[0]={dists[0]!r} (want ~0)")
    elif len(set(ids)) != k:
        errors += fail("search uniqueness", f"ids={list(ids)}")
    elif any(dists[i] > dists[i + 1] for i in range(k - 1)):
        errors += fail("search order", f"dists not ascending: {list(dists)}")
    else:
        print(
            f"PASS [search] rc={rc}, rank1=row {row}, self-dist={dists[0]:.3e}, "
            f"unique + ascending"
        )

    # 6. The documented error codes.
    if lib.proxicord_search(handle, query, dim + 1, k, ids, dists) != -2:
        errors += fail("err dim mismatch", "want -2")
    else:
        print("PASS [err dim mismatch] rc=-2")
    if lib.proxicord_search(handle, query, dim, 0, ids, dists) != -4:
        errors += fail("err k<=0", "want -4")
    else:
        print("PASS [err k<=0] rc=-4")
    if lib.proxicord_search(None, query, dim, k, ids, dists) != -1:
        errors += fail("err null handle", "want -1")
    else:
        print("PASS [err null handle] rc=-1")

    # 7. close + the documented no-op.
    lib.proxicord_close(handle)
    lib.proxicord_close(None)
    print("PASS [close] handle closed, close(NULL) no-op survived")

    print(
        f"RESULT: {'PASS — all checks green' if errors == 0 else f'{errors} check(s) FAILED'}"
    )
    return errors


if __name__ == "__main__":
    sys.exit(main())
