"""Build hook for proxicord: compiles the Rust engine cdylib via Cargo."""

from __future__ import annotations

import platform
import shutil
import subprocess
from pathlib import Path

from setuptools import Distribution, setup
from setuptools.command.build_py import build_py as _build_py

ROOT = Path(__file__).resolve().parent


def native_lib_name() -> str:
    system = platform.system().lower()
    if system == "windows":
        return "proxicord.dll"
    if system == "darwin":
        return "libproxicord.dylib"
    if system == "linux":
        return "libproxicord.so"
    raise RuntimeError(
        f"Unsupported operating system {platform.system()!r}; "
        "supported systems are Windows, Linux, and macOS."
    )


class CargoBuildPy(_build_py):
    """Compile `cargo build --release --lib` and stage the native library."""

    def run(self) -> None:
        lib_name = native_lib_name()
        target_lib = ROOT / "target" / "release" / lib_name

        if not (ROOT / "Cargo.toml").is_file():
            raise RuntimeError(f"Cargo.toml not found in {ROOT}")

        cargo = shutil.which("cargo")
        if cargo is None:
            raise RuntimeError(
                "Cargo was not found. Installing a prebuilt Proxicord wheel does not "
                "require Rust; building from a source distribution requires the Rust "
                "toolchain. No matching platform wheel may be available for this "
                "Python/OS/architecture."
            )

        cmd = [
            cargo,
            "build",
            "--release",
            "--lib",
            "--locked",
            "--target-dir",
            str(ROOT / "target"),
        ]
        try:
            result = subprocess.run(
                cmd,
                cwd=str(ROOT),
                check=False,
                capture_output=True,
                text=True,
                errors="replace",
            )
        except OSError as exc:
            raise RuntimeError(f"Could not start Cargo build: {exc}") from exc
        if result.returncode:
            output = "\n".join(
                part.strip()
                for part in (result.stdout, result.stderr)
                if part and part.strip()
            )
            if not output:
                output = "Cargo exited without producing output."
            raise RuntimeError(
                f"Cargo build failed with exit code {result.returncode}:\n{output}"
            )

        if not target_lib.is_file():
            raise RuntimeError(f"Expected compiled library at {target_lib}")

        super().run()

        # A source checkout or sdist may contain a native library for another
        # platform. Never carry that binary into this platform's wheel.
        wheel_lib_dir = Path(self.build_lib) / "proxicord" / "lib"
        wheel_lib_dir.mkdir(parents=True, exist_ok=True)
        for path in wheel_lib_dir.iterdir():
            if path.suffix.lower() in {".dll", ".dylib", ".so"}:
                path.unlink()
        shutil.copy2(target_lib, wheel_lib_dir / lib_name)


class BinaryDistribution(Distribution):
    """Mark wheel as platform-specific because it bundles a compiled Rust cdylib."""

    def has_ext_modules(self) -> bool:
        return True


setup(
    distclass=BinaryDistribution,
    cmdclass={"build_py": CargoBuildPy},
)
