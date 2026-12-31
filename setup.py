from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py as _OrigBuildPy
from setuptools_rust import Binding, RustExtension

_NATIVE_FEATURES = ["extension-module"]
if sys.platform == "darwin":
    _NATIVE_FEATURES.append("accelerate")

_REPO_ROOT = Path(__file__).parent
_WRAPPER_SRC = _REPO_ROOT / "mcp-wrapper"

_NATIVE_STUB_SRC = _REPO_ROOT / "rust" / "iai_mcp_native" / "iai_mcp_native"
_NATIVE_STUB_FILES = [
    ("__init__.pyi", "iai_mcp_native.pyi"),
    ("embed.pyi", "embed.pyi"),
    ("graph.pyi", "graph.pyi"),
    ("py.typed", "py.typed"),
]


class _BuildWithWrapper(_OrigBuildPy):
    def run(self) -> None:
        # Editable installs must never trigger npm: scripts/install.sh builds the
        # wrapper as a separate step.
        if self.editable_mode:
            super().run()
            return

        super().run()
        self._build_ts_wrapper()
        self._stage_native_stubs()

    def _build_ts_wrapper(self) -> None:
        if not (_WRAPPER_SRC / "package.json").exists():
            raise RuntimeError(
                "mcp-wrapper/package.json not found.  The TypeScript source must be "
                "present to build the MCP wrapper.  If you are building from an sdist, "
                "ensure MANIFEST.in includes the mcp-wrapper source."
            )

        dist_dir = _WRAPPER_SRC / "dist"
        npm_exe = shutil.which("npm")
        force_prebuilt = os.environ.get("IAI_MCP_WRAPPER_PREBUILT") == "1"

        bundle_file = _WRAPPER_SRC / "dist-bundle" / "index.js"

        if npm_exe is not None and not force_prebuilt:
            subprocess.run(
                [npm_exe, "ci", "--prefer-offline"],
                cwd=str(_WRAPPER_SRC),
                check=True,
            )

            subprocess.run(
                [npm_exe, "run", "build"],
                cwd=str(_WRAPPER_SRC),
                check=True,
            )

            if not dist_dir.exists():
                raise RuntimeError(
                    f"Expected {dist_dir} after 'npm run build' but the directory is absent.  "
                    "Check the TypeScript compiler output above for errors."
                )

            subprocess.run(
                [npm_exe, "run", "bundle"],
                cwd=str(_WRAPPER_SRC),
                check=True,
            )
            if not bundle_file.exists():
                raise RuntimeError(
                    f"Expected {bundle_file} after 'npm run bundle' but it is absent.  "
                    "Check the esbuild output above for errors."
                )
        elif dist_dir.exists():
            print(
                f"npm {'forced off' if force_prebuilt else 'not found'}; "
                f"staging prebuilt MCP wrapper from {dist_dir}"
            )
        else:
            raise RuntimeError(
                "Node.js/npm is required to build the MCP wrapper.  "
                "Install Node.js >=18 and ensure 'npm' is on your PATH, or "
                "compile the wrapper on the host first (npm ci && npm run "
                "build in mcp-wrapper/) so mcp-wrapper/dist/ ships prebuilt "
                "into this build environment."
            )

        wrapper_dest = Path(self.build_lib) / "iai_mcp" / "_wrapper"
        if wrapper_dest.exists():
            shutil.rmtree(wrapper_dest)
        wrapper_dest.mkdir(parents=True)

        if bundle_file.exists():
            shutil.copy2(bundle_file, wrapper_dest / "index.js")
        else:
            print(
                "WARN: mcp-wrapper/dist-bundle/index.js absent — staging the "
                "tsc tree, whose bare imports do NOT resolve from a wheel "
                "install. Run 'npm run bundle' on the build host.",
                file=sys.stderr,
            )
            js_files = sorted(dist_dir.glob("*.js"))
            if not js_files:
                raise RuntimeError(
                    f"No *.js files found in {dist_dir}.  "
                    "The 'npm run build' step produced no output."
                )
            for js_file in js_files:
                shutil.copy2(js_file, wrapper_dest / js_file.name)

    def _stage_native_stubs(self) -> None:
        build_lib_root = Path(self.build_lib)
        missing = []
        for src_name, dest_name in _NATIVE_STUB_FILES:
            src = _NATIVE_STUB_SRC / src_name
            if src.exists():
                shutil.copy2(src, build_lib_root / dest_name)
            else:
                missing.append(str(src))
        if missing:
            raise RuntimeError(
                "Native extension stub(s) missing from "
                f"{_NATIVE_STUB_SRC}: {missing}. A wheel must never ship "
                "without native stubs; regenerate via "
                "'cargo run --bin stub_gen -p iai_mcp_native --features stubgen' "
                "and flatten "
                "the staged output into the tracked stub files."
            )


setup(
    cmdclass={"build_py": _BuildWithWrapper},
    rust_extensions=[
        RustExtension(
            "iai_mcp_native",
            path="rust/iai_mcp_native/Cargo.toml",
            binding=Binding.PyO3,
            features=_NATIVE_FEATURES,
            args=["--no-default-features"],
            # ALWAYS release: setuptools-rust defaults in-place/develop builds to
            # the dev profile, and an unoptimized engine must never be the binary a
            # daemon actually loads.
            debug=False,
        ),
        RustExtension(
            "iai_mcp_tools_core",
            path="rust/iai_mcp_tools_core/Cargo.toml",
            binding=Binding.PyO3,
            features=["extension-module"],
            args=["--no-default-features"],
            debug=False,
        ),
    ],
)
