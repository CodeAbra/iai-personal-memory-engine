# Third-party notices

iai-memory is released under the MIT license; see [LICENSE](LICENSE). It builds
on the software listed here, each under its own license. Versions are the ones
resolved when this file was last updated.

## Python runtime dependencies

pip installs these next to the package. They are not part of the wheel.

| Package | Version | License | Author or maintainer | Source |
|---|---|---|---|---|
| numpy | 2.2.6 | BSD-3-Clause | NumPy Developers | https://github.com/numpy/numpy |
| scipy | 1.17.1 | BSD-3-Clause | SciPy Developers | https://github.com/scipy/scipy |
| numba | 0.65.1 | BSD-2-Clause | Anaconda, Inc. and the Numba project | https://github.com/numba/numba |
| tiktoken | 0.13.0 | MIT | OpenAI, Shantanu Jain | https://github.com/openai/tiktoken |
| cryptography | 48.0.0 | Apache-2.0 OR BSD-3-Clause | The Python Cryptographic Authority | https://github.com/pyca/cryptography |
| keyring | 25.7.0 | MIT | Kang Zhang, Jason R. Coombs | https://github.com/jaraco/keyring |
| cachetools | 7.1.4 | MIT | Thomas Kemmer | https://github.com/tkem/cachetools |
| psutil | 7.2.2 | BSD-3-Clause | Giampaolo Rodola | https://github.com/giampaolo/psutil |
| pandas | 2.3.3 | BSD-3-Clause | The Pandas Development Team | https://github.com/pandas-dev/pandas |
| zstandard | 0.25.0 | BSD-3-Clause | Gregory Szorc | https://github.com/indygreg/python-zstandard |
| pypdf | 6.14.2 | BSD-3-Clause | Mathieu Fenniak and contributors | https://github.com/py-pdf/pypdf |
| setproctitle | 1.3.7 | BSD-3-Clause | Daniele Varrazzo | https://github.com/dvarrazzo/py-setproctitle |

## npm packages in the wheel

The wheel ships the MCP server as one bundled file, `iai_mcp/_wrapper/index.js`,
which contains these packages:

| Package | Version | License | Copyright | Source |
|---|---|---|---|---|
| @modelcontextprotocol/sdk | 1.29.0 | MIT | 2024 Anthropic, PBC | https://github.com/modelcontextprotocol/typescript-sdk |
| zod | 3.25.76 | MIT | 2025 Colin McDonnell | https://github.com/colinhacks/zod |
| zod-to-json-schema | 3.25.2 | ISC | 2020 Stefan Terdell | https://github.com/StefanTerdell/zod-to-json-schema |
| ajv | 8.18.0 | MIT | 2015-2021 Evgeny Poberezkin | https://github.com/ajv-validator/ajv |
| ajv-formats | 3.0.1 | MIT | 2020 Evgeny Poberezkin | https://github.com/ajv-validator/ajv-formats |
| fast-deep-equal | 3.1.3 | MIT | 2017 Evgeny Poberezkin | https://github.com/epoberezkin/fast-deep-equal |
| json-schema-traverse | 1.0.0 | MIT | 2017 Evgeny Poberezkin | https://github.com/epoberezkin/json-schema-traverse |
| fast-uri | 3.1.7 | BSD-3-Clause | 2011-2021 Gary Court, 2021-present The Fastify team | https://github.com/fastify/fast-uri |

## Rust crates in the wheel

The native extension is built from these crates. The table covers macOS, Linux
and Windows; exact versions are in `Cargo.lock`, and the sources are on
[crates.io](https://crates.io).

| License | Crates |
|---|---|
| MIT OR Apache-2.0 | accelerate-src, ahash, allocator-api2, base64, bitflags, block-buffer, candle-core, candle-nn, cfg-if, cpufeatures, crc32fast, crossbeam-deque, crossbeam-epoch, crossbeam-utils, crypto-common, daachorse, dary_heap, derive_builder, derive_builder_core, derive_builder_macro, digest, dirs, dirs-sys, displaydoc, either, encode_unicode, enum-as-inner, equivalent, errno, fixedbitset, flate2, fnv, form_urlencoded, fs4, getrandom, half, hashbrown, heck, http, ident_case, idna, idna_adapter, indexmap, itertools, itoa, libc, lock_api, log, matrixmultiply, memmap2, minimal-lexical, monostate, monostate-impl, ndarray, num-complex, num-integer, num-traits, num_cpus, once_cell, parking_lot, parking_lot_core, paste, percent-encoding, petgraph, portable-atomic, ppv-lite86, proc-macro2, pyo3, pyo3-ffi, pyo3-macros, pyo3-macros-backend, quote, rand, rand_chacha, rand_core, rand_distr, rand_pcg, rawpointer, rayon, rayon-cond, rayon-core, regex, regex-automata, regex-syntax, rustc-hash, rustls-pki-types, rustversion, scopeguard, seq-macro, serde, serde_core, serde_derive, serde_json, sha2, smallvec, socks, stable_deref_trait, static_assertions, syn, thiserror, thiserror-impl, typed-path, typenum, unicode-normalization-alignments, unicode-segmentation, unicode-width, unicode_categories, ureq, url, utf16_iter, utf8_iter, uuid, winapi, windows-link, windows-sys, windows-targets, windows_x86_64_msvc, write16, zeroize |
| MIT | bytes, castaway, compact_str, console, darling, darling_core, darling_macro, dyn-stack, dyn-stack-macros, float8, gemm, gemm-c32, gemm-c64, gemm-common, gemm-f16, gemm-f32, gemm-f64, generic-array, indicatif, libm, nom, number_prefix, onig, onig_sys, pulp, pulp-wasm-simd-flag, raw-cpuid, reborrow, simd-adler32, strsim, synstructure, sysctl, unit-prefix, zip, zmij |
| Unicode-3.0 | icu_collections, icu_locid, icu_locid_transform, icu_locid_transform_data, icu_normalizer, icu_normalizer_data, icu_properties, icu_properties_data, icu_provider, icu_provider_macros, litemap, tinystr, writeable, yoke, yoke-derive, zerofrom, zerofrom-derive, zerovec, zerovec-derive |
| Apache-2.0 | ciborium, ciborium-io, ciborium-ll, esaxx-rs, hf-hub, rustworkx-core, safetensors, spm_precompiled, tokenizers |
| MIT OR Apache-2.0 OR Zlib | bytemuck, bytemuck_derive, macro_rules_attribute, macro_rules_attribute-proc_macro, miniz_oxide |
| Unlicense OR MIT | aho-corasick, byteorder, memchr |
| Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT | linux-raw-sys, rustix |
| BSD-2-Clause OR Apache-2.0 OR MIT | zerocopy, zerocopy-derive |
| ISC | rustls-webpki, untrusted |
| (MIT OR Apache-2.0) AND Unicode-3.0 | unicode-ident |
| 0BSD OR MIT OR Apache-2.0 | adler2 |
| Apache-2.0 AND ISC | ring |
| Apache-2.0 OR BSL-1.0 | ryu |
| Apache-2.0 OR ISC OR MIT | rustls |
| BSD-2-Clause | numpy |
| BSD-3-Clause | subtle |
| CDLA-Permissive-2.0 | webpki-roots |
| LGPL-3.0-or-later OR MPL-2.0 | priority-queue |
| MPL-2.0 | option-ext |
| Zlib | foldhash |

`priority-queue` is used under MPL-2.0. The MPL-2.0 crates are unmodified.

## Embedding models

The engine downloads its embedding model from Hugging Face on first use; no model
is part of the package. `BAAI/bge-small-en-v1.5` is the default and
`intfloat/multilingual-e5-small` is used when more languages are enabled. Both
are MIT-licensed.

## Optional and development dependencies

- The `migration` extra installs lancedb (Apache-2.0).
- The `dev` extra installs pytest, pytest-timeout, pytest-xdist and ruff (MIT),
  reportlab, networkx and scikit-learn (BSD-3-Clause), defusedxml (PSF-2.0) and
  hypothesis-networkx (Apache-2.0).

## Updating this file

Update the tables when the dependencies in `pyproject.toml`,
`mcp-wrapper/package.json` or a `Cargo.toml` change. These commands print the
current versions and licenses:

```bash
pip install pip-licenses && pip-licenses --with-authors --with-urls
npm ls --omit=dev --all --prefix mcp-wrapper
cargo tree -p iai_mcp_native -e normal --prefix none -f "{p} {l}"
cargo tree -p iai_mcp_tools_core -e normal --prefix none -f "{p} {l}"
```

`tests/test_release_hardening.py` checks that every direct runtime dependency is
named here.
