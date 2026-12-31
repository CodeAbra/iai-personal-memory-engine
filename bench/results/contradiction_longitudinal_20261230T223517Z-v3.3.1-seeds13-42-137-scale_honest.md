# Contradiction benchmark: PASS

**Run ID:** 20261230T223517Z-v3.3.1-seeds13-42-137-scale_honest
**Duration:** 709.4s

## Environment

| Field | Value |
|---|---|
| `cpu_brand` | Apple M2 Max |
| `cpu_cores_physical` | 12 |
| `ram_gb` | 64.0 |
| `os` | Darwin |
| `os_version` | 27.2.0 |
| `python_version` | 3.12.13 |
| `iai_mcp_version` | 3.3.1 |
| `embedder_model` | bge-small-en-v1.5 |
| `seed_list` | [13, 42, 137] |
| `wall_clock_start_utc` | 2026-12-30T22:35:16.903157+00:00 |
| `scale` | honest |
| `n_sessions` | 1000 |
| `n_probes_pre` | 250 |
| `n_probes_post` | 250 |
| `n_slices` | [0, 1] |
| `k_hits` | 10 |
| `a_threshold` | 0.98 |
| `candidate_pool_size` | 200 |
| `bootstrap_resamples` | 10000 |
| `floor_mode` | relaxed |
| `wall_clock_duration_seconds` | 709.42 |

## Results

| Metric | Engine | Flat cosine |
|---|---|---|
| Rescue@k: the current fact is found after a correction | 1.000 | 1.000 |
| Historical-verbatim hit@k: the superseded wording is found | 1.000 | 0.713 |

## Rank of the current fact against flat cosine

| Sleep cycles | ΔMRR mean | stdev | min | max | above zero across seeds |
|---|---|---|---|---|---|
| 0 | -0.0353 | 0.0042 | -0.0400 | -0.0320 | no |
| 1 | -0.0744 | 0.0360 | -0.1160 | -0.0520 | no |

## Per run

| Seed | Sleep cycles | Superseded wording hit@k (engine / cosine) | Misses | ΔMRR (CI) | Contradiction hints / anti-hits | Verbatim gate | Contradiction gate | Ranks above cosine |
|---|---|---|---|---|---|---|---|---|
| 13 | 0 | 1.000 / 0.692 | 0 | -0.0400 (-0.0580, -0.0240) | 1.000 / 0.696 | PASS | PASS | no |
| 13 | 1 | 1.000 / 0.692 | 0 | -0.0553 (-0.0733, -0.0387) | 1.000 / 0.696 | PASS | PASS | no |
| 42 | 0 | 1.000 / 0.708 | 0 | -0.0340 (-0.0500, -0.0200) | 1.000 / 0.684 | PASS | PASS | no |
| 42 | 1 | 1.000 / 0.708 | 0 | -0.0520 (-0.0693, -0.0360) | 1.000 / 0.692 | PASS | PASS | no |
| 137 | 0 | 1.000 / 0.740 | 0 | -0.0320 (-0.0480, -0.0180) | 1.000 / 0.608 | PASS | PASS | no |
| 137 | 1 | 1.000 / 0.740 | 0 | -0.1160 (-0.1407, -0.0920) | 1.000 / 0.668 | PASS | PASS | no |

**Overall:** PASS (verbatim gate and contradiction gate)

## What is measured

- **Verbatim gate.** A correction must not overwrite the old record: the superseded wording has to stay retrievable, at least as often as with flat cosine and without a miss.
- **Contradiction gate.** At least 80% of the probes for a corrected fact must carry a contradiction hint or anti-hits, which flat cosine cannot provide.
- **Rank against cosine.** Whether the current fact ranks above its flat-cosine position. The engine marks contradictions instead of re-ranking them, so a ΔMRR near zero is expected and does not affect the verdict.
