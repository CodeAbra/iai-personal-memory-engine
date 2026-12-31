# Benchmarks

Every benchmark ships in [`bench/`](bench/), and the reports behind the numbers
are in [`bench/results/`](bench/results/). Each section ends with the command that
reproduces it.

All results are from release 3.3.1, measured on 30 December 2026 on an Apple M2
Max with 64 GB of memory (macOS 27.2, Python 3.12), with the default embedding
model, `bge-small-en-v1.5`.

| Benchmark | iai-memory | Flat cosine |
|---|---:|---:|
| [Current fact found after a correction](#corrections), Rescue@10 | **1.000** | 1.000 |
| [Superseded wording still found](#corrections), hit@10 | **1.000** | 0.713 |
| [Personal facts after 30 unrelated sessions](#personal-facts), recall@10 | **1.000** | – |
| [Facts after a consolidation cycle](#consolidation), recall@10 | **1.000** | – |
| [LongMemEval-S](#longmemeval-s), R@5 / R@10 | **0.962 / 0.978** | 0.962 / 0.978 |

*Flat cosine* is a plain nearest-neighbour search over the same vectors.

## Quality

### Corrections

Facts are stated over 1,000 synthetic sessions and some are corrected later.
The store is then asked for the current fact and for the exact wording of the
superseded one, before and after a sleep cycle: 3,000 probes over three seeds.

- The current fact is always in the first ten results, with the engine and with
  flat cosine.
- The superseded wording is always in the first ten results with the engine. Flat
  cosine finds it for 71% of the probes.
- Every probe of a corrected fact came back with a contradiction hint, which a
  vector search cannot give.
- The engine marks a contradiction and does not move the current fact up. Its
  mean reciprocal rank is 0.04 below flat cosine, and 0.07 below after a sleep
  cycle.

```bash
python -m bench.contradiction_longitudinal --scale honest --seeds 13 42 137 --n-slices 0 1
```

### Personal facts

Fifty facts per seed are stored and probed, followed by 30 sessions with 500
turns of unrelated conversation and sleep cycles in between. Every fact is in the
first ten results before and after, over three seeds.

The exact fact is the first result for 96% of the probes before the sessions and
for 49% after them. The next section explains why.

```bash
python -m bench.personal_fact_drift --scale honest --seeds 13 42 137
```

### Consolidation

Twenty facts per seed are stored among 40 look-alikes and 100 unrelated
records, then one consolidation cycle runs without an LLM. Every fact is in the
first ten results before and after.

The position inside those ten changes. Consolidation adds summaries, and a
summary can rank above the exact record: the mean rank of the expected fact goes
from 1.4 to 3.2.

```bash
python -m bench.sleep_ablation --seeds 13 42 137
```

### LongMemEval-S

500 questions of the [cleaned dataset](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned)
at a pinned revision. One record holds the user turns of one session, a hit is
any gold session in the first *k* results, and there is no reranker.

| Question type | Questions | R@5 | R@10 |
|---|---:|---:|---:|
| Knowledge update | 78 | 0.987 | 0.987 |
| Multi-session | 133 | 0.985 | 1.000 |
| Single session, assistant | 56 | 0.964 | 0.982 |
| Single session, user | 70 | 0.957 | 0.986 |
| Temporal reasoning | 133 | 0.947 | 0.962 |
| Single session, preference | 30 | 0.867 | 0.900 |
| **All** | **500** | **0.962** | **0.978** |

This is a one-shot retrieval test: it has no corrections and no memory that
builds up over sessions. The full recall pipeline and flat cosine score the same
on every question, so the result shows the embedding model more than the engine.

For comparison, [MemPalace](https://github.com/MemPalace/mempalace) publishes R@5
0.966 for raw retrieval on this benchmark, two questions out of 500 more, and
higher numbers for its tuned hybrid modes. We did not run MemPalace ourselves.

```bash
python -m bench.longmemeval_blind
```

### Community detection

Agreement of the MOSAIC clustering with the known communities of a graph, as
normalized mutual information (1.0 is a perfect match). This one is part of the
test suite and has no report file.

| Graph | NMI |
|---|---:|
| LFR, 1,000 nodes, mixing 0.1 | 1.00 |
| LFR, 1,000 nodes, mixing 0.3 | 1.00 |
| LFR, 1,000 nodes, mixing 0.5 | 0.92 |
| LFR, 5,000 nodes, mixing 0.1 | 1.00 |
| American college football | 0.75 |
| Zachary's karate club | 0.68 |

The same input gives the same clusters on every run, in one process and across
processes.

```bash
python -m pytest tests/test_mosaic_lfr_gauntlet.py -s
```

## Speed and memory

These depend on the machine and on the size of the store. Stop the engine first
(`iai-mcp daemon stop`) if you measure them yourself.

| Measurement | Result |
|---|---:|
| Recall with 100 records, p95 | 11 ms |
| Recall with 1,000 records, p95 | 42 ms |
| Recall with 10,000 records, p95 | 268 ms |
| Embedding one text, p50 / p95 | 56 ms / 222 ms |
| Full centrality pass over 10,000 nodes, p50 | 1.7 s |
| Memory of a process holding 10,000 records and the graph | 800 MB |
| Peak while consolidating 10,000 records, embedding model loaded | 1.3 GB |

Recall is timed on a synthetic store that is already open; embedding the question
comes on top. The result of a centrality pass is cached between recalls.

```bash
python -m bench.neural_map --n 100 --n 1000 --n 10000 --iterations 50
python -m bench.embedder_latency
python -m bench.mosaicsigma_centrality_perf
python -m bench.memory_footprint --n 10000
python -m bench.consolidation_rss_peak --n 10000
```

The session-start payload is capped at about 3,000 tokens in the code
([`session.py`](src/iai_mcp/session.py)). To see how large it is for your own
store, stop the engine and run `python -m bench.tokens --wake-depth standard`.

## Reproducing the results

Install the package from a source checkout as described in
[`CONTRIBUTING.md`](CONTRIBUTING.md) and run the commands from its root. Apart
from `bench.tokens`, the benchmarks above work in a store of their own and do not
touch `~/.iai-mcp`. The quality benchmarks take between 20 seconds and 15 minutes.

LongMemEval-S also needs `pip install huggingface_hub`. It downloads the dataset
(265 MB) on the first run and takes about 80 minutes.
