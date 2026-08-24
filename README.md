# context-tier-bench

Measure how **tiered context loading** scales against flat retrieval.

Context databases for AI agents — [OpenViking](https://github.com/volcengine/OpenViking), LlamaIndex's hierarchical indices, and others — claim that summarising content into tiers cuts token spend. This tool measures the claim on your own corpus, with your own tree shape.

## The result that motivated this

Measured against the OpenViking documentation tree, holding one target file fixed while growing the corpus:

| Corpus | Total tokens | Full dump | Tiered | Saving |
| --- | --- | --- | --- | --- |
| `en` | 355,455 | 355,455 | 20,470 | 94.2% |
| `en + zh` | 774,447 | 774,447 | 22,670 | 97.1% |
| `en + zh + design` | 928,413 | 928,413 | 22,770 | 97.6% |
| `en + zh + design + superpowers` | 939,851 | 939,851 | 22,870 | 97.6% |

**The corpus grew 2.64x. The tiered cost grew 11.7%.**

Full-dump cost tracks corpus size directly. Tiered cost tracks *tree shape*, which grows far more slowly. That is the whole argument for hierarchical context, reduced to a number you can reproduce.

Raw output: [`results/openviking-docs-2026-08.json`](results/openviking-docs-2026-08.json)

## Install

```bash
pip install -e ".[tiktoken]"     # most accurate; needs network on first run
pip install -e ".[huggingface]"  # offline; bring your own tokenizer.json
```

## Use

```bash
# Simplest run
context-tier-bench path/to/docs

# Reproduce the table above
context-tier-bench path/to/OpenViking/docs/en \
  --scale-with path/to/OpenViking/docs/zh \
  --scale-with path/to/OpenViking/docs/design \
  --scale-with path/to/OpenViking/docs/superpowers \
  --scaling-target api/05-sessions.md \
  --format markdown

# Offline, with a local BPE vocabulary
context-tier-bench docs --tokenizer huggingface --vocab ./tokenizer.json
```

Each `--scale-with` root is nested under its own directory name before merging, so two corpora that both contain `api/` do not collide, and the growing tree gains depth the way a real one would.

As a library:

```python
from context_tier_bench import FullDump, TieredLoading, load_corpus, resolve_counter

counter = resolve_counter("auto")
corpus = load_corpus("docs/en", counter)

tiered = TieredLoading().cost(corpus, "api/05-sessions.md")
print(tiered.components)   # {'l0': 1000, 'l1': 4000, 'l2': 15470}
print(tiered.total_tokens) # 20470
print(FullDump().cost(corpus, "api/05-sessions.md").total_tokens)  # 355455
```

## The cost model

Three strategies answer one question: *to put document X in front of a model, how many tokens must be sent?*

| Strategy | Model |
| --- | --- |
| `FullDump` | Send the whole corpus. |
| `FlatRAG` | Chunk everything to a fixed size, send the top *k*. Also reports the search-space size the vector index must discriminate across. |
| `TieredLoading` | Walk the directory tree through L0 abstracts and L1 overviews, then read the target as L2. |

`TieredLoading` models an agent that occupies one directory at a time, starting at the root. In each directory it reads that directory's own L1 overview, plus one L0 abstract per child directory to decide where to go next:

```
Cost = L0 x (child directories seen) + L1 x (directories entered + 1) + tokens(target)
```

A file at depth *d* therefore costs *d + 1* overviews. Default tier sizes are 100 tokens for L0 and 2,000 for L1, matching the figures OpenViking documents; override with `--l0-tokens` and `--l1-tokens` if your summariser produces different lengths.

### Search-space drilldown

Tiered retrieval also shrinks what the vector index has to search. On the same corpus:

| Directory | Files below | Chunks to search |
| --- | --- | --- |
| `.` | 90 | 744 |
| `api` | 22 | 226 |

One hop drops 69.6% of the candidates.

## What this does and does not measure

Measured:

- Token cost of assembling context under each strategy
- How that cost scales as a corpus grows
- How the search space narrows as the agent descends

**Not** measured:

- Retrieval accuracy. That needs an embedding model, a VLM and a judged benchmark. For accuracy figures see the OpenViking [benchmark report](https://github.com/volcengine/OpenViking/tree/main/benchmark), published by the project itself.
- Wall-clock latency or indexing cost.

L0 and L1 sizes are treated as nominal constants rather than measured from generated summaries. If your summariser overshoots, tiered cost rises accordingly — pass your real averages via the flags.

## Tokenizers

| Counter | Network | Notes |
| --- | --- | --- |
| `tiktoken` | Required on first run | Most accurate for OpenAI-family models |
| `huggingface` | None | Loads a local `tokenizer.json` |
| `char` | None | Character-ratio approximation, smoke tests only |

`--tokenizer auto` tries them in that order. Absolute counts differ between tokenizers, but every strategy in a run shares one counter, so the ratios that matter stay comparable.

## Development

```bash
pip install -e ".[dev]"
ruff check .
pytest -q
```

## Write-ups

Both in Japanese.

- [OpenVikingってなんだ？ — AIの記憶をlsとfindで辿るコンテキストDB](https://qiita.com/GeneLab_999/items/8f4868b162510ec1e0d2) — what a context database is, the filesystem metaphor behind it, and a walkthrough of getting OpenViking running
- [OpenVikingの3階層コンテキストは本当にトークンを削るのか実測した](https://zenn.dev/genelab_999/articles/7b2c5b5210fdf9) — the measurement in detail, including what the numbers do not cover

## License

MIT
