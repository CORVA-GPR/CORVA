# Paired runs

Use the suite runner to compare policies with the same initial workspace, data, model settings and resource limits. Each launch has its own working directory and ledger. Pairing uses the task, workflow and seed.

## Prepare the inputs

Follow [launch and resume](runtime.md#launch-and-resume) through `init` for each configuration. Keep these templates unlaunched. Use separate [validation and test manifests](tasks.md) and check that their evaluation units are disjoint.

```sh
python -m corva.tasks check-partitions \
  --validation manifests/cifar_train/validation.json \
  --test manifests/cifar_test/test.json
```

## Paired workflows

For two workflows per task, save the following as `workflow-spec.json` alongside the configuration files. Use distinct starting files, data or descriptions for `I1` and `I2` while keeping the task contract, evaluation population, worker and budgets fixed.

```json
{
  "tasks": {
    "cifar": {"I1": "cifar-1.json", "I2": "cifar-2.json"},
    "coco":  {"I1": "coco-1.json",  "I2": "coco-2.json"},
    "ade":   {"I1": "ade-1.json",   "I2": "ade-2.json"},
    "vqa":   {"I1": "vqa-1.json",   "I2": "vqa-2.json"}
  },
  "seeds": [19, 23, 31, 43, 59],
  "variants": ["corva", "mono2", "mono3"]
}
```

For a single workflow, use one path per task. To start with a single task, set `require_four_tasks` to `false`. This smaller example uses the configuration from the runtime guide.

```json
{
  "require_four_tasks": false,
  "tasks": {"cifar": "runs/cifar-19/config.json"},
  "seeds": [19],
  "variants": ["corva", "mono2"]
}
```

## Prepare, launch and summarize

Save the chosen specification as `workflow-spec.json`. The first commands copy and verify the starting inputs without making model calls.

```sh
python -m corva.experiments list
python -m corva.experiments prepare --spec workflow-spec.json --output runs/suite
python -m corva.experiments preflight --suite runs/suite/suite.json
```

Check the [policies](variants.md) and the run limits. The next command launches every configured run and incurs model and compute costs. To limit the first invocation to one launch, add `--max-launches 1`.

```sh
python -m corva.experiments run --suite runs/suite/suite.json
```

Use [offline evaluation](runtime.md#offline-evaluation) on each completed ledger. Use `offline-incumbents` for budget-to-qualification metrics. Keep the output in each launch's `offline` directory next to its `ledger` directory.

```sh
python -m corva.experiments summarize --suite runs/suite/suite.json
```

The runner writes `summary.json` next to the suite manifest. The `rows` field records individual launches. `by_variant` aggregates them, and `paired_vs_corva` aligns policies by task, workflow and seed. See [metric definitions](tasks.md#run-summaries-and-incumbent-evidence).

## Retrieval

Exact retrieval uses matching field and gap keys by default. To compare retrieval strategies, initialize a run with `--bank bank.json --retrieval-control` and save it as `config.json`. Use only development records permitted for this task. The first command prepares role queries locally. The second sends the bank documents and queries to an embedding provider and incurs charges. Inspect their contents and provision the provider credential before running it.

```sh
python -m corva.retrieval_index queries --config config.json --out queries.json
python -m corva.retrieval_index prepare --bank bank.json --queries queries.json --out index.json
python -m corva.retrieval_index replay --bank bank.json --manifest config.json \
  --queries queries.json --index index.json --mode all --out replay.json
```

Replay uses the frozen index locally. For live runs, create separate configurations with the same bank.

| Mode | Additional initialization flags |
|---|---|
| Exact with a shared role limit | `--retrieval-control` |
| Semantic | `--retrieval-mode semantic --retrieval-index index.json` |
| Hybrid | `--retrieval-mode hybrid --retrieval-index index.json` |

Semantic keeps up to eight matches at cosine similarity of at least 0.75. Hybrid keeps exact matches first and fills remaining slots with distinct semantic matches. All three controls cap retrieved context at 4,000 tokens per role, including the Profiles returned to Action. Current-run feedback uses exact keys. Budget always reads the complete compatible execution history.

To vary the number of memory records independently, use `--context-k 0`, `--context-k 4` or `--context-k 8` with Exact. This changes the role context while preserving the Profile library and Budget history.

## Budget sweeps

Use a separate suite per limit. Add a top-level field such as `"sweep": {"axis":"input","limit":80000}` to the specification, or pass an equivalent flag to `corva init`.

| Axis | Available caps | Example flag |
|---|---|---|
| Generated tokens | 64000, 128000, 256000 | `--sweep generated 64000` |
| Cumulative input tokens | 80000, 160000, 320000 | `--sweep input 80000` |
| Simulated cost in USD | 5, 10, 20 | `--sweep cost 10` |

The [sweep implementation](../corva/sweeps.py) specifies the accounting rates. Input caps include cached tokens. Simulated cost uses uncached input and generated tokens at fixed rates, independently of provider billing. Cost sweeps use Exact retrieval. All calls reserve capacity before dispatch and settle against usage receipts.
