# CORVA experiment guide

Use the section numbers in the 24-page preprint to choose a run. Commands assume Bash, the repository root and the same Python environment as the [README](README.md#install-and-test). The online commands start fresh runs. Published scores depend on the original splits, starting workspaces, weights, model versions, episode banks and execution records.

| Paper | Run or analysis | Inputs beyond the four task datasets |
|---|---|---|
| Figures 1, 2, 5B–E, S4 | [Local delivery checks](#delivery-cases) | Indexed records and annotations only |
| `4.2, Tables 1 and S2, Figures 4A–B and S2 | [Core and workflow trials](#rq1-delivery-and-native-quality) | Development bank for the full setting, two sets of starting files per task for the extension |
| Appendix C.1, Tables 1C and S2 | [External tasks and imported controllers](#external-comparisons) | External systems, their submissions and grading records |
| `4.3, Figures 4C, 5A and S3 | [Ablations](#rq2-staged-control-and-component-ablations) and [independent audits](#offline-audits) | Matched templates and independently labeled states for diagnostic panels |
| `4.4, Figures 6 and S5, Table S3 | [Bank, context and retrieval controls](#rq3-experience-reuse-and-retrieval) | Bank snapshots, frozen indexes and replay traces |
| `4.5, Figures 7 and S6 | [Resource measurements and nine budget caps](#rq4-resource-use-and-budget-sensitivity) | Provider usage receipts and matching hardware |

Figure 3, Figure S1 and the algorithm in Appendix D describe the same [controller](docs/runtime.md). Table S1 specifies its settings. They require no separate dataset or launch.

## Setup

1. Follow [Install and test](README.md#install-and-test). For the local case checks, run only the five `index` commands in the two expandable [data blocks](README.md#1-prepare-the-worker-and-data) with `RAW` pointing to your extracted files.
2. For online work, complete both data blocks and the Docker build in [step 1](README.md#1-prepare-the-worker-and-data). Define `init_run` from [step 2](README.md#2-run-one-experiment). Skip the single launch and the 60-run README example. Keep the same validation and held-out manifests across policies. The example data split uses seed 19. Use recorded IDs for a specific historical split.
3. Choose a starting bank. For the full setting, place a compatible, verified development bank at `runs/banks/full.json`. If starting from audited episodes, [build a development bank](#build-a-development-bank) first. For an empty-bank trial, set `BANK_FLAGS=()` instead. An empty-bank trial changes the starting condition.
4. Review which operations can safely repeat on the current workspace. Same-entry retries are disabled by default. For an operation verified to be replay-safe, add its flag to `RETRY_FLAGS` before building **all** matched templates. Without eligible retries the retry ablation cannot isolate their effect.

```bash
set -eo pipefail
BANK_FLAGS=(--bank runs/banks/full.json --retrieval-control)
RETRY_FLAGS=()
# Only for operations that are safe to repeat on this workspace:
# RETRY_FLAGS=(--replay-safe-operation deliver --replay-safe-operation improve)
for task in cifar coco ade vqa; do
  init_run "$task" "runs/templates/$task" "${BANK_FLAGS[@]}" "${RETRY_FLAGS[@]}"
done
```

For Table S1, use one H20-96GB per launch, `gpt-4o-2024-11-20`, temperature 0.2, top-p 0.95 and 128k context. Default limits are 20 rounds, 500 tool calls, 128k generated tokens and 48 hours. A stage gets 100 calls, 32k tokens and two hours, including an eight-call and 2k-token checker reserve. Verify the model, credentials, image and GPU on the execution host. The CLI preflight checks frozen inputs and the Docker client. It makes no model requests.

### How to run a suite

The five seeds 19, 23, 31, 43 and 59 are examples for new runs. Supply `--seeds` followed by your recorded integers to change them. Use a fresh suite name for each condition. `prepare` prints the launch count and, when a bank is present, compatible episode and reusable Profile counts. Inspect those counts before spending any budget. To stop before a paid run, execute only the `prepare` line for your experiment and `python paper_runs.py preflight NAME`, replacing `NAME` with the suite name.

Set `OPENAI_API_KEY` on the host. Defining the function is free. **Calling `paper_cycle` runs the entire named suite and incurs API and compute charges.** Step through the four commands separately if you want to inspect each phase.

```bash
paper_cycle() {
  python paper_runs.py preflight "$1" &&
  python paper_runs.py run "$1" &&
  python paper_runs.py score "$1" &&
  python paper_runs.py summarize "$1"
}
```

Each launch writes `runs/paper/NAME/<run_id>/ledger/result.json`. Scoring uses the same image and GPU setting with `runs/data/<task>/test` and held-out annotations. It verifies disjoint IDs and scores successive validation-selected packages into `offline/incumbent_scores.json` and, when a package was selected, `offline/offline_result.json`. Never expose those files to the online worker.

Read `runs/paper/NAME/summary.json`. `rows` contains individual trials. `by_variant` gives pooled counts, per-seed means, sample SDs and scoreable counts. `paired_vs_two_pass` and `paired_vs_corva` align by task, workflow and seed. FVB and FQB are the percentages of the generated-token allowance spent at first acceptance and first qualifying incumbent. A confirmed missing event receives 100%. Unknown outcomes stay `null`. Native effects use shared scoreable pairs. The [metric implementation](corva/metrics.py) computes exact McNemar and Wilcoxon tests and resamples paired seed blocks for confidence intervals.

If a launch fails, inspect the named run's `launch.json`. Use [recovery](docs/recovery.md) for an interrupted ledger. The suite command refuses to restart a partially launched batch. After reconciling the interrupted run, use `python -m corva run --config PATH` only for entries in `suite.json` that have never started. Then run `score` and `summarize` separately.

## Delivery cases

### Offline delivery checks for Figures 1, 2, 5B–E and S4

After indexing all four datasets in the README, run this on the evaluator host. The command reads local annotations and uses temporary files. Keep the report outside all worker inputs.

```bash
mkdir -p runs
python paper_cases.py > runs/delivery-cases.json
```

The script checks each valid control and then applies the corresponding fault. Figure 2 uses COCO image 139872, annotation 3172. The script computes the coordinate residual and IoU for keeping, relabeling and inverse mapping the box. Use `--annotation-id` to try another box on an even-sized image.

These are structural checks. CIFAR indexing preserves pixels and row IDs but drops filenames. Figure 1C uses an ADE20K record of the stated size. The other COCO panels use the largest non-crowd box of the depicted class on the named image. VQA uses each image's local question set. The checks measure neither model quality nor defect frequency.

### Check a saved prediction independently

To inspect an already generated output, put each task's held-out `predictions.json` and any referenced masks in `runs/exports/<task>/`. Run this **offline**, after selection. CIFAR uses Top-1, COCO uses box AP, ADE20K uses mIoU and VQAv2 uses consensus accuracy. The inclusive cutoffs in Appendix B.1 are 78, 33, 38 and 59 on the 0–100 scale. [Export schemas](docs/tasks.md) specify the keys and coordinate conventions.

```bash
for task in cifar coco ade vqa; do
  key=$task
  q=()
  if [[ $task == cifar ]]; then key=cifar_test; fi
  if [[ $task == vqa ]]; then q=(--questions runs/data/vqa/test/questions.json); fi
  args=(--manifest "manifests/$key/test.json" --artifact "runs/exports/$task/predictions.json")
  python "eval/run_$task.py" check "${args[@]}" --output "runs/$task-check.json"
  python "eval/run_$task.py" score "${args[@]}" --offline-test "${q[@]}" \
    --annotations "prepared/$key/annotations.json" --output "runs/$task-score.json"
done
```

Inspect `status`, `qualified` and `evaluator`. A failed check stops the loop. A final export alone gives no first-event timing. Use `paper_runs.py score` for the full incumbent sequence.

## RQ1. Delivery and native quality

### Core comparison · Sections 4.1–4.2, Table 1A–B and Figure 4A–B

Use four unlaunched templates with matching data, workspaces, memory and limits across policies. Start without accepted artifacts or injected defects. Five matched seeds per task give **100 paid launches** across five policies.

```bash
python paper_runs.py prepare core --variants corva mono1 mono2 mono3 repair_first
paper_cycle core
```

In `runs/paper/core/summary.json`, `by_variant` reports pooled Q/V/E, seed summaries, FVB and FQB. Read `native_by_task` for held-out quality and `validation_by_task` for Table S2. The `paired_vs_two_pass.corva` quality comparison uses jointly scoreable outputs. Figure 4B counts `controller_output_tokens` only.

### Two workflows per task · Appendix C.1 and Figure S2B–C

Supply training code, configuration and initialization files for each workflow under `inputs/workflows/<task>/<I1-or-I2>/`. Keep evaluation inputs fixed. Exclude validation and test labels.

| Task | I1 | I2 |
|---|---|---|
| `cifar` | RandAugment | Distilled initialization |
| `coco` | Multiscale training | Pseudo-label initialization |
| `ade` | Boundary loss | Multiscale feature fusion |
| `vqa` | Vocabulary extension | CLIP fusion |

This separate batch uses **120 paid launches**. The summary groups workflows within each seed.

```bash
for task in cifar coco ade vqa; do
  for wf in I1 I2; do
    dir="runs/workflow-templates/$task/$wf"
    mkdir -p "$dir/workspace"
    cp -R "inputs/workflows/$task/$wf/." "$dir/workspace/"
    init_run "$task" "$dir" "${BANK_FLAGS[@]}" "${RETRY_FLAGS[@]}"
  done
done
python paper_runs.py prepare workflows --workflows \
  --templates runs/workflow-templates --variants corva mono2 mono3
paper_cycle workflows
```

### External comparisons

**ReWOO, LATS and the shared export adapter.** The original controller adaptations and the shared adapter are outside this release. For a new comparison, supply those implementations, match the public validation manifest, initial files, bank, model, worker and limits for each seed, and log all branches and retries. For the adapter condition, use the same export transformation for both CORVA and Two-pass. Keep its records separate from the original pair. The commands below analyze graded records. They cannot regenerate the missing agents.

**MLE-bench Lite.** Use a separate environment for the [official benchmark](https://github.com/openai/mle-bench#dataset). Install its pinned checkout with `python -m pip install -e .` from the benchmark root. Configure dataset access there. The five tasks and inclusive thresholds in Appendix B.1 are also defined in [the task protocol](corva/tasks/protocol.py).

```bash
for task in aerial-cactus-identification siim-isic-melanoma-classification \
            plant-pathology-2020-fgvc7 dog-breed-identification aptos2019-blindness-detection; do
  mlebench prepare -c "$task"
done
```

For each competition, use your CORVA integration and the three external systems (MLE-STAR, AIDE and MLEvolve) separately on the public inputs with the same five seeds. The study used adapted systems and an independent MLE-STAR implementation. The external training launchers are unavailable in this repository. Collect one submission per completed trial and keep a row for every failure. Grade each available CSV on the evaluator host. For example, with `SUBMISSIONS` set to the absolute directory of your exported predictions, run the following for one seed and competition.

```bash
task=aerial-cactus-identification
mlebench grade-sample "$SUBMISSIONS/corva/$task/19/submission.csv" "$task"
```

| Competition | Native metric | Qualified if Valid and |
|---|---|---|
| Aerial Cactus | AUC | ≥ 0.90 |
| SIIM–ISIC Melanoma | AUC | ≥ 0.80 |
| Plant Pathology | Mean AUC | ≥ 0.85 |
| Dog Breed | Log loss | ≤ 1.50 |
| APTOS | Quadratic weighted kappa | ≥ 0.75 |

**Import results.** Return to the CORVA environment and repository root. Provide one JSON object per line in `runs/records/`. Include `task` (the competition ID above or a core task key), `variant`, integer `seed`, boolean `valid` and numeric `offline_quality`. Use `null` for a missing score. This example shows the schema for a failed launch.

```json
{"task":"dog-breed-identification","variant":"corva","seed":19,"valid":false,"offline_quality":null}
```

Use the unrounded native score. Core scores use the 0–100 scale. External scores retain the units above. Include all tasks and five seeds per method. For a core comparison, include a boolean `ever_valid`, event budget percentages `fvb` and `fqb`, `validation_quality` with its separate `delivery_valid` flag, and `input_tokens`, `controller_output_tokens`, `gpu_allocation_hours` and `online_wall_hours` when available. For `--reference`, supply matching `paired_inputs_hash` and `test_population_hash` from the run records, so only methods sharing the same inputs and evaluation population are paired. Omit `--reference` for unpaired summaries.

```bash
python paper_compare.py runs/records/external.jsonl --external > runs/external-summary.json
python paper_compare.py runs/records/core.jsonl --reference mono2 > runs/core-import.json
python paper_compare.py runs/records/shared-adapter.jsonl --reference mono2 > runs/adapter-summary.json
```

Inspect `by_variant` for Tables 1 and S2 and `paired` for the controlled differences. Keep the original acceptance events separate from the later validity audit in Appendix C.1. For the original Three-pass event analysis use the corrected S04 acceptance record.


## RQ2. Staged control and component ablations

### Paired interventions · Section 4.3, Figures 4C, 5A and S3A–B

This suite runs **240 paid launches**. Check `RETRY_FLAGS` in [Setup](#setup) before constructing the shared templates. Keep the development bank fixed. With an empty bank, disabling cold probes can leave no eligible action.

```bash
python paper_runs.py prepare ablations --variants corva mono2 \
  no_observation no_construct no_select no_probe no_retry no_probe_retry \
  no_correction no_recovery mono2_feedback mono2_no_recovery
paper_cycle ablations
```

Read `runs/paper/ablations/summary.json` as follows.

| Comparison | Summary field |
|---|---|
| Each of eight ablations minus CORVA | `paired_vs_corva.<variant>.effects.qualified` |
| CORVA minus Two-pass | `paired_vs_two_pass.corva` |
| Structured feedback for Two-pass | `matched_controls.corva_vs_mono2_feedback` |
| Retry and correction tickets disabled for both policies | `matched_controls.no_recovery_vs_mono2_no_recovery` |

For the separate shared-adapter pair in Figures 4C and S3B, use the [independent controller import](#external-comparisons). `mono2_feedback` adds predicate values and source pointers to the prompt.

### Contract checks and independent audits · Appendix C.2

Check policy behavior, admission rules, record identity, question coverage, mask geometry and coordinate frames locally (Figures 5B–E and S4).

```bash
python -m pytest -q tests/test_variants.py tests/test_variant_runtime.py \
  tests/test_agents.py tests/test_writer.py tests/test_tasks.py tests/test_alignment_metrics.py
```

The tests use fixtures. Run [the dataset checks](#delivery-cases) for the named cases, then [score the labeled audit records](#offline-audits) separately.

These independent studies need separate evaluation data and procedures.

- **Figure S3C.** Use five repeats with 50 diagnosis states and 40 fixed-candidate selection states per repeat. Score the failed check, fault level and location together. Hold evidence, candidates, memory, permissions and budget fixed when comparing selectors. Analyze selected repairs on each policy's own trajectories and keep the first-blocker cohort separate.
- **Figure S3D.** Use 60 cases with injected defects per condition and seed. Keep basic file, shape and type checks enabled in both conditions. The suite has no switch for this gate intervention.
- **Appendix C.2.** Audit candidate admission, artifact acceptance and Profile promotion independently with 172, 128 and 140 labeled objects per policy, respectively.

## RQ3. Experience reuse and retrieval

### Build a development bank

Use distinct development run IDs. The Writer exports `ledger/episodes.jsonl` per run. Review the source rosters and provenance first. Exclude target test information, ready-made submissions and images overlapping target evaluation sets. To assemble one **new** full bank, place the approved episode files under `runs/development/full/<source>/episodes.jsonl`. Preserve every original ID and internal reference. Initialize empty-bank contract files for the compatibility checks. After the bank is ready, return to [Setup](#setup) to build the actual matched templates.

```bash
for task in cifar coco ade vqa; do
  init_run "$task" "runs/contracts/$task"
done
mkdir -p runs/banks
python - <<'PY'
import json
from pathlib import Path
from corva.retrieval import bank_records, compatible, initial_profiles

sources = sorted(Path("runs/development/full").glob("*/episodes.jsonl"))
if not sources:
    raise SystemExit("Supply reviewed development episodes first")
rows = [json.loads(line) for p in sources for line in p.read_text().splitlines()]
bank = bank_records(rows)
if len(rows) != len(bank) or not bank:
    raise SystemExit("Expected nonempty development data with unique episode IDs")
for task in ("cifar", "coco", "ade", "vqa"):
    config = json.loads(Path(f"runs/contracts/{task}/config.json").read_text())
    manifest = config["manifest"]
    profiles = initial_profiles(bank, manifest)
    print(task, sum(compatible(r, manifest) for r in bank), len(profiles))
    if not profiles:
        raise SystemExit("No verified compatible Profiles for " + task)
with Path("runs/banks/full.json").open("x") as out:
    json.dump(bank, out)
PY
```

### Bank content and context depth · Section 4.4, Appendix C.3 and Figures 6A–B and S5A–B

Start with the empty bank after the four-task setup. Preparation is local. **Each `paper_cycle` launches 20 paid trials** across four tasks and five matched seeds.

```bash
rq3_prepare() {
  local name=$1 task
  shift
  for task in cifar coco ade vqa; do
    init_run "$task" "runs/$name/$task" "${RETRY_FLAGS[@]}" "$@"
  done
  python paper_runs.py prepare "$name" --variants corva --templates "runs/$name"
}
rq3_prepare memory-empty --retrieval-control
```

```bash
paper_cycle memory-empty
```

Use separate JSON snapshots for templates only, shuffled applicability, raw history, verified half and verified full. Appendix C.3 describes 145 executed Profiles from 12 development sources covering preprocessing (32), training or fine-tuning (47), export or conversion (38) and repair (28). Exclude ready-made submissions, target tests and images shared with target COCO or VQA tasks. Reset the bank for each launch. Figure S5 reuses the core trials for the full bank and unchanged Exact conditions.

Put the files in `runs/banks/`. The templates condition retains the supplied procedural templates. For shuffled applicability use the recorded permutation of applicability assignments. For raw history use the reviewed execution record set. For the half condition use the recorded subset of the verified full bank. Do not change the promotion checks or relabel failed executions as successes. Give development runs their own run IDs to avoid collisions with target episodes. Supply a JSON array of audited development episodes with unique `episode_id` values, role-specific `retrieval_keys` and `views`. Check task contract, schema, permissions, executor, metric and validation partition against each task manifest. Preserve execution and validation evidence for promoted Profiles. A nonempty file can have zero compatible records for a task. Check the counts printed at preparation and verify that the full bank contributes reusable Profiles before launching. The release omits the original source inventory, bank snapshots, shuffle map and half-bank membership.

```bash
for b in templates shuffled raw half full; do
  rq3_prepare "memory-$b" --bank "runs/banks/$b.json" --retrieval-control
done
for k in 0 4 8; do
  rq3_prepare "context-$k" --bank runs/banks/full.json --context-k "$k"
done
```

For a fresh set of all eight additional conditions, the next block starts **160 paid trials**. To reuse the matching full-bank CORVA arm from `core` as in Figure S5, omit `full` from both bank loops and use `by_variant.corva` from its summary.

```bash
for b in templates shuffled raw half full; do paper_cycle "memory-$b"; done
for k in 0 4 8; do paper_cycle "context-$k"; done
```

Compare Qualified and FVB in `runs/paper/NAME/summary.json` by matching task and seed. The context controls vary the number of Exact records in episode-ID order while keeping the initial Profile library and Budget statistics fixed.

### Frozen retrieval replay and online trials · Figures 6C and S5C–D, Tables S1 and S3

For replay, compare Exact, Semantic and Hybrid on unchanged, renamed and stale banks. Change only identifiers for renaming. Document the identifier mapping and which versions are outdated. For Figure S5D, use separate online runs for renamed and stale banks with Exact and Hybrid only. The online stale condition uses 30% outdated Profiles.

Copy the unchanged snapshot to `runs/banks/unchanged.json`. Prepare `runs/banks/renamed.json` with renamed keys and `runs/banks/stale.json` with the outdated records. If the online stale bank differs, build its own index in a fresh directory and use its matching settings. The four default manifests share the same field and gap names, so one query list covers all four. Review the bank before `prepare`, which sends role views, keys and queries to the embedding provider and incurs charges. The queries and replay commands run locally.

```bash
for condition in unchanged renamed stale; do
  bank="runs/banks/$condition.json"
  work="runs/index-$condition"
  mkdir -p "$work"
  rq3_prepare "$condition-exact" --bank "$bank" --retrieval-control
  python -m corva.retrieval_index queries \
    --config "runs/$condition-exact/cifar/config.json" --out "$work/queries.json"
  python -m corva.retrieval_index prepare --bank "$bank" \
    --queries "$work/queries.json" --out "$work/index.json"
  for task in cifar coco ade vqa; do
    python -m corva.retrieval_index replay --mode all --bank "$bank" \
      --manifest "runs/$condition-exact/$task/config.json" --queries "$work/queries.json" \
      --index "$work/index.json" --out "$work/$task-replay.json"
  done
done
```

For `renamed` and `stale` only, run both online suites after checking the inputs and costs. This loop starts **80 paid trials**. Skip it if you only need replay.

```bash
for condition in renamed stale; do
  bank="runs/banks/$condition.json"
  work="runs/index-$condition"
  rq3_prepare "$condition-hybrid" --bank "$bank" --retrieval-mode hybrid \
    --retrieval-index "$work/index.json"
  paper_cycle "$condition-exact"
  paper_cycle "$condition-hybrid"
done
```

Table S1 uses `text-embedding-3-large`, up to eight semantic hits and cosine similarity ≥ 0.75. Hybrid keeps exact matches first and fills remaining slots without duplicates. Evidence and Action each have a 4,000-token retrieval limit. Budget uses complete compatible execution history.

Replay records context selection. To analyze labeled simulated runs, use [the replay audit](#offline-audits). Table S3 measures the fraction of 145 Profiles returned at least once per seed, the share of selected entries marked stale and FQB. The query list enumerates possible requests. Computing the original diagnostics and simulated Qualified also requires the episode-to-Profile mapping, stale flags, recorded query trajectories and simulated outcomes, which are external inputs. Retain the full-budget penalty for a missing first acceptance or qualification in a completed trial.

## RQ4. Resource use and budget sensitivity

### Three budget sweeps · Section 4.5, Appendix C.4 and Figures 7A and S6

Use the four unlaunched task templates from the core comparison. Keep the same worker, validation and test partitions, starting files and five seeds across methods. Each cap gets a fresh suite with 20 launches per method. **The full loop starts 360 paid launches.** To check the setup first, prepare one suite and run its preflight before launching it.

```bash
(
  set -e
  while read -r axis limit <&3; do
    name="rq4-${axis}-${limit}"
    python paper_runs.py prepare "$name" --variants corva mono2 --sweep "$axis" "$limit"
    paper_cycle "$name"
  done 3<<'CAPS'
generated 64000
generated 128000
generated 256000
input 80000
input 160000
input 320000
cost 5
cost 10
cost 20
CAPS
)
```

Each launch retains the 500-tool-call and 48-hour limits in Table S1. Input and cost sweeps also retain the 128,000 generated-token limit. The controller reserves capacity before each request, including retries, then charges the usage on the provider receipt.

| Paper panel | What changes | What to plot for each method |
|---|---|---|
| Figure 7A | Generated tokens across the controller and worker, including failures and retries | Qualified (%) against the cap |
| Figure S6A | Cumulative prompt tokens, including cached input, retrieved context and tool returns | Qualified (%) against the cap. Also report actual input use. |
| Figure S6B | Simulated spending limit in USD | Qualified (%) against mean `simulated_cost_usd`. Connect the two methods at the same cap. |

Input and cost sweeps require `gpt-4o-2024-11-20` and the `o200k_base` tokenizer. For cost sweeps, use Exact retrieval and a provider that reports `prompt_tokens_details.cached_tokens` even when zero. The study charges USD 0.01 per 1,000 uncached input tokens and USD 0.03 per 1,000 generated tokens. Cached tokens count toward the input limit and incur no simulated charge. Exact retrieval makes no embedding calls. A separate comparison using embeddings needs its own token receipts at USD 0.0001 per 1,000 embedding tokens. These rates describe the study's accounting model. Provider invoices can differ.

### Online resource measurements · Figures 4B and 7B

Use `runs/paper/core/summary.json` for the default-budget comparisons. For each sweep point, use `runs/paper/rq4-<axis>-<limit>/summary.json` from the corresponding suite.

- **Figure 4B** uses `controller_output_tokens` divided by 1,000. This includes controller branches and replans and excludes worker generations. Use the core runs for CORVA, One-pass, Two-pass, Three-pass and Repair-first.
- **Figure 7B** compares `input_tokens`, `controller_output_tokens`, `gpu_allocation_hours` and `online_wall_hours`. Divide each method's seed-block values by the overall Two-pass mean for the same resource and multiply by 100. The online clock runs from controller initialization through the final return, including checks and recovery. Offline scoring runs separately. GPU allocation hours equal allocated devices times elapsed hours. Keep a separate device trace for active GPU time.
- **Additional baselines.** Figures 4B and 7B also include ReWOO and LATS. Supply their implementations and matched run records with all branches and replans charged. Use one H20-96GB per launch to match Table S1 and record the actual device identity.

For each method, average the four tasks within each seed. Read the five block values under `by_variant.<method>.seed_blocks` and their mean and sample SD under `by_variant.<method>.summaries.<metric>`. For Figure S6B use the marginal SD of cost horizontally and that of Qualified vertically. Keep incomplete measurements as `null`.

For CORVA minus Two-pass, read `paired_vs_two_pass.corva.effects.qualified` for the mean difference and sample SD in percentage points. Under `paired_vs_two_pass.corva.resources.<metric>`, `mean_difference` and `sample_sd_difference` use the original units. The ratio of means is `normalized_percent`. Subtract this percentage from 100 to report relative savings.

## Offline audits

### Appendices C.1–C.3

Use `paper_audit.py` to summarize independently labeled cases. It runs locally and makes no model calls. Prepare separate JSON Lines files for recovered records and fresh experiments. The origin is your declaration. Keep the underlying manifests, exports, labels and event logs with each cohort.

```bash
python paper_audit.py runs/audits/rechecks.jsonl --origin historical > runs/rechecks-summary.json
python paper_audit.py runs/audits/controls.jsonl --origin new > runs/controls-summary.json
python paper_audit.py runs/audits/replay.jsonl --banks runs/audits/banks.json --origin new > runs/replay-summary.json
```

A single file can contain several studies. Here is a schema example for a new labeled repair case.

```json
{"study":"repair","arm":"corva","seed":19,"id":"repair-001","resolved":true}
```

Each line is one object. Include `study`, `arm` and `id` as nonempty strings, an integer `seed` identifying the repeat, and exactly the fields below. Use JSON booleans for flags. Assign the same case ID to the same matched input across arms. Each study, condition, arm, seed and ID combination must be unique.

| Study | Additional fields | How to prepare a case |
|---|---|---|
| `validity` | `original_valid`, `rechecked_valid`, `acceptance_logged` | Compare the original final verdict with a fresh check of the same export and manifest. Look up the matching acceptance event separately. Keep the original timing, Ever-Valid and Qualified records unchanged. |
| `diagnosis` | `reference`, `diagnosis`, `false_attribution` | For each state, supply two arrays of three strings in order `[failed check, fault level, location]`. A correct diagnosis needs all three matches and no false attribution. |
| `repair` | `resolved` | For each selected repair on that policy's own trajectory, check whether it resolved the targeted fault. |
| `first_blocker` | `resolved` | Use a separate cohort. Inspect only the next selected repair after the first blocker. Report the pooled resolved count and denominator. |
| `selection` | `valid`, `tool_calls` | Freeze Evidence, candidates, memory, permissions and remaining budget. For each selector, record post-action validity and a nonnegative integer tool count. |
| `gates` | `persists`, `violates`, `basic_checks` | Inject the same defect with the gates on and off. Keep file, shape and type checks enabled (`basic_checks` must be true). Count propagation only when the defect survives in the return and violates its contract. |
| `admission`, `acceptance`, `promotion` | `expected`, `actual` | Audit each candidate admission, artifact acceptance or Profile promotion against an independent decision. Count a disagreement as an error. |
| `replay` | `condition`, `returned`, `selected`, `cap`, `first_qualified_tokens`, `final_qualified` | Use one completed simulated launch per task ID, seed, mode and condition. Supply the final qualification flag separately from the first qualifying event. |

For the validity recheck, name the paired arms `corva` and `mono2` to obtain the two-sided exact McNemar test before and after rechecking. For selection, compare deterministic ranking, LLM selection and Repair-first on identical states. For the other controller audits use separate `corva` and `mono2` trajectories where appropriate.

For Table S3, supply a bank map keyed by `unchanged`, `renamed` or `stale`. Each value maps every Profile ID in that condition to a boolean marking whether it is outdated. Use `exact`, `semantic` or `hybrid` as the arm. Map retrieval entries to Profile IDs before scoring.

- `returned` and `selected` are lists of string IDs. Coverage counts distinct Profiles returned across a seed's tasks. Each selection counts toward the stale rate, including repeats. A seed with no selections has an undefined stale rate.
- `cap` is the positive integer generated-token limit. Record cumulative generated tokens at the first validation-selected incumbent that qualified offline. Use `"absent"` only for a confirmed absence, which receives the full-budget FQB penalty. Retain unresolved trials in the roster and wait for complete evidence before summarizing.

Read `seed_blocks` and check the case counts against the planned design. `summary` reports equal-weight seed means and sample SDs. Rates and FQB use percentages. Tool calls use counts. A single seed has no sample SD. The script checks the supplied records and matched IDs for validity, selection and replay. Missing cases across all arms require a separate check against the original roster.
