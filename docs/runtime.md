# Controller and worker

The [controller](../corva/runtime.py) turns a workspace observation into an executable step. The worker can change the workspace. The controller owns permissions, resource accounting, artifact acceptance and the decision to reuse a procedure.

## One round

| Phase | Responsibility | Source |
|---|---|---|
| Observe | Read the current files and run the task checker. Keep validation labels on the evaluator host. | [Observer](../corva/observer_worker.py) |
| Retrieve | Select compatible records for each role. Bind the retrieved records to this round. | [Retrieval](../corva/retrieval.py) |
| Diagnose | Evidence identifies delivery and quality gaps. Each observation points to a source payload and JSON path. | [Role validation](../corva/agents.py) |
| Propose | Action supplies at most one candidate per target group. A Profile declares applicability, required inputs, expected outputs, tool permissions and an executable entry. | [Contracts](../corva/contracts.py) |
| Select | Budget checks the remaining allowance, reserves checking capacity and ranks eligible candidates. | [Budget](../corva/budget.py) |
| Execute | The ReAct worker can read or write files, run Python or request evaluation within the selected permissions. | [Executor](../corva/executor.py) |
| Settle | The Writer records usage, verifies package contents and makes separate decisions about the artifact and the Profile. | [Writer](../corva/writer.py) |

A candidate's **key** groups attempts by target and functional signature. Its **revision** identifies the executable entry. Changing the display name preserves the attempt history. Editing the entry creates a new revision for estimating gain and cost.

Budget compares compatible executions by key, revision, task, metric, partition and executor. It prioritizes active delivery gaps and their prerequisites. Within a tier it compares utility, estimated calls, estimated tokens, evidence coverage and the canonical action ID. An untried key can use a cold probe. A same-revision retry and a revised correction share one recovery ticket per key per launch. The Writer consumes the ticket at dispatch.

The decision is `Keep` for the previous key, `Reroll` for a different key and `Stop` when the eligible set is empty. The two generative roles make at most one request each per round under the default policy. Budget and the Writer run locally.

## Launch and resume

Prepare [task manifests](tasks.md#construct-manifests-from-your-own-recorded-ids) and a [worker image](../runtime/README.md). The example uses the CIFAR training and validation partitions from the task guide. Use Linux with Docker for live runs. Supply permitted training data, validation images and required assets in the worker data directory. Keep validation labels, test data, credentials and the ledger outside that directory and the workspace.

```sh
IMAGE=$(docker image inspect --format '{{.Id}}' corva-worker)
RUN=runs/cifar-19

python -m corva init \
  --task-manifest manifests/cifar_train/validation.json \
  --dataset-root /data/cifar_online_only \
  --annotations prepared/cifar_train/annotations.json \
  --workspace "$RUN/workspace" \
  --run-directory "$RUN/ledger" \
  --run-id cifar-19 --seed 19 \
  --image "$IMAGE" \
  --output "$RUN/config.json"

python -m corva preflight --config "$RUN/config.json"
```

`init` records hashes of the task manifest, evaluator inputs, worker data and installed controller sources. Use a fresh run ID and directories when changing these inputs. The default run starts with an empty experience bank. Add `--bank path/to/bank.json` to include compatible development episodes. See [retrieval](REPRODUCIBILITY.md#retrieval) for index options.

For VQAv2, add `--questions` with a public question file inside `--dataset-root`. For ADE20K, keep all ground-truth masks outside the worker mounts. Each task has its own [export format](tasks.md).

`preflight` checks the frozen inputs and Docker configuration without a model call. Before starting, provide `OPENAI_API_KEY` through the host environment and check the model and resource settings in the configuration. The next command makes paid requests.

```sh
python -m corva run --config "$RUN/config.json"
```

Generated Python runs inside a container with networking disabled, a read-only data mount and a writable workspace. The worker image is pinned by digest. Preload required libraries and weights. Only expose data permitted for this run.

After an interruption, inspect the ledger and [recover pending operations](recovery.md) before continuing. A resumed run can make new paid calls.

```sh
python -m corva recover --config "$RUN/config.json"
python -m corva resume --config "$RUN/config.json"
```

## Limits and receipts

The [CLI](../corva/cli.py) creates a run with the following defaults.

| Scope | Default |
|---|---|
| Launch | 20 rounds, 500 tool calls, 128,000 generated tokens and 48 hours |
| Stage | 100 calls, 32,000 generated tokens and 2 hours |
| Checker reserve within the stage | 8 calls and 2,000 generated tokens |
| Generation | 4,096 output tokens per request, bounded by remaining capacity |
| Worker | One GPU selected by `--gpus device=0`. Use `--gpus ''` with a CPU-compatible image for CPU execution. |

Each generation has a request ID, a request digest and an actual usage receipt. A reservation protects capacity until settlement. The Writer debits actual usage once and returns unused capacity. See [resource accounting](resources.md) for deadline and process limits.

## Package acceptance and reuse

The worker writes `predictions.json`, `model_bundle.json`, an inference entry and all declared dependencies. See the [bundle schema](../runtime/README.md#output-contract).

The checker verifies a new or changed artifact from the current execution. Changing only timestamps leaves the artifact identity unchanged. A bundle can also change when the worker supplies a missing dependency or replaces a mask while retaining its relative path. The Writer verifies the checked bytes, seals the artifact outside worker mounts and chooses the accepted package with the best validation score. A separate check requires successful execution and satisfied output predicates before adding a Profile to the reuse library.

## Offline evaluation

Use the same image and a separate directory containing the public test inputs. The inference process reads the sealed package at `/model`. The host evaluator opens the private test annotations after inference finishes.

```sh
python -m corva offline-score \
  --run-directory "$RUN/ledger" \
  --task-manifest manifests/cifar_test/test.json \
  --dataset-root /data/cifar_test_images_only \
  --annotations prepared/cifar_test/annotations.json \
  --output-directory "$RUN/offline" \
  --image "$IMAGE"
```

To evaluate each successive validation-selected package, use `offline-incumbents` with the same arguments in a fresh output directory. It also records the final package's score. This route provides the [incumbent receipts](tasks.md#run-summaries-and-incumbent-evidence) used to measure the budget consumed before the first qualifying selection. Keep test labels and scores outside online prompts, memory, selection and stopping.
