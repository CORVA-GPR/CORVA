<p align="center">
  <img src="docs/assets/tencent-gpr.svg" width="420" alt="Tencent | GPR">
</p>

<h1 align="center">CORVA:<br> Contract-Orchestrated Visual Agents for Machine Learning Engineering</h1>

<p align="center"><strong>CORVA</strong></p>

<p align="center">
  <img src="docs/assets/badge-arxiv.svg" alt="arXiv Paper">
  <img src="docs/assets/badge-twitter.svg" alt="Twitter / X">
  <img src="docs/assets/badge-xiaohongshu.svg" alt="小红书">
  <a href="https://github.com/CORVA-GPR/CORVA"><img src="docs/assets/badge-github.svg" alt="GitHub"></a>
  <a href="LICENSE"><img src="docs/assets/badge-license.svg" alt="License: MIT"></a>
</p>

---

## 🔥 What's New

- **December 26, 2026** — We released **CORVA**, including the controller, adapters for four vision tasks, and a guide to running paired evaluations.

<a name="citation"></a>

## 📌 Citation

If you use CORVA in your work, please cite:

```bibtex
@misc{xu2026corva,
  title = {{CORVA}: Contract-Orchestrated Visual Agents for Machine Learning Engineering},
  author = {Xu, Xin and Cheng, Ke and Huang, Yangru and Wang, Hao and
            Liu, Xun and Li, Qian and Lv, Haibin and Wang, Changping and
            Li, Yi and Wang, Yuan and Liu, Yue and Zhang, Jun and Jiang, Jie},
  year = {2026},
  url = {https://github.com/CORVA-GPR/CORVA}
}
```

---

## How CORVA works

**Should a vision agent retrain a detector or fix its export?** A detector can predict accurate boxes on a resized image, yet the evaluator expects coordinates in the original frame. Both sets of boxes can fit inside the image, so a bounds check alone can miss the difference.

CORVA checks the resize trace, compares repairs and sets aside resources to verify the export.

[![CORVA follows a bounding box from the workspace through a repair, a delivery check and a separate decision about reusing the procedure.](docs/architecture.png)](docs/architecture.png)

Three roles guide a shared ReAct worker. Select a component to see its implementation.

| Component | What it does in one round |
| :--- | :--- |
| [![Evidence](docs/assets/evidence.svg)](corva/agents.py#L62) | Traces each diagnosis to workspace files, validation feedback or a registered calculation. |
| [![Action](docs/assets/action.svg)](corva/agents.py#L219) | Proposes executable steps and specifies the prerequisites, tools and expected output for each one. |
| [![Budget](docs/assets/budget.svg)](corva/budget.py#L192) | Ranks eligible steps using compatible execution histories and the remaining tool and token allowances. Selection requires no model call. |
| [![ReAct](docs/assets/react.svg)](corva/executor.py#L330) | Runs the selected step with the permitted tools and returns the resulting files and observations. |

The [controller](docs/runtime.md#package-acceptance-and-reuse) can accept a valid artifact while keeping its procedure out of the reuse library. A reusable procedure must also complete successfully and satisfy its output contract.

## Install and test

Use a POSIX host with Python 3.10+ and run these commands from the repository root.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e ".[test]"
python -m pytest -q tests/test_budget.py tests/test_runtime.py tests/test_tasks.py
```

These tests exercise scheduling, a controller loop with scripted model responses, and the task validators and scorers. Run `python -m pytest -q tests` for the full suite. The tokenizer can download its vocabulary on first use. Optional local model tests require a checkpoint.

## Visual tasks

| Task | What the export must preserve | Quality metric |
|---|---|---|
| [CIFAR-100](docs/tasks.md#cifar-100) | Original split and row index for each class prediction | Top-1 accuracy |
| [COCO](docs/tasks.md#coco-bounding-boxes) | Image coverage, category IDs and original-image boxes | Bounding-box AP |
| [ADE20K](docs/tasks.md#ade20k) | Original mask dimensions and integer class IDs | Mean intersection over union |
| [VQAv2](docs/tasks.md#vqav2) | Question IDs, image identity and answer order | VQA consensus accuracy |

You can [check an export](docs/tasks.md#separate-public-checks-and-label-reading-evaluators) independently of the agent. The checker uses a public manifest. The scorer reads annotations in a separate process when invoked through the controller.

## Run CORVA

For [one CIFAR-100 run](#2-run-one-experiment), follow steps 1–3. For the [four-task comparison](#4-compare-policies-on-four-tasks), prepare both data blocks in step 1, define the two functions in step 2 and go to step 4. Run the commands from the repository root in the same Bash session after [installation](#install-and-test). These examples create new splits and runs. To repeat a previous experiment, reuse its recorded split IDs, image, weights, starting files and settings.

### 1. Prepare the worker and data

Use Linux with Docker and a GPU. Set `BASE_IMAGE` to a trusted `repository@sha256:…` image with PyTorch, torchvision, transformers, NumPy, Pillow and the required weights. The [worker](runtime/README.md) has no network access. Set `RAW` to the directory containing your local datasets. Use fresh output directories.

```bash
set -eo pipefail
RAW=/data
GPU=device=0
docker build --build-arg BASE_IMAGE="${BASE_IMAGE:?Set BASE_IMAGE first}" -t corva-worker runtime
IMAGE=$(docker image inspect --format '{{.Id}}' corva-worker)
```

Expand the blocks below for the data preparation commands. Keep `prepared/`, evaluator labels, test inputs and credentials outside the online worker mount.

<details>
<summary>Prepare CIFAR-100 from the official Python archive</summary>

Use the extracted files from a trusted source. Hold out 10,000 training rows for validation. The worker sees the original image order and labels for the remaining 40,000 rows. Reserve the official test split for offline scoring.

```bash
for split in train test; do
  python eval/run_cifar.py index --source "$RAW/cifar-100-python/$split" \
    --source-split "$split" --out-dir "prepared/cifar_$split"
done
echo '{"seed":19,"counts":{"train":40000,"validation":10000}}' > prepared/cifar_train/split.json
echo '{"seed":19,"counts":{"test":10000}}' > prepared/cifar_test/split.json
for split in train test; do
  src=prepared/cifar_$split
  python eval/run_cifar.py prepare --records "$src/records.json" \
    --split-config "$src/split.json" --out-dir "manifests/cifar_$split"
done

mkdir -p runs/data/cifar
mkdir runs/data/cifar/{online,test}
cp prepared/cifar_train/images.npy runs/data/cifar/online/
cp prepared/cifar_test/images.npy runs/data/cifar/test/
python - <<'PY'
import json
from pathlib import Path

train = json.loads(Path("manifests/cifar_train/train.json").read_text())["records"]
ids = {(r["split"], r["index"]) for r in train}
labels = json.loads(Path("prepared/cifar_train/annotations.json").read_text())
rows = [r for r in labels if (r["split"], r["index"]) in ids]
assert len(rows) == len(ids) == 40000
Path("runs/data/cifar/online/train_labels.json").write_text(json.dumps(rows))
PY
```

</details>

<details>
<summary>Prepare COCO, ADE20K and VQAv2 for the comparison</summary>

Use COCO val2017 for detection, ADE20K validation for segmentation and COCO val2014 images for VQAv2. The commands copy images into separate worker directories. VQA splits by question ID, so the same image can appear in both partitions. Keep ADE masks on the evaluator host.

```bash
python eval/run_coco.py index --source "$RAW/coco/annotations/instances_val2017.json" \
  --out-dir prepared/coco
python eval/run_ade.py index --images-dir "$RAW/ADEChallengeData2016/images/validation" \
  --masks-dir "$RAW/ADEChallengeData2016/annotations/validation" --out-dir prepared/ade
python eval/run_vqa.py index --questions "$RAW/vqa/v2_OpenEnded_mscoco_val2014_questions.json" \
  --annotations "$RAW/vqa/v2_mscoco_val2014_annotations.json" --out-dir prepared/vqa

python - "$RAW" <<'PY'
import json, shutil, subprocess, sys
from pathlib import Path

raw = Path(sys.argv[1])
for task in ("coco", "ade", "vqa"):
    src = Path("prepared") / task
    out = Path("manifests") / task
    n = len(json.loads((src / "records.json").read_text())["records"])
    counts = {"validation": n // 2, "test": n - n // 2}
    (src / "split.json").write_text(json.dumps({"seed": 19, "counts": counts}))
    subprocess.run([sys.executable, "-m", "corva.tasks", "prepare", "--task", task,
                    "--records", src / "records.json", "--split-config", src / "split.json",
                    "--out-dir", out], check=True)
    for part, name in [("validation", "online"), ("test", "test")]:
        dst = Path("runs/data") / task / name
        dst.mkdir(parents=True)
        rows = json.loads((out / f"{part}.json").read_text())["records"]
        if task == "ade":
            root = raw / "ADEChallengeData2016/images/validation"
            files = {root / (r["id"] + ".jpg") for r in rows}
        elif task == "coco":
            files = {raw / f"coco/val2017/{r['image_id']:012d}.jpg" for r in rows}
        else:
            files = {raw / f"coco/val2014/COCO_val2014_{r['image_id']:012d}.jpg" for r in rows}
            ids = {r["question_id"] for r in rows}
            data = json.loads((src / "questions.json").read_text())
            data["questions"] = [q for q in data["questions"] if q["question_id"] in ids]
            (dst / "questions.json").write_text(json.dumps(data))
        for image in files:
            shutil.copyfile(image, dst / image.name)
PY
```

</details>

### 2. Run one experiment

Define these two Bash functions once for both the single run and the comparison. They take a task name and a run directory. `init_run` checks that the [partitions](docs/tasks.md) are disjoint, then freezes the inputs. `score_run` uses the same worker image on held-out data after online selection ends.

```bash
init_run() {
  local task=$1 dir=$2 val=$1 testset=$1
  local q=()
  shift 2
  if [[ $task == cifar ]]; then val=cifar_train; testset=cifar_test; fi
  if [[ $task == vqa ]]; then q=(--questions runs/data/vqa/online/questions.json); fi
  python -m corva.tasks check-partitions --paper-sizes \
    --validation "manifests/$val/validation.json" --test "manifests/$testset/test.json"
  python -m corva init --task-manifest "manifests/$val/validation.json" \
    --dataset-root "runs/data/$task/online" --annotations "prepared/$val/annotations.json" \
    --workspace "$dir/workspace" --run-directory "$dir/ledger" \
    --run-id "${dir##*/}" --seed 19 --image "$IMAGE" --gpus "$GPU" \
    --output "$dir/config.json" "${q[@]}" "$@"
}

score_run() {
  local task=$1 dir=$2 testset=$1
  local q=()
  if [[ $task == cifar ]]; then testset=cifar_test; fi
  if [[ $task == vqa ]]; then q=(--questions runs/data/vqa/test/questions.json); fi
  python -m corva offline-incumbents --run-directory "$dir/ledger" \
    --task-manifest "manifests/$testset/test.json" --dataset-root "runs/data/$task/test" \
    --annotations "prepared/$testset/annotations.json" --output-directory "$dir/offline" \
    --image "$IMAGE" --gpus "$GPU" "${q[@]}"
}
```

Initialize CIFAR-100 and check the configuration without calling the model. For another task, change `TASK` to `coco`, `ade` or `vqa` after preparing its data.

```bash
TASK=cifar
RUN=runs/$TASK-19
init_run "$TASK" "$RUN"
python -m corva preflight --config "$RUN/config.json"
```

Wait for `inputs_valid`. Verify GPU access and confirm that your account can use the model in `provider.model`. Set `OPENAI_API_KEY` in the host environment. The default model is `gpt-4o-2024-11-20`. **The next command incurs API and compute costs.** Each run allows up to 20 rounds, 500 tool calls, 128,000 generated tokens and 48 hours by default.

```bash
python -m corva run --config "$RUN/config.json"
```

### 3. Score the completed run

Check `$RUN/ledger/result.json` for the package selected on validation data. After the run finishes, score each selected package on the test partition.

```bash
score_run "$TASK" "$RUN"
```

`$RUN/offline/incumbent_scores.json` lists the successive selections. For a final package, check `status` is `scored` before reading `evaluator.value` in `$RUN/offline/offline_result.json`. A run without a selected package has no final test score.

### 4. Compare policies on four tasks

Use the data and functions from steps 1 and 2. Skip the single launch if you only want the comparison. Create unlaunched templates in fresh directories. Paths inside the specification are relative to the specification file.

```bash
for t in cifar coco ade vqa; do
  init_run "$t" "runs/templates/$t"
done
cat > runs/core.json <<'JSON'
{
  "tasks": {
    "cifar": "templates/cifar/config.json",
    "coco": "templates/coco/config.json",
    "ade": "templates/ade/config.json",
    "vqa": "templates/vqa/config.json"
  },
  "seeds": [19, 23, 31, 43, 59],
  "variants": ["corva", "mono2", "mono3"]
}
JSON

OUT=runs/core
SUITE=$OUT/suite.json
python -m corva.experiments prepare --spec runs/core.json --output "$OUT"
python -m corva.experiments preflight --suite "$SUITE"
```

**This example launches 60 paid runs** across four tasks, five example seeds and three [policies](docs/variants.md). Check that preflight lists all 60 entries with `returncode` equal to `0`. Confirm the model access, host API key and [resource limits](docs/resources.md) before launching.

```bash
python -m corva.experiments run --suite "$SUITE"
```

Check all 60 return codes again. The runner stops at the first failure. Follow the [recovery guide](docs/recovery.md) for interrupted runs. After the suite completes, score each ledger and aggregate the paired results.

```bash
for dir in "$OUT"/*-seed*-*; do
  name=${dir##*/}
  score_run "${name%%-*}" "$dir"
done
python -m corva.experiments summarize --suite "$SUITE"
```

Open `runs/core/summary.json` for individual runs (`rows`), policy aggregates (`by_variant`) and matched comparisons (`paired_vs_corva`). Missing scores remain `null`.

### 5. Change the experiment

Change `OUT` to a fresh directory for each condition and set `SUITE=$OUT/suite.json` again. Repeat the prepare, preflight, launch, scoring and summary steps above.

| Experiment | Change before preparing the suite |
|---|---|
| Additional baselines and [ablations](docs/variants.md) | Add `"mono1"`, `"repair_first"`, `"no_observation"`, `"no_construct"`, `"no_select"` or `"no_recovery"` to `variants`. Run `python -m corva.experiments list` for the full list. |
| [Retrieval](docs/REPRODUCIBILITY.md#retrieval) | Create fresh templates with a development bank, e.g. `init_run cifar runs/exact/cifar --bank bank.json --retrieval-control`. Point the spec at the new templates. The guide includes index building and replay commands. |
| [Budget sensitivity](docs/REPRODUCIBILITY.md#budget-sweeps) | Add `"sweep": {"axis":"generated","limit":64000}` at the top level of the spec for a 64,000-token limit. Use one cap per suite. |
| [Two starting workflows](docs/REPRODUCIBILITY.md#paired-workflows) | Replace each task path with an object containing `I1` and `I2` paths. Supply distinct starting inputs for the two workflows. |

## License

The code is available under the [MIT license](LICENSE). Datasets, model weights and third-party assets retain their respective licenses.
