# CORVA: Contract-Orchestrated Visual Agents for Machine Learning Engineering

Xin Xu<sup>†</sup>, Ke Cheng<sup>†</sup>, Yangru Huang<sup>†</sup>, Hao Wang<sup>†</sup>, Xun Liu, Qian Li, Haibin Lv, Changping Wang, Yi Li, Yuan Wang, Yue Liu, Jun Zhang<sup>*</sup>, Jie Jiang

<sup>†</sup> Equal contribution · <sup>*</sup> Corresponding author<br>
[pkushinnxu@tencent.com](mailto:pkushinnxu@tencent.com) · [neoxzhang@tencent.com](mailto:neoxzhang@tencent.com)

[Quick start](#quick-start) · [Visual tasks](#visual-tasks) · [Run CORVA](#run-corva) · [Controller](docs/runtime.md) · [Citation](#citation)

A detector predicts boxes on a resized image. The evaluator expects coordinates in the original frame. Both sets of coordinates can fit inside the original image, so a bounds check alone can miss the problem.

**CORVA lets a visual ML agent decide whether to repair an export or improve the model.** It records the evidence for each decision, checks that the next step fits the budget and reserves resources to verify the output.

![CORVA follows a bounding box from the workspace through a repair, a delivery check and a separate decision about reusing the procedure.](docs/architecture.png)

Three roles guide a shared ReAct worker.

- **Evidence** traces each diagnosis to workspace files, validation feedback or a registered calculation.
- **Action** proposes executable steps. Each step declares its prerequisites, tools and expected output.
- **Budget** ranks eligible steps using compatible execution histories and the remaining tool and token allowances. Selection requires no model call.

The controller can accept a valid artifact while keeping its procedure out of the reuse library. A reusable procedure must also complete successfully and satisfy its output contract.

## Quick start

Try the geometry check with Python 3.10+ on a CPU. This example uses only the standard library and synthetic coordinates. It needs no dataset, Docker, model or API key.

```sh
git clone https://github.com/CORVA-GPR/CORVA.git
cd CORVA
python3 - <<'PY'
from corva.tasks.geometry import check_resize

trace = {
    "input_size_wh": [640, 480],
    "output_size_wh": [320, 240],
    "scale_xy": [0.5, 0.5],
    "encoded_box_xywh": [5, 10, 40, 50],
}

# The resized box fits inside the original image but uses a different frame.
raw = check_resize(trace["encoded_box_xywh"], trace)
assert not raw["transform_consistency"]

# Map the box back to the original frame before exporting it.
box = raw["inverse_xywh"]
assert check_resize(box, trace)["transform_consistency"]
print("Export box (x, y, width, height):", box)
PY
```

The check reads the recorded resize and the exported box. It uses no ground-truth annotations. The [COCO adapter](docs/tasks.md#coco-bounding-boxes) applies the same check when a detection carries a `resize_trace`.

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

1. [Index local data and prepare manifests](docs/tasks.md#index-existing-native-dataset-files). Keep validation and test annotations outside worker mounts.
2. [Prepare the worker image](runtime/README.md) with the libraries and model assets needed for your task. Generated code runs in Docker with networking disabled.
3. [Initialize a run and check the inputs](docs/runtime.md#launch-and-resume). The preflight step makes no model calls. The default online run uses paid API requests.
4. [Evaluate the selected package offline](docs/runtime.md#offline-evaluation). The controller selects on validation data before the evaluator opens test labels.

For paired runs, see the [suite guide](docs/REPRODUCIBILITY.md) and [policy definitions](docs/variants.md). The [resource guide](docs/resources.md) covers execution limits. The [recovery guide](docs/recovery.md) explains how to continue an interrupted run without repeating completed work.

## Citation

```bibtex
@misc{xu2026corva,
  title = {{CORVA}: Contract-Orchestrated Visual Agents for Machine Learning Engineering},
  author = {Xu, Xin and Cheng, Ke and Huang, Yangru and Wang, Hao and Liu, Xun and Li, Qian and Lv, Haibin and Wang, Changping and Li, Yi and Wang, Yuan and Liu, Yue and Zhang, Jun and Jiang, Jie},
  year = {2026},
  url = {https://github.com/CORVA-GPR/CORVA}
}
```

The code is available under the [MIT license](LICENSE). Datasets, model weights and third-party assets retain their respective licenses.
