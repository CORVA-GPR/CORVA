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

<p align="center">
  <a href="#quick-start"><img src="docs/assets/quickstart.svg" alt="Quick start"></a>
  <a href="#visual-tasks"><img src="docs/assets/tasks.svg" alt="Visual tasks"></a>
  <a href="docs/runtime.md"><img src="docs/assets/controller.svg" alt="Controller"></a>
  <a href="#run-corva"><img src="docs/assets/run.svg" alt="Run CORVA"></a>
  <a href="LICENSE"><img src="docs/assets/license.svg" alt="MIT License"></a>
</p>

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

## Authors and contact

<p align="center">
  Xin&nbsp;Xu<sup>†</sup>, Ke&nbsp;Cheng<sup>†</sup>, Yangru&nbsp;Huang<sup>†</sup>, Hao&nbsp;Wang<sup>†</sup><br>
  Xun&nbsp;Liu, Qian&nbsp;Li, Haibin&nbsp;Lv, Changping&nbsp;Wang, Yi&nbsp;Li, Yuan&nbsp;Wang, Yue&nbsp;Liu, Jun&nbsp;Zhang<sup>*</sup>, Jie&nbsp;Jiang
</p>

<p align="center">
  <sup>†</sup> Equal contribution &nbsp;·&nbsp; <sup>*</sup> Corresponding author<br>
  <strong>Contact</strong> &nbsp; <a href="mailto:pkushinnxu@tencent.com">pkushinnxu@tencent.com</a> &emsp; <a href="mailto:neoxzhang@tencent.com">neoxzhang@tencent.com</a>
</p>

## License

The code is available under the [MIT license](LICENSE). Datasets, model weights and third-party assets retain their respective licenses.
