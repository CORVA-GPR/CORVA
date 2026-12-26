# Visual task adapters

Use [`corva.tasks`](../corva/tasks/) to prepare public record IDs, validate the structure of an export and compute quality with private annotations. You can use these tools independently of the controller. Install the [test dependencies](../README.md#install-and-test) for all four tasks, including the official COCO evaluator.

## Index existing native dataset files

Run the commands for your task from the repository root. Use locally acquired dataset files and fresh output directories.

```sh
python eval/run_cifar.py index --source /data/cifar-100-python/train \
  --source-split train --out-dir prepared/cifar_train
python eval/run_cifar.py index --source /data/cifar-100-python/test \
  --source-split test --out-dir prepared/cifar_test

python eval/run_coco.py index --source /data/coco/annotations/instances_val2017.json \
  --out-dir prepared/coco

python eval/run_ade.py index --images-dir /data/ADEChallengeData2016/images/validation \
  --masks-dir /data/ADEChallengeData2016/annotations/validation \
  --out-dir prepared/ade

python eval/run_vqa.py index --questions /data/vqa/v2_OpenEnded_mscoco_val2014_questions.json \
  --annotations /data/vqa/v2_mscoco_val2014_annotations.json --out-dir prepared/vqa
```

Each directory contains public `records.json`, private `annotations.json` and `index_receipt.json` with file digests. Keep these directories on the host. Copy only approved inputs into the worker data directory.

- **CIFAR** indexing accepts the complete official Python archive split and writes a label-free `images.npy` in original row order. Only load trusted official pickles. The restricted unpickler allows selected NumPy constructors and still requires host resources to load the arrays.
- **COCO** indexing reads image geometry, category IDs and instance annotations. Place the permitted images in the worker's data directory.
- **ADE** indexing joins images and masks by relative path stem. It stores a reference to the ground-truth mask directory, which stays on the evaluator host.
- **VQA** indexing joins questions and answers by question ID and verifies the corresponding image IDs. Place the public `questions.json` under the worker data directory and keep the human answers private.

## Construct manifests from your own recorded IDs

`prepare` accepts explicit string IDs in a `partitions` object or a seed and per-partition counts. Each ID must occur exactly once. The seeded option ranks IDs by SHA-256 of the seed, a null byte and the record ID, so row order has no effect.

For CIFAR, split the official training rows between training and validation and keep the official test rows separate. The following example writes two split definitions. Use fresh paths for your split definitions and output files.

```sh
printf '%s\n' '{"seed":19,"counts":{"train":40000,"validation":10000}}' > prepared/cifar_train/split.json
printf '%s\n' '{"seed":19,"counts":{"test":10000}}' > prepared/cifar_test/split.json

python eval/run_cifar.py prepare --records prepared/cifar_train/records.json \
  --split-config prepared/cifar_train/split.json --out-dir manifests/cifar_train
python eval/run_cifar.py prepare --records prepared/cifar_test/records.json \
  --split-config prepared/cifar_test/split.json --out-dir manifests/cifar_test

python -m corva.tasks check-partitions \
  --validation manifests/cifar_train/validation.json \
  --test manifests/cifar_test/test.json
```

To train a worker, provide only the training labels for IDs in `manifests/cifar_train/train.json`. The full annotation file also contains validation labels. Keep that file private.

For COCO, ADE and VQA, select explicit IDs or counts matching the corresponding `records.json`. For example, a VQA input containing only questions 100 and 101 accepts this `splits.json`.

```json
{"partitions": {"validation": ["100"], "test": ["101"]}}
```

```sh
python -m corva.tasks prepare --task vqa --records prepared/vqa/records.json \
  --split-config splits.json --out-dir manifests/vqa
```

CIFAR IDs have the form `train:123` or `test:123`. COCO uses decimal image IDs, ADE uses image-name IDs, and VQA uses decimal question IDs. Two questions about the same image can belong to different partitions.

## Separate public checks and label-reading evaluators

The [example manifests](../configs/tasks/) show the public schema. For a real task use the manifests generated above. The following example uses a CIFAR validation export.

```python
from corva.tasks import artifact_files, check_artifact, load_manifest, score_artifact

manifest = load_manifest("manifests/cifar_train/validation.json")
predictions = "output/predictions.json"
receipt = check_artifact(manifest, predictions)
assert receipt["passed"], receipt["checks"]
files_to_seal = artifact_files(manifest, predictions)

# Run the next step on the evaluator host with access to validation labels.
scored = score_artifact(manifest, predictions, "prepared/cifar_train/annotations.json")
assert scored["status"] == "scored", scored["status"]
print(scored["evaluator"]["value"])
```

`check_artifact` verifies schema, identity, coverage, dimensions and value ranges without opening annotations. Its `payload_files` list records relative paths, byte counts and SHA-256 digests for every required file. Preserve the relative directory structure when packaging masks.

`score_artifact` checks the export before opening labels. Its status distinguishes `scored`, `rejected` and `evaluation_error`. Native scores use a 0–100 scale. Test scoring requires `offline_test=True` or the CLI flag `--offline-test`. Use a separate evaluator after sealing the selected model. Keep test data and scores outside the online worker, controller and experience bank.

## CIFAR-100

Use a list of records keyed by the official split and original row index. Each label is an integer from 0 to 99. The following example illustrates one prediction.

```json
[{"split": "train", "index": 123, "label": 42}]
```

Predictions cover exactly the declared IDs. Annotations can cover the entire source split. The scorer joins rows by ID and measures top-1 accuracy over the full declared population.

```sh
python eval/run_cifar.py check --manifest manifests/cifar_train/validation.json \
  --artifact output/predictions.json
python eval/run_cifar.py score --manifest manifests/cifar_train/validation.json \
  --artifact output/predictions.json --annotations prepared/cifar_train/annotations.json
```

## COCO bounding boxes

List all processed images under `images`, including those with no detections. Use original-image coordinates in `[x, y, width, height]` order. A detection needs a valid image ID, category ID, finite confidence in [0, 1] and a positive box inside the image.

```json
{
  "frame": "original_xywh",
  "images": [{"image_id": 1, "height": 480, "width": 640}],
  "detections": [{
    "image_id": 1,
    "category_id": 1,
    "bbox": [10, 20, 80, 100],
    "score": 0.9,
    "resize_trace": {
      "input_size_wh": [640, 480],
      "output_size_wh": [320, 240],
      "scale_xy": [0.5, 0.5],
      "encoded_box_xywh": [5, 10, 40, 50]
    }
  }]
}
```

Save this synthetic example as `detections.json` to run a label-free check against the bundled example manifest.

```sh
python eval/run_coco.py check --manifest configs/tasks/coco.example.json \
  --artifact detections.json
```

For a pure resize, the optional `resize_trace` lets CORVA invert the recorded transform and compare all four coordinates against `bbox` within a tolerance of one millionth of an original pixel. The trace supports scaling without crops or padding. Without the trace, the adapter can check frame declarations and bounds alone. Only native detection fields reach `pycocotools.COCOeval`.

For your own dataset, use the corresponding full manifest and detections. Bounding-box AP averages IoU thresholds from 0.50 through 0.95 in steps of 0.05, across all areas with a maximum of 100 detections per image.

```sh
python eval/run_coco.py score --manifest manifests/coco/validation.json \
  --artifact output/detections.json --annotations prepared/coco/annotations.json
```

## ADE20K

Each image ID points to a mask relative to the prediction index. Keep each mask inside the export directory and give each image a distinct file.

```json
[{"id": "ADE_val_00000001", "mask": "masks/ADE_val_00000001.png"}]
```

Use a two-dimensional integer PNG or a non-pickled NumPy array with the image's original dimensions. Convert zero-based predictions to class IDs 1–150 before export. Ground-truth label 0 denotes void. The evaluator accumulates a single confusion matrix over all non-void pixels and averages intersection over union across classes with positive ground-truth support.

```sh
python eval/run_ade.py score --manifest manifests/ade/validation.json \
  --artifact output/masks.json --annotations prepared/ade/annotations.json
```

## VQAv2

Export a nonempty answer for each required question. CORVA checks image identity and ascending question order.

```json
[{"question_id": 100, "image_id": 7, "answer": "two"}]
```

The scorer joins official questions with their ten human answers and computes leave-one-annotator-out consensus. It follows VQAEval's conditional punctuation, number, article and contraction normalization. The receipt includes both the rounded display value and the unrounded mean.

```sh
python eval/run_vqa.py score --manifest manifests/vqa/validation.json \
  --artifact output/answers.json --questions prepared/vqa/questions.json \
  --annotations prepared/vqa/annotations.json
```

## Run summaries and incumbent evidence

Use [paired runs](REPRODUCIBILITY.md) to summarize a suite. The [metrics module](../corva/metrics.py) keeps validation scores separate from held-out scores.

| Field | Definition |
|---|---|
| `ever_valid` | At least one package was accepted during the launch. |
| `valid` | The final delivery passed the offline export checks. |
| `qualified` | A valid final met the [task threshold](../corva/tasks/protocol.py) on held-out data. |
| `fvb` | Percentage of the generated-token allowance consumed at first acceptance. |
| `fqb` | Percentage consumed at the first validation-selected package that met the offline quality threshold. |

Use `python -m corva offline-incumbents` to evaluate each successive validation-selected package. Its `offline/incumbent_scores.json` index binds each artifact ID to a scoring receipt and digest. This sequence establishes which package first qualified. A final-only score supports final qualification.

For a completed launch with a confirmed absence of the relevant event, the event metric uses the full budget. Fields requiring outstanding receipts remain `null`. The summary includes pooled counts and per-seed averages. Comparisons of native quality use pairs in which both final outputs were scoreable.

## Sources and tests

- [CIFAR dataset format](https://www.cs.toronto.edu/~kriz/cifar.html)
- [COCO evaluation code](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py)
- [CSAIL intersection and union reference](https://github.com/CSAILVision/semantic-segmentation-pytorch/blob/master/mit_semseg/utils.py)
- [VQA evaluation code](https://github.com/GT-Vision-Lab/VQA/blob/master/PythonEvaluationTools/vqaEvaluation/vqaEval.py)

```sh
python -m pytest -q tests/test_tasks.py
```
