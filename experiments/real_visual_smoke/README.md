# Visual model integration checks

Use these scripts to exercise the complete path from a native dataset to an exported prediction and an offline score. The examples use small, fixed inputs so you can inspect each artifact. Run the commands from the repository root after [installing CORVA](../../README.md#install-and-test).

## Run CIFAR-100 on a CPU

Install PyTorch for your platform. The first command below fetches the official CIFAR-100 archive and checks its checksum. All subsequent steps read local files. Use a fresh run directory each time.

```sh
smoke=experiments/real_visual_smoke
run=runs/cifar-example
python "$smoke/fetch_assets.py" --cache "$run/cache" --tasks cifar
python "$smoke/prepare_samples.py" --cache "$run/cache" --tasks cifar --out "$run/samples"
python "$smoke/backend.py" train-cifar \
  --training "$run/samples/private/cifar/training.npz" \
  --checkpoint "$run/cache/cifar/tiny_cnn.pt" --threads 2

data="$run/samples/data/cifar/test"
out="$run/direct/cifar/test"
python "$smoke/backend.py" infer --inputs "$data/inputs.json" \
  --checkpoint "$run/cache/cifar/tiny_cnn.pt" --output "$out/predictions.json"
python eval/run_cifar.py check --manifest "$data/manifest.json" --artifact "$out/predictions.json"
python eval/run_cifar.py score --offline-test --manifest "$data/manifest.json" \
  --artifact "$out/predictions.json" --annotations "$run/samples/private/cifar/test/annotations.json" \
  --output "$out/evaluation.json"
```

The network trains on rows 0–2047 of the official training split. Validation uses rows 2048–2079. The test split supplies the first 32 test images. Prediction uses only the public inputs and checkpoint. Run the scorer separately with access to the private annotations. Keep the private directory outside all worker mounts.

For a training-only workflow, use `prepare_cifar_training.py --archive PATH --output training.npz` with the same CIFAR archive. This reads just the training member and records the selected indices and file hashes.

## Add detection, segmentation and visual question answering

Install compatible versions of torchvision and transformers. The fetcher downloads model weights, and you supply the dataset files and annotations under their respective licenses. Use `--tasks` to select a subset. Omitting it prepares all four tasks.

| Task | Model | Expected local input |
| --- | --- | --- |
| COCO | SSDLite320 MobileNetV3 | Images 58111 and 127476 plus the full instances annotation file |
| ADE20K | SegFormer-B0 | Validation images 2 and 3 plus their original integer class masks |
| VQAv2 | ViLT-B32 | Questions 885016 and 6818001, their images and native answer records |

The sample directory is flat. [prepare_samples.py](prepare_samples.py) lists the filename prefixes and expected JSON fields. Supply the sample directory with `--figure-bundle` and the COCO instances file with `--coco-annotations`.

```sh
smoke=experiments/real_visual_smoke
run=runs/visual-example
python "$smoke/fetch_assets.py" --cache "$run/cache"
python "$smoke/prepare_samples.py" --cache "$run/cache" --out "$run/samples" \
  --figure-bundle /path/to/samples --coco-annotations /path/to/instances_val2017.json
```

Train the CIFAR model in the same run directory. Run inference on the validation and test partitions, then verify the hashes and partition boundaries before scoring. The replay tool reads `real_smoke_summary.json` from the run directory.

```sh
set -e
python "$smoke/backend.py" train-cifar \
  --training "$run/samples/private/cifar/training.npz" \
  --checkpoint "$run/cache/cifar/tiny_cnn.pt" --threads 2
for task in cifar coco ade vqa; do
  case "$task" in
    cifar) checkpoint="$run/cache/cifar/tiny_cnn.pt";;
    coco) checkpoint="$run/cache/coco/ssdlite320_mobilenet_v3_large_coco-a79551df.pth";;
    ade|vqa) checkpoint="$run/cache/$task";;
  esac
  for partition in validation test; do
    python "$smoke/backend.py" infer \
      --inputs "$run/samples/data/$task/$partition/inputs.json" \
      --checkpoint "$checkpoint" \
      --output "$run/direct/$task/$partition/predictions.json"
  done
done
python "$smoke/verify_smoke.py" --root "$run" --output "$run/real_smoke_summary.json"
```

## Optional local controller

On Apple Silicon, install MLX and mlx-lm in a separate environment. The local provider exposes the same generation interface as the API provider. It records each request, response, token count and model snapshot.

```sh
python -m pip install mlx mlx-lm
python experiments/real_visual_smoke/fetch_local_controller.py --out runs/mlx/cache/controller
CORVA_LOCAL_MODEL_DIR=runs/mlx/cache/controller python -m pytest -q tests/test_local_provider.py
```

For a trusted local run, `controller_smoke.py prepare` builds a workspace with a fixed inference program and explicit file hashes. Use `controller_smoke.py offline` to run the selected artifact on separate inputs. The local backend accepts only preapproved programs. Use the [container worker](../../runtime/README.md) for generated code.

## Inspect a run

- `verify_controller_smoke.py` reads the local ledger, verifies model and inference receipts and compares sealed outputs with direct inference. Specify one attempt per task. All attempts remain in the inventory.
- `export_records.py` creates a redacted local copy of the run. Keep the export out of version control. Review its contents and dataset licenses before sharing.
- `audit_public_export.py` checks the exported file hashes and scans for personal paths, credentials and token arrays.
- `replay_public_smoke.py` reruns inference on a user-supplied export containing verified evaluation labels. Use `verify_public_labels.py` before opting in to label export.

Each command accepts `--help`. The repository contains the implementation and tests. Run outputs, local checkpoints and dataset files stay in your run directory.
