# Worker environment and model interface

Use a trusted ML image containing Python, PyTorch, torchvision, transformers,
NumPy and Pillow. Add any task-specific dependencies and compatible pretrained
weights before freezing the image. The Dockerfile checks that your base image
can import each required framework.

```sh
docker build --build-arg BASE_IMAGE=YOUR_TRUSTED_IMAGE_AT_DIGEST -t corva-worker runtime
docker image inspect --format '{{.Id}}' corva-worker
```

Pass the returned `sha256:...` ID to `corva init --image`. A pulled repository
reference `repository@sha256:...` is also accepted. Do not pass a mutable tag.
Record the image digest and hardware identity together for each run.

Container execution disables networking. Put permitted pretrained assets and
training inputs in the online data mount before launching. Keep validation and
test evaluator labels outside the worker's mounts. The CLI defaults to a single device
(`--gpus device=0`). A device selector does not establish the GPU model or
memory size. Use an empty GPU selector only for CPU checks.

## Output contract

The worker writes the task's `predictions.json` and this model declaration:

```json
{
  "predictions": "predictions.json",
  "model_files": ["model.pt", "model_config.json"],
  "inference_entry": {"path": "infer.py", "args": []}
}
```

Save it as `model_bundle.json`. Include every imported local model module,
checkpoint, tokenizer/preprocessing asset and configuration under relative
`model_files` paths. The inference entry is included automatically. The bundle
and every file must remain inside the workspace; missing dependencies fail
PathOK. The offline evaluator runs the sealed inference entry separately.

`infer.py` must accept the following arguments and write the same task prediction
format for the public manifest's exact population:

```sh
python infer.py --manifest task_manifest.json --data-root /data \
  --output predictions.json --model-root /model
```

Online code should resolve model files relative to its provided model root;
offline inference mounts the sealed selected package at `/model` read-only.
It must load the selected model without training or choosing a checkpoint from
test outcomes. The offline scorer runs separately after inference. CIFAR input
row identity, COCO original coordinates, ADE class-ID geometry and VQA question
IDs must remain unchanged through export; see [task formats](../docs/tasks.md).

The ReAct worker can write and execute training and inference programs
against these interfaces. Choose the backbone and training recipe in the
initial workspace, then include the resulting checkpoint in the model bundle.
