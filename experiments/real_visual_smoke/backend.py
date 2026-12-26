"""Train and run local visual models on fixed inputs with a separate offline evaluator."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import time


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(1 << 20):
            value.update(block)
    return value.hexdigest()


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def tiny_cnn():
    import torch.nn as nn
    return nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                         nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(), nn.Linear(1024, 100))


def train_cifar(args):
    import numpy as np
    import torch
    started = time.monotonic()
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    data = np.load(args.training, allow_pickle=False)
    images, labels, indices = data["images"], data["labels"], data["indices"]
    if images.dtype != np.uint8 or images.shape != (len(labels), 32, 32, 3):
        raise ValueError("training images must be uint8 NHWC CIFAR images")
    if labels.dtype.kind not in "iu" or not ((labels >= 0) & (labels < 100)).all():
        raise ValueError("training class IDs must be integers 0..99")
    if len(set(indices.tolist())) != len(labels) or not ((indices >= 0) & (indices < 50000)).all():
        raise ValueError("training indices must be unique official train rows")
    if str(data["source_split"].item()) != "train":
        raise ValueError("only official CIFAR training rows may train this model")
    x = torch.from_numpy(images.copy()).permute(0, 3, 1, 2).float().div(255)
    y = torch.from_numpy(labels.astype(np.int64))
    generator = torch.Generator().manual_seed(args.seed)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y),
               batch_size=args.batch_size, shuffle=True, generator=generator, num_workers=0)
    model = tiny_cnn().to(args.device).train()
    initial = torch.cat([p.detach().flatten().cpu() for p in model.parameters()]).clone()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    losses = []
    for epoch in range(args.epochs):
        total = 0.0
        for xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(xb.to(args.device)), yb.to(args.device))
            loss.backward()
            optimizer.step()
            total += float(loss.detach().cpu()) * len(yb)
        losses.append(total / len(y))
    final = torch.cat([p.detach().flatten().cpu() for p in model.parameters()])
    metadata = {"architecture": "two-conv-tiny-cnn-100", "seed": args.seed,
                "epochs": args.epochs, "batch_size": args.batch_size, "learning_rate": args.learning_rate,
                "training_count": len(y), "source_split": "train", "train_indices": indices.tolist(),
                "training_file_sha256": digest(args.training), "epoch_training_cross_entropy": losses,
                "parameter_l2_change": float(torch.linalg.vector_norm(final - initial)),
                "elapsed_seconds": time.monotonic() - started, "device": args.device,
                "torch_version": str(torch.__version__), "run_origin": "visual_smoke"}
    Path(args.checkpoint).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "metadata": metadata}, args.checkpoint)
    metadata["checkpoint_sha256"] = digest(args.checkpoint)
    write_json(str(args.checkpoint) + ".training.json", metadata)
    print(json.dumps(metadata))


def read_inputs(path):
    from PIL import Image
    spec = json.loads(Path(path).read_text())
    task, records = spec["task"], spec["records"]
    fields = {"cifar": {"split", "index", "image"},
              "coco": {"image_id", "height", "width", "image"},
              "ade": {"id", "height", "width", "image"},
              "vqa": {"question_id", "image_id", "question", "image"}}[task]
    if not records or any(set(row) != fields for row in records):
        raise ValueError("input spec accepts only public image/question fields")
    root = Path(path).parent.resolve()
    images, hashes = [], []
    for row in records:
        source = (root / row["image"]).resolve(strict=True)
        if Path(row["image"]).is_absolute() or not source.is_relative_to(root):
            raise ValueError("input image must stay inside its input directory")
        with Image.open(source) as image:
            images.append(image.convert("RGB"))
        hashes.append({"file": row["image"], "sha256": digest(source)})
    return spec, images, hashes


def infer(args):
    import numpy as np
    from PIL import Image
    import torch
    torch.manual_seed(0)
    torch.set_num_threads(args.threads)
    started = time.monotonic()
    spec, images, hashes = read_inputs(args.inputs)
    task, records = spec["task"], spec["records"]
    checkpoint = Path(args.checkpoint)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    model_files = [checkpoint] if checkpoint.is_file() else sorted(
        p for p in checkpoint.iterdir() if p.is_file() and not p.name.endswith(".source.json"))
    model_receipts = [{"file": p.name, "sha256": digest(p)} for p in model_files]
    with torch.inference_mode():
        if task == "cifar":
            model = tiny_cnn().to(args.device).eval()
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            model.load_state_dict(state["state_dict"])
            x = torch.from_numpy(np.stack([np.array(image) for image in images])).permute(0, 3, 1, 2)
            labels = model(x.to(args.device).float().div(255)).argmax(-1).cpu().tolist()
            predictions = [{"split": row["split"], "index": row["index"], "label": label}
                           for row, label in zip(records, labels)]
        elif task == "coco":
            from torchvision.models.detection import ssdlite320_mobilenet_v3_large
            model = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=91,
                                                score_thresh=0.05).to(args.device).eval()
            model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            results = model([torch.from_numpy(np.array(image)).permute(2, 0, 1).to(args.device).float()/255
                             for image in images])
            detections = []
            allowed = set(spec["category_ids"])
            for row, result in zip(records, results):
                for box, label, score in zip(result["boxes"].cpu().tolist(), result["labels"].cpu().tolist(),
                                             result["scores"].cpu().tolist()):
                    x1, y1, x2, y2 = box
                    if label not in allowed or x2 <= x1 or y2 <= y1:
                        continue
                    detections.append({"image_id": row["image_id"], "category_id": label,
                                       "bbox": [x1, y1, x2-x1, y2-y1], "score": score})
            predictions = {"frame": "original_xywh", "images": [
                {k: row[k] for k in ("image_id", "height", "width")} for row in records],
                "detections": detections}
        elif task == "ade":
            from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation
            processor = SegformerImageProcessor.from_pretrained(checkpoint, local_files_only=True)
            model = SegformerForSemanticSegmentation.from_pretrained(checkpoint, local_files_only=True).to(args.device).eval()
            predictions = []
            for row, image in zip(records, images):
                encoded = processor(images=image, return_tensors="pt").to(args.device)
                logits = model(**encoded).logits
                logits = torch.nn.functional.interpolate(logits, size=(image.height, image.width),
                                                         mode="bilinear", align_corners=False)
                mask = (logits.argmax(dim=1)[0].cpu().numpy() + 1).astype(np.uint8)
                name = "masks/" + hashlib.sha256(row["id"].encode()).hexdigest()[:16] + ".png"
                (output.parent / "masks").mkdir(exist_ok=True)
                Image.fromarray(mask).save(output.parent / name)
                predictions.append({"id": row["id"], "mask": name})
        else:
            from transformers import ViltProcessor, ViltForQuestionAnswering
            processor = ViltProcessor.from_pretrained(checkpoint, local_files_only=True)
            model = ViltForQuestionAnswering.from_pretrained(checkpoint, local_files_only=True).to(args.device).eval()
            predictions = []
            for row, image in zip(records, images):
                encoded = processor(images=image, text=row["question"], return_tensors="pt").to(args.device)
                label = int(model(**encoded).logits.argmax(-1).item())
                predictions.append({"question_id": row["question_id"], "image_id": row["image_id"],
                                    "answer": model.config.id2label[label]})
            predictions.sort(key=lambda row: row["question_id"])
    write_json(output, predictions)
    payload = [{"file": output.name, "sha256": digest(output)}]
    if task == "ade":
        payload.extend({"file": row["mask"], "sha256": digest(output.parent / row["mask"])} for row in predictions)
    receipt = {"task": task, "kind": "actual_model_inference", "count": len(records),
               "input_spec_sha256": digest(args.inputs), "images": hashes, "model_files": model_receipts,
               "program_sha256": digest(__file__), "payload": payload, "device": args.device,
               "torch_version": str(torch.__version__), "elapsed_seconds": time.monotonic()-started,
               "evaluation_labels_read": False, "run_origin": "visual_smoke"}
    write_json(str(output) + ".inference.json", receipt)
    print(json.dumps(receipt))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train-cifar")
    train.add_argument("--training", required=True)
    train.add_argument("--checkpoint", required=True)
    train.add_argument("--epochs", type=int, default=2)
    train.add_argument("--batch-size", type=int, default=64)
    train.add_argument("--learning-rate", type=float, default=0.001)
    train.add_argument("--seed", type=int, default=0)
    run = sub.add_parser("infer")
    run.add_argument("--inputs", required=True)
    run.add_argument("--checkpoint", required=True)
    run.add_argument("--output", required=True)
    for command in (train, run):
        command.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
        command.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.command == "train-cifar":
        train_cifar(args)
    else:
        infer(args)


if __name__ == "__main__":
    main()
