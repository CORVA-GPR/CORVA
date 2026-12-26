"""Stable task API used by runtime checks and by isolated evaluators."""
from pathlib import Path

from . import scorers
from .checks import validate
from .common import (ContractError, EvaluationError, canonical_hash, file_receipt,
                     load_manifest, require)


def artifact_files(manifest, artifact_path):
    """Validated absolute payload paths; ADE relative tree must be preserved."""
    receipt = check_artifact(manifest, artifact_path)
    require(receipt["passed"], str(receipt["checks"]))
    return [Path(item["path"]) for item in receipt["payload_files"]]


def check_artifact(manifest, artifact_path):
    """Check identity/coverage/geometry/ranges without opening any label file.

    payload_files enumerates the JSON and every ADE mask, with SHA-256 hashes.
    A runtime can copy these files into an immutable selected-artifact package
    and verify the same hashes before handing it to an offline scorer.
    """
    try:
        manifest = load_manifest(manifest)
        before = file_receipt(artifact_path)
        _, files = validate(manifest, artifact_path)
        require(before["sha256"] == files[0]["sha256"], "artifact changed during check")
        return {"passed": True, "task": manifest["task"], "partition": manifest["partition"],
                "count": len(manifest["records"]), "manifest_sha256": canonical_hash(manifest),
                "checks": [{"name": "identity_coverage_schema_geometry", "passed": True}],
                "payload_files": files, "quality_evaluated": False}
    except (ContractError, OSError, KeyError, TypeError, AttributeError) as exc:
        return {"passed": False, "checks": [{"name": "artifact_contract", "passed": False,
                                               "reason": str(exc)}],
                "payload_files": [], "quality_evaluated": False}


def score_artifact(manifest, artifact_path, annotations_path, *, questions_path=None,
                   offline_test=False):
    """Compute quality from on-disk labels, never from a reported-result table.

    Test scoring requires an explicit offline call. This API-level guard is not
    an OS sandbox: callers must keep hidden labels outside the worker's mounts
    and seal selections/trajectories before running the offline evaluator.
    """
    manifest = load_manifest(manifest)
    require(manifest["partition"] != "train", "training partition is not an evaluation partition")
    require(manifest["partition"] != "test" or offline_test,
            "test labels are offline-only; seal selection then pass offline_test=True")
    checks = check_artifact(manifest, artifact_path)
    if not checks["passed"]:
        return {"status": "rejected", "internal_checks": checks, "evaluator": None}
    try:
        payload, _ = validate(manifest, artifact_path)
        label_receipt = file_receipt(annotations_path)
        question_receipt = file_receipt(questions_path) if questions_path is not None else None
        evaluator = getattr(scorers, manifest["task"])(manifest, payload, annotations_path,
                                                     questions_path=questions_path,
                                                     artifact_path=artifact_path)
        after = check_artifact(manifest, artifact_path)
        require(after["passed"] and after["payload_files"] == checks["payload_files"],
                "artifact payload changed during scoring")
        require(file_receipt(annotations_path) == label_receipt, "annotations changed during scoring")
        evaluator["annotation_sha256"] = label_receipt["sha256"]
        if questions_path is not None:
            require(file_receipt(questions_path) == question_receipt, "questions changed during scoring")
            evaluator["questions_sha256"] = question_receipt["sha256"]
        return {"status": "scored", "task": manifest["task"], "partition": manifest["partition"],
                "internal_checks": checks, "evaluator": evaluator}
    except (ContractError, EvaluationError, OSError, KeyError, TypeError, ValueError) as exc:
        return {"status": "evaluation_error", "internal_checks": checks,
                "evaluator": {"error": str(exc)}}
