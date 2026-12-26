"""Export all local attempts with path and credential redaction."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import sys
import tempfile
from datetime import datetime, timezone


def file_hash(path):
    value=hashlib.sha256()
    with path.open("rb") as stream:
        while block:=stream.read(1<<20): value.update(block)
    return value.hexdigest()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",required=True,help="local run root retaining original evidence")
    parser.add_argument("--output",required=True,help="fresh public export directory")
    parser.add_argument("--include-public-evaluation-labels",action="store_true",
                        help="include only labels bound by public_evaluation_labels_manifest.json")
    parser.add_argument("--private-identifier",action="append",default=[],help="additional private owner/name to replace")
    args=parser.parse_args()
    root=Path(args.root).resolve(strict=True); output=Path(args.output).resolve()
    if output.exists(): raise ValueError("Retain prior exports; choose a fresh export directory")
    if output.is_relative_to(root): raise ValueError("Export must be outside the local run root")
    repo=Path(__file__).resolve().parents[2]
    paths={str(root):"${RUN_ROOT}",str(repo):"${REPO_ROOT}",
           str(root.parent/"project"):"${PROJECT_ROOT}",
           str(Path(sys.executable).resolve()):"${PYTHON_EXECUTABLE}",
           str(Path(sys.executable)):"${PYTHON_EXECUTABLE}",
           str(Path(sys.prefix)):"${PYTHON_ENV}",str(Path.home()):"${HOME}",
           str(Path(tempfile.gettempdir()).resolve()):"${TEMP_ROOT}"}
    replacements=sorted(paths.items(),key=lambda pair:len(pair[0]),reverse=True)
    changes={"machine_path_substitutions":0,"credential_redactions":0,"token_arrays_redacted":0}
    private_identifiers=sorted(set(args.private_identifier+[Path.home().name,socket.gethostname()]),key=len,reverse=True)
    public_labels={}
    if args.include_public_evaluation_labels:
        label_manifest=json.loads((root/"public_evaluation_labels_manifest.json").read_text())
        if label_manifest.get("public_dataset_labels_verified") is not True:
            raise ValueError("Public evaluation labels have not been verified against native sources")
        for row in label_manifest["files"]:
            rel=Path(row["path"])
            if len(rel.parts)<5 or rel.parts[:2]!=("samples","private") or rel.parts[2] not in {"cifar","coco","ade","vqa"} or rel.parts[3] not in {"validation","test"}:
                raise ValueError("Public label manifest includes an ineligible path")
            if not ((len(rel.parts)==5 and rel.name in {"annotations.json","questions.json"}) or
                    (rel.parts[2]=="ade" and rel.parts[4]=="masks" and rel.suffix in {".png",".npy"})):
                raise ValueError("Only official evaluation indexes and ADE masks may be exported")
            if not row.get("source") or row.get("verified_against_native_source") is not True:
                raise ValueError("Public label record lacks verified source provenance")
            path=(root/rel).resolve(strict=True)
            if not path.is_relative_to(root) or file_hash(path)!=row["sha256"]:
                raise ValueError("Public evaluation label digest changed")
            public_labels[rel.as_posix()]=row["sha256"]
        for row in label_manifest.get("public_question_files",[]):
            path=(root/row["path"]).resolve(strict=True)
            if not path.is_relative_to(root/"samples/data/vqa") or file_hash(path)!=row["sha256"]:
                raise ValueError("Verified public question file changed")
    key_pattern=re.compile(r"(?:api[_-]?key|authorization|password|client[_-]?secret|access[_-]?token|refresh[_-]?token)$",re.I)
    value_patterns=[re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"),re.compile(r"\bhf_[A-Za-z0-9]{20,}"),
                    re.compile(r"\bBearer\s+[A-Za-z0-9._~+/-]{20,}",re.I),
                    re.compile(r"(?i)(?:api[_-]?key|authorization|password|client[_-]?secret)\s*[=:]\s*['\"]?[A-Za-z0-9._~+/-]{20,}")]

    def secret(value):
        changes["credential_redactions"]+=1
        return "${REDACTED_SECRET_SHA256:"+hashlib.sha256(value.encode()).hexdigest()+"}"

    def redact_tokens(value):
        changes["token_arrays_redacted"]+=1
        encoded=json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()
        return {"redacted_for_anonymity":True,"count":len(value),
                "original_sha256":hashlib.sha256(encoded).hexdigest(),"sha256_encoding":"canonical_json"}

    def clean_text(value):
        for old,new in replacements:
            changes["machine_path_substitutions"]+=value.count(old)
            value=value.replace(old,new)
        for ident in private_identifiers:
            value,n=re.subn(re.escape(ident),lambda _:"${PRIVATE_IDENTIFIER}",value,flags=re.I)
            changes["machine_path_substitutions"]+=n
        value,n=re.subn(r'hostname=("[^"]*"|\'[^\']*\')','hostname="${HOSTNAME}"',value,flags=re.I)
        changes["machine_path_substitutions"]+=n
        # Other machine home/temp paths may occur in subprocess diagnostics.
        value,n=re.subn(r"/(?:Users|home)/[^/\s\"']+", "${OTHER_HOME}",value)
        changes["machine_path_substitutions"]+=n
        value,n=re.subn(r"/var/folders/[^\s\"']+", "${TEMP_PATH}",value)
        changes["machine_path_substitutions"]+=n
        for pattern in value_patterns:
            value=pattern.sub(lambda match:secret(match.group(0)),value)
        # Log strings can themselves contain serialized receipts, including escaped quotes.
        token_pattern=r'(?:\\?")(prompt_token_ids|generated_token_ids)(?:\\?")\s*:\s*(\[[0-9,\s]*\])'
        value=re.sub(token_pattern,lambda match:'"'+match.group(1)+'":'+json.dumps(redact_tokens(json.loads(match.group(2)))),value)
        return value

    def clean(value):
        if isinstance(value,dict):
            result={}
            for key,item in value.items():
                if key in {"prompt_token_ids","generated_token_ids"} and isinstance(item,list):
                    result[key]=redact_tokens(item)
                elif key=="raw_response_utf8" and isinstance(item,str):
                    try: result[key]=json.dumps(clean(json.loads(item)),ensure_ascii=False,separators=(",",":"))
                    except (json.JSONDecodeError,ValueError):
                        result[key]=clean_text(item)
                elif isinstance(item,str) and item and key_pattern.search(key): result[key]=secret(item)
                else: result[key]=clean(item)
            return result
        if isinstance(value,list): return [clean(item) for item in value]
        if isinstance(value,str): return clean_text(value)
        return value

    output.parent.mkdir(parents=True,exist_ok=True)
    temporary=Path(tempfile.mkdtemp(prefix="."+output.name+"-",dir=output.parent))
    records=[]; excluded=[]; excluded_directories=[]
    text_suffixes={".json",".jsonl",".log",".txt",".md",".py",".yaml",".yml",".csv",".xml",".out",".err"}
    try:
        for directory,dirs,files in os.walk(root,followlinks=False):
            directory=Path(directory)
            for name in list(dirs):
                path=directory/name
                if name in {"python_deps","local_llm_deps","__pycache__",".pytest_cache"} or path.is_symlink():
                    excluded_directories.append({"path":path.relative_to(root).as_posix(),
                                                 "reason":"dependency/cache tree or symbolic link; not traversed"})
                    dirs.remove(name)
            for name in sorted(files):
                path=directory/name; relative=path.relative_to(root); rel=relative.as_posix()
                if path.is_symlink():
                    excluded.append({"path":rel,"reason":"symbolic link not followed"});continue
                before=(path.stat().st_size,path.stat().st_mtime_ns)
                reason=None
                if relative.parts[:2]==("samples","private") and rel not in public_labels:
                    reason="private evaluator/training data remain local"
                elif path.suffix in {".sqlite",".sqlite3",".db"} or re.search(r"\.(?:sqlite|sqlite3|db)-(?:wal|shm)$",name):
                    reason="SQLite state remains local; JSON traces/receipts are exported"
                elif path.suffix in {".safetensors",".pth",".bin",".gz",".tar",".npz"} and not (
                        rel in {"resource_smoke/file_size_cap/bounded.bin",
                                "resource_smoke_v2/file_size_cap/bounded.bin"} and before[0] <= 4096):
                    reason="pretrained weights or full dataset archive remain local"
                elif path.suffix==".pt" and ("cifar" not in relative.parts or path.stat().st_size>5_000_000):
                    reason="non-CIFAR or large model checkpoint remains local"
                elif relative.parts[0]=="cache" and not (name.endswith(".source.json") or name=="model_source.json"
                        or name in {"tiny_cnn.pt","tiny_cnn.pt.training.json"}):
                    reason="download cache; source manifests and model hashes are exported"
                elif path.stat().st_size>20_000_000:
                    reason="file exceeds lightweight export limit"
                original_sha=file_hash(path)
                if before!=(path.stat().st_size,path.stat().st_mtime_ns):
                    raise RuntimeError("Source changed during export: "+rel)
                if reason:
                    excluded.append({"path":rel,"reason":reason,"original_sha256":original_sha,"bytes":before[0]})
                    continue
                destination=temporary/relative;destination.parent.mkdir(parents=True,exist_ok=True)
                count_before=dict(changes); transformation="byte-preserved"
                if path.suffix in text_suffixes:
                    raw=path.read_text(encoding="utf-8")
                    if path.suffix==".json":
                        try:
                            raw=json.dumps(clean(json.loads(raw)),indent=2,ensure_ascii=False,allow_nan=False)+"\n"
                            transformation="JSON serialization plus declared privacy substitutions"
                        except (json.JSONDecodeError,ValueError):
                            raw=clean_text(raw);transformation="incomplete JSON retained as text plus privacy substitutions"
                    elif path.suffix==".jsonl":
                        lines=[]
                        for line in raw.splitlines():
                            try: lines.append(json.dumps(clean(json.loads(line)),ensure_ascii=False,separators=(",",":")))
                            except (json.JSONDecodeError,ValueError): lines.append(clean_text(line))
                        raw="\n".join(lines)+"\n";transformation="JSONL serialization plus declared privacy substitutions"
                    else:
                        raw=clean_text(raw);transformation="text privacy substitutions"
                    destination.write_text(raw,encoding="utf-8")
                else:
                    shutil.copyfile(path,destination)
                if before!=(path.stat().st_size,path.stat().st_mtime_ns) or file_hash(path)!=original_sha:
                    raise RuntimeError("Source changed during export: "+rel)
                records.append({"path":rel,"original_sha256":original_sha,"export_sha256":file_hash(destination),
                                "original_bytes":before[0],"export_bytes":destination.stat().st_size,
                                "transformation":transformation,
                                **{key:changes[key]-count_before[key] for key in changes}})
        inventory=[]
        controller=root/"controller"
        if controller.exists():
            for attempt in sorted(controller.iterdir()):
                if attempt.is_dir():
                    for task in sorted(attempt.iterdir()):
                        if task.is_dir():
                            inventory.append({"path":task.relative_to(root).as_posix(),
                                              "included_regardless_of_success":True})
        manifest={"schema_version":1,"created_utc":datetime.now(timezone.utc).isoformat(),
                  "kind":"actual-run-evidence-export","run_origin":"local_export",
                  "local_originals_retained":True,"source_root":"${RUN_ROOT}",
                  "privacy_placeholders":sorted(set(paths.values())|{"${OTHER_HOME}","${TEMP_PATH}"}),
                  "token_privacy_policy":"prompt/generated token arrays removed even inside nested JSON; count and canonical SHA retained",
                  "public_evaluation_labels_included":bool(public_labels),
                  "credential_policy":"explicit secret-key fields and credential-shaped strings replaced with SHA-256 placeholders",
                  "failure_policy":"All discovered attempts retained; no success-based selection",
                  "controller_attempt_inventory":inventory,"files":records,"excluded_files":excluded,
                  "excluded_directories":excluded_directories,"totals":changes,
                  "export_program_sha256":file_hash(Path(__file__))}
        (temporary/"export_manifest.json").write_text(json.dumps(manifest,indent=2,allow_nan=False)+"\n")
        (temporary/"README.md").write_text(
            "# Visual model execution records\n\n"
            "This export records a local execution check on fixed samples. "
            "It separates direct inference from all controller attempts.\n\n"
            "Machine paths and credential-shaped values were replaced only in this public copy. "
            "Prompt and generated token-ID arrays were removed because they can reconstruct private paths; "
            "their counts and canonical hashes remain. Opted-in official validation/test labels stay in "
            "samples/private, which denotes worker access isolation, not confidentiality. Training data are excluded. "
            "`export_manifest.json` lists each original and exported SHA-256, every transformation, "
            "and all omitted large/cache/private files. Hash fields inside copied receipts continue "
            "to refer to the unchanged local originals; a redacted receipt is not byte-identical to "
            "the original signed-off input. Reconcile published file bytes using export_sha256. "
            "Original local files remain unchanged.\n")
        temporary.replace(output)
        print(json.dumps({"exported_files":len(records),"excluded_files":len(excluded),
                          "controller_attempts":len(inventory),"output":str(output)}))
    except BaseException:
        shutil.rmtree(temporary,ignore_errors=True)
        raise


if __name__=="__main__":main()
