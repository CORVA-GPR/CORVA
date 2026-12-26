"""Receipt reconciliation and deterministic recovery of interrupted attempts.

No function retries a remote request. A missing remote usage receipt is an
information boundary; only its original complete receipt can reconcile it.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import time
import socket
import sys
import subprocess
from pathlib import Path

from .usage import AuditIncomplete, json_bytes, sha256


def process_identity(pid):
    """Identify a process birth within a host/boot namespace, without host names."""
    if type(pid) is not int or pid<=0: raise ValueError("Invalid process PID")
    boot=Path("/proc/sys/kernel/random/boot_id")
    namespace=sha256({"host":socket.gethostname(),"boot":boot.read_text().strip() if boot.exists() else "darwin-ps-start"})
    stat=Path(f"/proc/{pid}/stat")
    if stat.exists():
        try: marker="proc-start-ticks:"+stat.read_text().rsplit(") ",1)[1].split()[19]
        except (OSError,IndexError): marker=None
    elif sys.platform == "darwin":
        from .darwin_process import birth_id
        marker = birth_id(pid)
    else:
        result=subprocess.run(["ps","-p",str(pid),"-o","lstart="],capture_output=True,text=True,timeout=5,check=False)
        marker="ps-start:"+result.stdout.strip() if result.returncode==0 and result.stdout.strip() else None
    return {"pid":pid,"start_identity":marker,"host_namespace":namespace}


def _operation_owner(writer,operation_id):
    rows=writer.db.execute("SELECT payload FROM recovery_events WHERE run_id=? AND operation_id=? AND kind='operation_owner'",
                          (writer.run_id,operation_id)).fetchall()
    if len(rows)!=1:
        raise AuditIncomplete("No unique durable operation-owner identity; original receipt required")
    owner=json.loads(rows[0][0])
    if not owner.get("start_identity"):
        raise AuditIncomplete("Original process start identity is unavailable")
    current=process_identity(owner["pid"])
    if current["host_namespace"]!=owner["host_namespace"]:
        raise AuditIncomplete("Cannot verify interruption from a different host namespace")
    if current["start_identity"]==owner["start_identity"]:
        raise AuditIncomplete("Original operation owner is still alive")
    return owner


def _docker_launch(writer,operation_id):
    name="corva-"+sha256(operation_id)[:20]
    path=writer.root/"tool-processes"/(name+".launch.json")
    try: launch=json.loads(path.read_text())
    except (OSError,ValueError) as exc:
        raise AuditIncomplete("Missing/corrupt bound Docker launch record") from exc
    owner=_operation_owner(writer,operation_id)
    if launch.get("operation_id")!=operation_id or launch.get("container_name")!=name:
        raise AuditIncomplete("Docker launch identity mismatch")
    if launch.get("controller_pid")!=owner["pid"]:
        raise AuditIncomplete("Docker launch does not bind the original operation owner")
    expected_image=writer.manifest.get("sandbox",{}).get("image")
    if expected_image and launch.get("runtime_image")!=expected_image:
        raise AuditIncomplete("Docker launch image differs from frozen configuration")
    return launch


def _docker_stopped(name):
    result=subprocess.run(["docker","inspect",name],capture_output=True,text=True,timeout=20,check=False)
    if result.returncode:
        # A daemon/permission failure is not evidence that a container is absent.
        if "no such object" in result.stderr.lower() or "no such container" in result.stderr.lower():
            return {"state":"absent","inspect_returncode":result.returncode}
        raise AuditIncomplete("Docker inspection failed; container termination is unknown")
    try: rows=json.loads(result.stdout); state=rows[0]["State"]
    except (ValueError,KeyError,IndexError,TypeError) as exc:
        raise AuditIncomplete("Malformed Docker inspection") from exc
    if state.get("Running") is not False or state.get("Restarting",False):
        raise AuditIncomplete("Interrupted Docker workload is still active")
    return {"state":"stopped","container_id":rows[0].get("Id"),"exit_code":state.get("ExitCode")}


def _supervised_launch_quiescent(writer,operation_id,owner):
    """Block manual settlement while a detached dispatcher could still run.

    Container absence is insufficient while a supervisor/client can create it
    later. This check never kills a PID; it requires the exact recorded owners
    to be gone before any manual Docker cleanup or interruption settlement.
    Legacy operations without a supervised request retain their old boundary.
    """
    from .supervisor import durable_paths
    directories=[writer.root/name for name in ("tool-processes","checker-processes","model-processes")]
    matches=[durable_paths(path,operation_id) for path in directories
             if any(durable_paths(path,operation_id)[kind].exists() for kind in ("request","launch"))]
    if not matches:
        return None
    if len(matches)!=1:
        raise AuditIncomplete("Ambiguous supervised launch; manual interruption cannot attest termination")
    paths=matches[0]
    try:
        request=json.loads(paths["request"].read_text())
        launch=json.loads(paths["launch"].read_text())
    except (OSError,ValueError) as exc:
        raise AuditIncomplete("Incomplete supervised launch; original dispatcher may still start") from exc
    operation=writer.operation(operation_id)
    fields=("argv","argv_hash","cwd","environment_sha256","limits","requested_deadline_epoch","recovery")
    invocation={key:request.get(key) for key in fields}
    if (request.get("operation_id")!=operation_id or launch.get("operation_id")!=operation_id or
            request.get("request_hash")!=operation["request_hash"] or
            launch.get("request_hash")!=operation["request_hash"] or
            request.get("controller_identity")!=owner or launch.get("controller_identity")!=owner or
            request.get("invocation_hash")!=sha256(invocation) or
            launch.get("invocation_hash")!=request.get("invocation_hash") or
            request.get("argv_hash")!=sha256(request.get("argv")) or
            launch.get("request_record_hash")!=sha256(request)):
        raise AuditIncomplete("Supervised launch identity differs; manual interruption cannot attest termination")
    def require_dead(identity,label):
        if (not isinstance(identity,dict) or set(identity)!={"pid","start_identity","host_namespace"} or
                type(identity.get("pid")) is not int or identity["pid"]<=0 or
                not isinstance(identity.get("start_identity"),str) or not identity["start_identity"]):
            raise AuditIncomplete("Missing bound "+label+" birth identity")
        current=process_identity(identity["pid"])
        if current["host_namespace"]!=identity["host_namespace"]:
            raise AuditIncomplete("Cannot verify bound "+label+" from another host namespace")
        if current["start_identity"] is not None:
            if current["start_identity"]!=identity["start_identity"]:
                raise AuditIncomplete("Bound "+label+" birth identity changed; termination is unverified")
            raise AuditIncomplete("Bound "+label+" is still alive; wait for its original result")
        try: os.kill(identity["pid"],0)
        except ProcessLookupError: return identity
        except PermissionError as exc:
            raise AuditIncomplete("Cannot verify bound "+label+" termination") from exc
        raise AuditIncomplete("Bound "+label+" may still be alive without a readable birth identity")
    supervisor=require_dead(launch.get("supervisor_identity"),"supervisor")
    child=None
    if launch.get("state")=="child_gated":
        child=require_dead(launch.get("child_identity"),"child")
        group=launch.get("process_group")
        if type(group) is not int or group!=child["pid"]:
            raise AuditIncomplete("Bound child process group differs")
        try: os.killpg(group,0)
        except ProcessLookupError: pass
        except PermissionError as exc:
            raise AuditIncomplete("Cannot verify bound child group termination") from exc
        else: raise AuditIncomplete("Bound child process group is still alive")
    elif launch.get("state")!="supervisor_ready" or launch.get("child_identity") is not None or launch.get("process_group") is not None:
        raise AuditIncomplete("Unknown supervised dispatch state")
    return {"request_record_hash":sha256(request),"launch_hash":sha256(launch),
            "supervisor_identity":supervisor,"child_identity":child,"state":"recorded_processes_gone"}


def cleanup_interrupted_tool(writer,operation_id,*,reason):
    """Stop only a request-bound Docker container and verify termination."""
    operation=writer.operation(operation_id)
    if operation is None: raise ValueError("No reserved operation")
    if "messages" in operation["request"]:
        raise AuditIncomplete("Remote generation requires its original usage receipt")
    if operation["state"]=="complete": return operation["receipt"]
    if operation["request"].get("tool")!="run_python":
        raise AuditIncomplete("Automatic cleanup requires a request-bound Docker tool")
    owner=_operation_owner(writer,operation_id)
    _supervised_launch_quiescent(writer,operation_id,owner)
    request=operation["request"]
    if request.get("tool")=="run_python":
        launch=_docker_launch(writer,operation_id)
        result=subprocess.run(["docker","rm","-f",launch["container_name"]],capture_output=True,text=True,timeout=30,check=False)
        stopped=_docker_stopped(launch["container_name"])
        with writer.db:
            writer.db.execute("INSERT INTO recovery_events(run_id,operation_id,kind,payload,created_ns) VALUES(?,?,?,?,?)",
                (writer.run_id,operation_id,"bound_container_cleanup",json_bytes({"launch":launch,"rm_returncode":result.returncode,"inspection":stopped}).decode(),time.time_ns()))
    return settle_local_interruption(writer,operation_id,process_ids=[owner["pid"]],reason=reason)


def resume_plan(writer):
    """Describe durable state; this function never invokes an external effect."""
    writer.recover_spooled_receipts()
    settled={row["round"] for row in writer.records()}
    pending=[]
    rounds=set()
    prefix=writer.run_id+":"
    for operation_id,state in writer.db.execute("SELECT id,state FROM operations WHERE run_id=? ORDER BY rowid",(writer.run_id,)):
        if state!="complete": pending.append(writer.operation(operation_id))
        suffix=operation_id[len(prefix):] if operation_id.startswith(prefix) else ""
        index=suffix.split(":",1)[0]
        if index.isdigit(): rounds.add(int(index))
    rounds.update(row[0] for row in writer.db.execute("SELECT round FROM checkpoints WHERE run_id=?",(writer.run_id,)))
    dispatches=[d for d in writer.ledger()["dispatches"] if int(d["attempt_id"].removeprefix(prefix).split(":",1)[0]) not in settled]
    return {"run_id":writer.run_id,"pending_operations":pending,
            "unsettled_rounds":sorted(rounds-settled),"unsettled_dispatches":dispatches,
            "can_resume_without_reconciliation":not pending,
            "spent":writer.spent,"balance":writer.balance}


def verified_supervised_receipt(writer,operation_id,directory):
    """Read a completed bound supervisor result; never invoke or terminate it."""
    from .supervisor import durable_paths,read_durable_result,DurableExecutionIncomplete
    operation=writer.operation(operation_id)
    if operation is None: raise ValueError("No durable operation")
    paths=durable_paths(directory,operation_id)
    try:
        request=json.loads(paths["request"].read_text())
        launch=json.loads(paths["launch"].read_text())
        result=read_durable_result(directory,operation_id,request_hash=operation["request_hash"])
    except (OSError,ValueError,DurableExecutionIncomplete) as exc:
        raise AuditIncomplete("Original supervised receipt is unavailable or invalid: "+str(exc)) from exc
    owners=writer.db.execute("SELECT payload FROM recovery_events WHERE run_id=? AND operation_id=? AND kind='operation_owner'",
                            (writer.run_id,operation_id)).fetchall()
    if len(owners)!=1 or request.get("controller_identity")!=json.loads(owners[0][0]):
        raise AuditIncomplete("Supervised invocation differs from the bound original owner")
    invocation={key:request.get(key) for key in ("argv","argv_hash","cwd","environment_sha256","limits","requested_deadline_epoch","recovery")}
    if request.get("invocation_hash")!=sha256(invocation) or request.get("argv_hash")!=sha256(request.get("argv")):
        raise AuditIncomplete("Supervised invocation content hash differs")
    for key in ("argv_hash","limits","deadline_epoch","deadline_monotonic","recovery"):
        if launch.get(key)!=request.get(key):
            raise AuditIncomplete("Supervised launch differs from its immutable request")
    if result.get("durable_supervisor") is not True:
        raise AuditIncomplete("No original durable supervisor result")
    if (result.get("status")=="supervisor_failed" or result.get("execution_outcome_unknown") or
            result.get("supervision_incomplete") or result.get("cleanup_verified") is False):
        raise AuditIncomplete("Supervisor outcome is unknown; no usage is inferred")
    if type(result.get("executed")) is not bool or not isinstance(result.get("status"),str):
        raise AuditIncomplete("Incomplete supervised execution result")
    for key in ("argv","cwd","limits"):
        if result.get(key)!=request.get(key):
            raise AuditIncomplete("Supervised result differs from original invocation")
    if result["executed"] and (launch.get("state")!="child_gated" or not launch.get("child_identity") or
                               launch.get("process_group")!=launch["child_identity"].get("pid")):
        raise AuditIncomplete("Executed child lacks its original gated identity")
    return operation,request,result


def _supervised_output(writer,metadata,result):
    name=metadata.get("output_file")
    if not isinstance(name,str) or not Path(name).is_absolute():
        raise AuditIncomplete("Supervised output requires its original absolute path")
    path=Path(name)
    if path.is_symlink() or not path.resolve().is_relative_to(writer.root):
        raise AuditIncomplete("Supervised output is outside the original Writer store")
    if result.get("output_binding_error") or result.get("output_file_binding_error"):
        raise AuditIncomplete("Supervised output binding failed")
    try: raw=path.read_bytes()
    except OSError as exc: raise AuditIncomplete("Original supervised output is unavailable") from exc
    if result.get("output_file")!=name or result.get("output_file_exists") is not True or result.get("output_file_bytes")!=len(raw) or result.get("output_file_sha256")!=hashlib.sha256(raw).hexdigest():
        raise AuditIncomplete("Original supervised output changed or has no captured hash")
    try: return json.loads(raw)
    except ValueError as exc: raise AuditIncomplete("Original supervised output is not complete JSON") from exc


def recover_supervised_operations(writer):
    """Reconcile completed original local processes without reissuing effects.

    Unknown outcomes are reported and left pending. Local model usage comes
    only from its original complete output, never from elapsed time or limits.
    """
    recovered=[];pending=[]
    operations=list(writer.db.execute("SELECT id FROM operations WHERE run_id=? AND state IN ('pending','unknown') ORDER BY rowid",(writer.run_id,)))
    for (operation_id,) in operations:
        stem=sha256(operation_id)
        directories=[writer.root/name for name in ("model-processes","tool-processes","checker-processes")
                     if (writer.root/name/(stem+".request.json")).is_file()]
        if not directories: continue
        try:
            if len(directories)!=1: raise AuditIncomplete("Ambiguous supervised operation records")
            operation,request,process=verified_supervised_receipt(writer,operation_id,directories[0])
            metadata=request.get("recovery")
            if not isinstance(metadata,dict): raise AuditIncomplete("Supervised adapter metadata is unavailable")
            kind=metadata.get("kind")
            if kind=="local_generation":
                if "messages" not in operation["request"]: raise AuditIncomplete("Local generation bound to a non-generation request")
                output=_supervised_output(writer,metadata,process)
                argv=request["argv"]
                if argv.count("--request")!=1: raise AuditIncomplete("Original local generation input path is unavailable")
                input_path=Path(argv[argv.index("--request")+1])
                if input_path.is_symlink() or not input_path.resolve().is_relative_to(writer.root):
                    raise AuditIncomplete("Local generation input is outside the original Writer store")
                original=json.loads(input_path.read_bytes())
                if (output.get("request_sha256")!=sha256(original) or original.get("request_id")!=operation_id or
                        original.get("role")!=operation["role"] or original.get("messages")!=operation["request"].get("messages") or
                        original.get("max_output_tokens")!=operation["request"].get("limit")):
                    raise AuditIncomplete("Local generation output differs from its original request")
                receipt=dict(output["receipt"],output_text=output["text"])
                receipt["process_receipt"]=process
            elif kind in ("checker","tool_result"):
                if "messages" in operation["request"]: raise AuditIncomplete("Tool adapter bound to a generation request")
                failure=None
                if kind=="checker":
                    if process["status"]=="completed" and process.get("returncode")==0:
                        result=_supervised_output(writer,metadata,process)
                        if not isinstance(result,dict): raise AuditIncomplete("Original checker output must be an object")
                        result=dict(result,checker_process_receipt=process)
                    else:
                        failure="Checker terminated: "+process["status"]
                        result={"error_type":"BudgetExhausted","error":failure,"checker_process_receipt":process}
                else:
                    if operation["request"].get("tool")!="run_python": raise AuditIncomplete("Program adapter bound to a different tool")
                    extra=metadata.get("result_metadata",{})
                    if not isinstance(extra,dict) or any(key in process and process[key]!=value for key,value in extra.items()):
                        raise AuditIncomplete("Program metadata would overwrite its original process result")
                    result=dict(process,**extra)
                    if process["status"]!="completed":
                        result["reason"]="timeout" if "wall" in process["status"] else process["status"]
                receipt={"request_id":operation_id,"role":operation["role"],"request_hash":operation["request_hash"],
                         "cost":[1,0],"result":result,"failure":failure,
                         "failure_type":"BudgetExhausted" if failure else None,
                         "elapsed_seconds":process.get("elapsed_seconds",0)}
            else: raise AuditIncomplete("Unknown supervised recovery adapter")
            envelope={"run_id":writer.run_id,"operation_id":operation_id,"ledger_request_hash":operation["request_hash"],
                      "receipt":receipt,"receipt_hash":sha256(receipt),
                      "evidence":{"kind":"original durable supervised result","process_receipt_sha256":sha256(process)}}
            reconcile_operation(writer,envelope)
            recovered.append(operation_id)
        except (AuditIncomplete,ValueError,KeyError,IndexError,TypeError,OSError) as exc:
            pending.append({"operation_id":operation_id,"reason":str(exc)})
    return {"recovered":recovered,"pending":pending}


def _generation_receipt(operation, receipt, manifest):
    """Verify the original provider body, raw response and exposed usage."""
    request=operation["request"]
    body=receipt.get("request_body")
    if not isinstance(body,dict) or body.get("messages")!=request.get("messages"):
        raise ValueError("Provider receipt does not match durable messages")
    if body.get("max_completion_tokens")!=request.get("limit"):
        raise ValueError("Provider receipt differs from generation allocation")
    if receipt.get("request_hash")!=sha256(body):
        raise ValueError("Provider request body hash mismatch")
    provider=manifest.get("provider",{})
    local=receipt.get("provider")=="local-mlx"
    if local != (provider.get("kind")=="mlx_local"):
        raise ValueError("Receipt provider differs from frozen provider kind")
    for name,default in (("model",None),("temperature",0.0 if local else 0.2),("top_p",1.0 if local else 0.95)):
        expected=provider.get(name,default)
        if expected is not None and body.get(name)!=expected:
            raise ValueError("Provider receipt differs from frozen decoding/model")
    if (local or "seed" in provider) and body.get("seed")!=provider.get("seed",0):
        raise ValueError("Provider seed differs from frozen request")
    if local:
        expected_stop=provider.get("stop_after_json",False)
        actual_stop=body.get("stop_after_json",False)
        if type(expected_stop) is not bool or type(actual_stop) is not bool or actual_stop!=expected_stop:
            raise ValueError("Local stopping configuration differs from frozen request")
        stopping_rule="whole_emitted_text_is_single_json_object_or_array" if actual_stop else "native_eos_or_length"
        if ("stopping_rule" in body or actual_stop) and body.get("stopping_rule")!=stopping_rule:
            raise ValueError("Local stopping rule differs from declared configuration")
    raw=receipt.get("raw_response_utf8")
    if not isinstance(raw,str) or hashlib.sha256(raw.encode()).hexdigest()!=receipt.get("response_hash"):
        raise ValueError("Original provider response/hash required")
    payload=json.loads(raw)
    usage=payload.get("usage",{})
    if any(type(usage.get(k)) is not int or usage[k]<0 for k in ("prompt_tokens","completion_tokens")):
        raise ValueError("Original provider usage is incomplete")
    if local:
        _local_generation_receipt(receipt,payload,provider)
    elif receipt.get("provider_response_id")!=payload.get("id") or not payload.get("id"):
        raise ValueError("Provider response identity mismatch")
    if receipt.get("usage")!=usage or receipt.get("input_tokens")!=usage["prompt_tokens"] or receipt.get("output_tokens")!=usage["completion_tokens"]:
        raise ValueError("Usage receipt differs from raw provider response")
    if receipt.get("cost")!=[0,usage["completion_tokens"]]:
        raise ValueError("Generation debit differs from provider usage")
    if local: content=payload.get("text")
    else:
        try: content=payload["choices"][0]["message"].get("content")
        except (KeyError,IndexError,TypeError): content=None
    expected=content if isinstance(content,str) else ""
    if receipt.get("output_text")!=expected:
        raise ValueError("Replay output differs from raw provider response")
    if usage["completion_tokens"]>request["limit"] and not receipt.get("protocol_error"):
        raise ValueError("Provider allocation overrun must remain a protocol error")


def _local_generation_receipt(receipt,payload,provider):
    """Check the original local model output against exact emitted token IDs."""
    for name in ("prompt_token_ids","generated_token_ids"):
        values=receipt.get(name)
        if not isinstance(values,list) or any(type(v) is not int or v<0 for v in values):
            raise ValueError("Local receipt needs original integer token IDs")
    prompt,generated=receipt["prompt_token_ids"],receipt["generated_token_ids"]
    expected={"prompt_tokens":len(prompt),"completion_tokens":len(generated),"total_tokens":len(prompt)+len(generated)}
    if payload.get("usage")!=expected or payload.get("generated_token_ids")!=generated:
        raise ValueError("Local token IDs and raw usage differ")
    if not isinstance(payload.get("text"),str) or payload.get("finish_reason")!=receipt.get("finish_reason"):
        raise ValueError("Local raw output/finish reason differs")
    body=receipt["request_body"]
    decoding_keys=["temperature","top_p","seed","max_completion_tokens"]
    decoding_keys.extend(k for k in ("stop_after_json","stopping_rule") if k in body)
    if receipt.get("decoding")!={k:body[k] for k in decoding_keys}:
        raise ValueError("Local decoding receipt differs from original request")
    if receipt.get("finish_reason")=="structured_json":
        if body.get("stop_after_json") is not True or receipt.get("output_postprocessing")!="none":
            raise ValueError("Structured stopping must retain the unmodified emitted text")
        try:
            parsed=json.loads(payload["text"],parse_constant=lambda _: (_ for _ in ()).throw(ValueError("Nonfinite JSON")))
        except ValueError as exc:
            raise ValueError("Structured stopping receipt is not one complete JSON message") from exc
        if not isinstance(parsed,(dict,list)):
            raise ValueError("Structured stopping receipt must be a JSON object or array")
    if receipt.get("execution_backend") != "mlx" or receipt.get("run_origin") != "local_generation":
        raise ValueError("Local generation receipt must identify the MLX backend and run origin")
    files=receipt.get("model_files")
    if not isinstance(files,list) or not files:
        raise ValueError("Local receipt lacks model-file hashes")
    seen=set()
    for row in files:
        if not isinstance(row,dict) or set(row)!={"file","bytes","sha256"}:
            raise ValueError("Invalid local model-file receipt")
        name=row["file"]
        if not isinstance(name,str) or not name or Path(name).name!=name or name in seen:
            raise ValueError("Invalid/duplicate local model file")
        seen.add(name)
        if type(row["bytes"]) is not int or row["bytes"]<0 or not isinstance(row["sha256"],str) or len(row["sha256"])!=64:
            raise ValueError("Invalid local model size/hash")
        try: int(row["sha256"],16)
        except ValueError as exc: raise ValueError("Invalid local model hash") from exc
    frozen=provider.get("model_files")
    snapshot=provider.get("model_snapshot_hash")
    if frozen is None and snapshot is None:
        raise ValueError("Local reconciliation requires a frozen model snapshot")
    if frozen is not None and sorted(files,key=lambda r:r["file"])!=sorted(frozen,key=lambda r:r["file"]):
        raise ValueError("Local model-file hashes differ from frozen configuration")
    if snapshot is not None and (sha256(files)!=snapshot or receipt.get("model_snapshot_hash")!=snapshot):
        raise ValueError("Local model snapshot differs from frozen configuration")


def reconcile_operation(writer, envelope):
    """Import an original receipt with immutable request/content identity checks.

    Envelope keys: run_id, operation_id, ledger_request_hash, receipt,
    receipt_hash, evidence. Evidence is a nonempty provenance description (for
    example the provider export ID/path hash), retained in the recovery audit.
    Hash consistency does not independently authenticate a provider export.
    """
    required={"run_id","operation_id","ledger_request_hash","receipt","receipt_hash","evidence"}
    if not isinstance(envelope,dict) or set(envelope)!=required:
        raise ValueError("Reconciliation envelope has missing/unknown keys")
    if envelope["run_id"]!=writer.run_id:
        raise ValueError("Reconciliation belongs to a different run")
    operation=writer.operation(envelope["operation_id"])
    if operation is None or operation["request_hash"]!=envelope["ledger_request_hash"]:
        raise ValueError("Reconciliation durable request hash mismatch")
    receipt=envelope["receipt"]
    if not isinstance(envelope["evidence"],dict) or not envelope["evidence"]:
        raise ValueError("Reconciliation needs original evidence provenance")
    if sha256(receipt)!=envelope["receipt_hash"]:
        raise ValueError("Reconciliation receipt content hash mismatch")
    if receipt.get("request_id")!=operation["operation_id"] or receipt.get("role")!=operation["role"]:
        raise ValueError("Reconciliation request identity/role mismatch")
    if "messages" in operation["request"]:
        _generation_receipt(operation,receipt,writer.manifest)
    else:
        if receipt.get("request_hash")!=operation["request_hash"] or receipt.get("cost")!=[1,0] or "result" not in receipt:
            raise ValueError("Original local tool request/result receipt required")
    # Audit the immutable supplied envelope before applying its debit. Repeating
    # this import is harmless and is recognized by payload identity.
    encoded=json_bytes(envelope).decode()
    with writer.db:
        exists=writer.db.execute("SELECT 1 FROM recovery_events WHERE run_id=? AND operation_id=? AND kind='receipt_reconciliation' AND payload=?",
                                 (writer.run_id,operation["operation_id"],encoded)).fetchone()
        if not exists:
            writer.db.execute("INSERT INTO recovery_events(run_id,operation_id,kind,payload,created_ns) VALUES(?,?,?,?,?)",
                (writer.run_id,operation["operation_id"],"receipt_reconciliation",encoded,time.time_ns()))
    writer.finish_operation(operation["operation_id"],receipt)
    return writer.operation(operation["operation_id"])


def settle_local_interruption(writer, operation_id, *, process_ids, reason):
    """Charge one reserved local tool attempt after its processes are dead.

    This is an interruption outcome, not a reconstructed tool result. Unknown
    effects remain unknown; callers must interrupt the stage or independently
    restore/check an explicitly declared snapshot before continuing. Remote
    generations are never eligible for this known-one-tool-call settlement.
    """
    operation=writer.operation(operation_id)
    if operation is None: raise ValueError("No reserved local operation")
    if "messages" in operation["request"]:
        raise AuditIncomplete("Remote generation requires its original usage receipt")
    if operation["state"]=="complete": return operation["receipt"]
    if operation["state"] not in ("pending","unknown"):
        raise AuditIncomplete("An overrun cannot be replaced by an interruption")
    if not isinstance(process_ids,list) or not process_ids or not isinstance(reason,str) or not reason.strip():
        raise ValueError("Interrupted operation needs dead-process evidence and reason")
    owner=_operation_owner(writer,operation_id)
    if owner["pid"] not in process_ids:
        raise AuditIncomplete("Supplied process IDs omit the bound original owner")
    supervision=_supervised_launch_quiescent(writer,operation_id,owner)
    docker_evidence=None
    if operation["request"].get("tool")=="run_python":
        launch=_docker_launch(writer,operation_id)
        docker_evidence={"launch":launch,"inspection":_docker_stopped(launch["container_name"])}
    for pid in process_ids:
        if type(pid) is not int or pid<=0 or pid==os.getpid():
            raise ValueError("Invalid interrupted process identity")
        try: os.kill(pid,0)
        except ProcessLookupError: pass
        except PermissionError as exc: raise AuditIncomplete("Cannot verify process termination") from exc
        else: raise AuditIncomplete("Interrupted tool process is still alive")
    receipt={"request_id":operation_id,"role":operation["role"],"request_hash":operation["request_hash"],
             "cost":[1,0],"result":{"interrupted":True,"effects":"unknown","reason":reason},
             "interruption_evidence":{"dead_process_ids":process_ids,"original_owner":owner,
                                      "docker":docker_evidence,"supervision":supervision,"observed_ns":time.time_ns()},
             "recovery_kind":"known_local_attempt_interrupted"}
    writer.finish_operation(operation_id,receipt)
    return receipt


def settle_interrupted_dispatch(writer, round_index, episode, *, stage_start, reason):
    """Settle a reserved worker attempt from reconciled costs without admission."""
    writer.assert_reconciled()
    if type(round_index) is not int or not isinstance(stage_start,list) or len(stage_start)!=2:
        raise ValueError("Invalid interrupted stage identity/baseline")
    if any(type(v) is not int or v<0 or v>spent for v,spent in zip(stage_start,writer.spent)):
        raise ValueError("Invalid pre-dispatch usage baseline")
    attempt=f"{writer.run_id}:{round_index}:execute"
    row=writer.db.execute("SELECT payload FROM dispatches WHERE id=? AND run_id=?",(attempt,writer.run_id)).fetchone()
    if row is None: raise ValueError("No durable dispatch to settle")
    dispatch=json.loads(row[0]); candidate=dispatch["candidate"]
    prior=next((r for r in writer.records() if r["round"]==round_index),None)
    if prior is not None:
        if prior.get("attempt_id")!=attempt or prior.get("execution",{}).get("status")!="interrupted":
            raise ValueError("Round already settled with a different outcome")
        return prior
    result=copy.deepcopy(episode)
    if result.get("round")!=round_index:
        raise ValueError("Interrupted episode round mismatch")
    execution={"status":"interrupted","reason":reason,"artifact":None,"outcome_ok":False,
               "delivery_gain":0,"measured_quality_delta":None,"selection_utility":0,
               "cost":[v-b for v,b in zip(writer.spent,stage_start)],"permission_violation":False,
               "contract_violation":False,"realized_code_hashes":[],"source_refs":[]}
    if any(v>a for v,a in zip(execution["cost"],dispatch["allowance"])):
        raise AuditIncomplete("Interrupted attempt exceeded its reserved allowance")
    receipts=[]
    prefix=f"{writer.run_id}:{round_index}:"
    for op_id,receipt in writer.db.execute("SELECT id,receipt FROM operations WHERE run_id=? AND state='complete' ORDER BY rowid",(writer.run_id,)):
        if op_id.startswith(prefix): receipts.append({"operation_id":op_id,"receipt":json.loads(receipt)})
    source={"attempt_id":attempt,"dispatch":dispatch,"receipts":receipts,
            "reason":reason,"known_cost":execution["cost"],"effects":"not_assumed_rolled_back"}
    sid=attempt+":interruption-settlement"
    result.setdefault("sources",{})[sid]={"payload":source,"sha256":sha256(source),"partition":"validation"}
    execution["source_refs"]=[{"source_id":sid,"sha256":sha256(source),"pointer":""}]
    result.update(attempt_id=attempt,key=candidate["_key"],revision=candidate["_revision"],execution=execution,
                  checks={"CurrentExecution":False,"PathOK":None,"SubmitOK":None,"OutOK":False},artifact_hashes=[],promoted_profile_ids=[])
    result["usage_receipts"]=[r["operation_id"] for r in receipts]
    # Root builds role views before this helper fills the final interrupted
    # outcome. Keep Action retrieval consistent with the settled episode.
    if "action" in result.get("views",{}):
        result["views"]["action"].update(execution=copy.deepcopy(execution),checks=copy.deepcopy(result["checks"]))
    writer.settle(result)
    return result
