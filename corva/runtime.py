"""Evidence -> Action -> deterministic Budget -> checked execution loop."""
from __future__ import annotations

import copy
import hashlib
import json
import sys
import time
from pathlib import Path

from . import IMPLEMENTATION
from .agents import validate_evidence, validate_candidates
from .budget import budget_agent, execution_identity
from .contracts import ValidationError, evaluate_predicate, source_digest, parse_response as _json_response
from .executor import Meter, ReActExecutor, WORKER_PROMPT, contained
from .prompts import EVIDENCE_PROMPT, ACTION_PROMPT, EVIDENCE_SCHEMA, CANDIDATE_SCHEMA
from .retrieval import COMPATIBILITY_KEYS, bank_records, initial_profiles, online_settings, online_context
from .tasks import check_artifact, score_artifact, load_manifest
from .usage import AuditIncomplete, BudgetExhausted, json_bytes, sha256
from .writer import Writer
from .submission import model_files
from .files import file_digest
from .resources import DeadlineLedger, ResourceLimits, atomic_json
from .supervisor import run_durable_limited,DurableExecutionIncomplete
from .recovery import settle_interrupted_dispatch,recover_supervised_operations
from .variants import (variant_spec, role_prompt, raw_evidence, make_joint_request,
    validate_joint_response, make_selection_request, select_variant)


def workspace_snapshot(workspace):
    result={}
    for path in sorted(Path(workspace).rglob("*")):
        if path.is_file() and not path.is_symlink():
            relative=str(path.relative_to(workspace))
            # File identity is retained for all artifacts, not only predictions.
            result[relative]={"sha256":file_digest(path),
                              "mtime_ns":path.stat().st_mtime_ns,"size":path.stat().st_size}
    return result


# These descriptions travel with the worker request, including on the first
# stage when there is no previous export from which to infer a file format.
EXPORT_FORMAT = {
    "cifar": "JSON list of {split, index, label}. Copy every (split, index) once. Integer label 0..99.",
    "coco": ('JSON object {"frame":"original_xywh","images":[{"image_id":int,"height":int,"width":int}],'
             '"detections":[{"image_id":int,"category_id":int,"bbox":[x,y,w,h],"score":float}]}. '
             'Include every image once, even with no detections. Invert preprocessing into original pixels, '
             'using in-bounds xywh, positive extents, declared category IDs and scores in [0,1]. '
             'For a known pure resize, attach resize_trace to each detection with input_size_wh, '
             'output_size_wh, scale_xy and encoded_box_xywh from the recorded forward pass. '
             'Do not fabricate a trace or use this schema for padding/cropping.'),
    "ade": "JSON list of {id, mask}. One distinct relative PNG or .npy path per image. "
           "Each mask is an integer H x W array at original resolution, with class IDs 1..150.",
    "vqa": "JSON list of {question_id, image_id, answer}. Include each question once, sorted by ascending "
           "question_id, with its original image_id and a nonempty string answer.",
}


class VisualObserver:
    def __init__(self, config, workspace):
        self.config=config
        self.workspace=Path(workspace).resolve()
        self.task_manifest=load_manifest(config["task_manifest"])
        if self.task_manifest["partition"] not in ("validation","val"):
            raise ValueError("Online runtime only accepts an explicit validation manifest")
        self.artifact=config.get("artifact","predictions.json")
        contained(self.workspace,self.artifact)
        self.annotations=Path(config["validation_annotations"]).resolve()
        from .cli import verify_validation_inputs
        verify_validation_inputs(dict(config, workspace=str(self.workspace)), self.task_manifest)
        self.questions=config.get("validation_questions")
        # Questions are public metadata. Labels remain host-evaluator-only.

    def evaluate(self):
        path=contained(self.workspace,self.artifact)
        return score_artifact(self.task_manifest,path,self.annotations,questions_path=self.questions)

    def observe(self):
        path=contained(self.workspace,self.artifact)
        checks=check_artifact(self.task_manifest,path)
        score=None
        evaluation=None
        if checks["passed"]:
            evaluation=self.evaluate()
            if evaluation.get("status")=="scored":
                score=evaluation["evaluator"].get("unrounded_value",evaluation["evaluator"]["value"])
        bundle_ready=True
        if self.config.get("require_model_bundle",False):
            try: model_files(self.workspace,self.artifact)
            except (ValueError,OSError,TypeError,KeyError): bundle_ready=False
        state={"data_ready":self.annotations.is_file(),"artifact_exists":path.is_file(),
               "prediction_valid":checks["passed"],"model_bundle_ready":bundle_ready,
               "artifact_valid":checks["passed"] and bundle_ready,"validation_score":score}
        if "delivery_diagnostic" in self.config.get("manifest", {}).get("fields", {}):
            failed = [entry.get("reason",entry.get("name")) for entry in checks.get("checks", [])
                      if entry.get("passed") is False]
            if not path.is_file():
                failed = ["No prediction artifact"]
            if not bundle_ready:
                failed.append("Missing or invalid model bundle")
            state["delivery_diagnostic"] = failed
        if self.config.get("extra_observations"):
            for name,spec in self.config["extra_observations"].items():
                if name in state:
                    raise ValidationError("Workspace metadata cannot replace evaluator field: " + name)
                # Explicit allowlist only, no filesystem or environment discovery.
                file=contained(self.workspace,spec["path"])
                payload=json.loads(file.read_text()) if file.is_file() else None
                for part in spec.get("pointer","").strip("/").split("/") if spec.get("pointer") else []:
                    part=part.replace("~1","/").replace("~0","~")
                    payload=payload[int(part)] if isinstance(payload,list) else payload[part]
                state[name]=payload
        snapshot=workspace_snapshot(self.workspace)
        return {"state":state,"checks":checks,"evaluation":evaluation,
                "workspace_hash":sha256(snapshot),"snapshot":snapshot}


def _sources(observation,source_id):
    # Fixed observation interface, not a post-hoc truncation: full checker/scorer
    # outputs remain in the immutable metered operation record. A digest
    # alone cannot tell Evidence which identity, shape or frame check failed.
    checks = observation["checks"]
    events = [{k: row[k] for k in ("name", "passed", "reason") if k in row}
              for row in checks.get("checks", [])]
    if not observation["state"].get("artifact_exists", True):
        events = [{"name":"artifact_exists", "passed":False, "reason":"No prediction artifact"}]
    evaluation = observation["evaluation"]
    payload={"fields":observation["state"], "checker_events":events,
             "evaluation_status":evaluation.get("status") if evaluation else None,
             "checker_result_hash":sha256(checks), "validation_result_hash":sha256(evaluation)}
    return {source_id:{"payload":payload,"sha256":source_digest(payload),"partition":"validation"}}


def _receipt_ids(writer, round_index):
    prefix=f"{writer.run_id}:{round_index}:"
    return [row[0] for row in writer.db.execute("SELECT id FROM operations WHERE run_id=? ORDER BY rowid",(writer.run_id,)) if row[0].startswith(prefix)]


class Controller:
    def __init__(self, config, provider, tools, observer=None):
        from .cli import run_sweep
        self.sweep = run_sweep(config)
        self.lookup, self.lookup_index, self.lookup_limit = online_settings(config)
        self.config=copy.deepcopy(config)
        self.manifest=copy.deepcopy(config["manifest"])
        if (self.manifest.get("worker_prompt") != WORKER_PROMPT
                or self.manifest.get("executor_version") != ReActExecutor.version):
            raise ValueError("Worker prompt or executor differs from the frozen Profile revision")
        self.variant=variant_spec(config.get("variant","corva"))
        self.workspace=Path(config["workspace"]).resolve()
        self.deadlines=DeadlineLedger(Path(config["run_directory"])/"deadlines.json",config["run_id"],
            config.get("run_timeout_seconds",172800),
            gpu_count=config.get("resource_limits",{}).get("gpu_count",0),
            gpu_allocation_seconds=config.get("resource_limits",{}).get("gpu_allocation_seconds"))
        self.observer=observer or VisualObserver(config,self.workspace)
        self.bank=[]
        self.retrieval_config=config.get("retrieval",{})
        if config.get("bank_path"):
            raw=Path(config["bank_path"]).read_bytes()
            if hashlib.sha256(raw).hexdigest()!=config.get("bank_sha256"):
                raise ValueError("Initial memory snapshot hash mismatch")
            self.bank=bank_records(json.loads(raw))
        self.initial_profiles=initial_profiles(self.bank,self.manifest)
        self.writer=Writer(config["run_directory"],config["run_id"],config,config.get("budget",[500,128000]))
        self.meter=Meter(self.writer,provider,sweep=self.sweep)
        self.worker=ReActExecutor(tools,self.meter,config)
        self.worker.deadlines=self.deadlines
        self._supervised_observer=observer is None and config.get("supervise_checker",False)
        if self._supervised_observer:
            atomic_json(self.writer.root/"frozen-config.json",config)
        if hasattr(self.observer,"task_manifest"):
            self.workspace.mkdir(parents=True,exist_ok=True)
            # Large public ID inventories are file inputs, not repeated prompt
            # text. Scoring always uses the separately frozen host manifest.
            target=contained(self.workspace,"task_manifest.json")
            encoded=json_bytes(self.observer.task_manifest).decode()+"\n"
            if not target.exists() or target.read_text()!=encoded: target.write_text(encoded)

    def _memory(self,index,role,bank,manifest,keys):
        settings=self.retrieval_config
        live=self.writer.profiles() if role=="action" else []
        identity=sha256({"bank":bank,"manifest":manifest,"keys":keys,"settings":settings,"live_profiles":live})
        phase="retrieval:"+role
        previous=self.writer.get_checkpoint(index,phase)
        if previous is not None:
            if previous["request_hash"]!=identity:
                raise ValidationError("Retrieval inputs changed during resume")
            return previous["records"]
        result=online_context(role, self.bank, bank[len(self.bank):], manifest, keys,
                              self.lookup, self.lookup_index, self.lookup_limit, live_profiles=live)
        self.writer.checkpoint(index,phase,dict(result,request_hash=identity))
        return result["records"]

    def _profiles(self, index):
        action = self.writer.get_checkpoint(index, "retrieval:action")
        if action is not None and "profiles" in action:
            return action["profiles"]
        profiles = self.initial_profiles + self.writer.profiles()
        return list({sha256(p): p for p in profiles}.values())

    def _observe(self, index, phase):
        return self.meter.tool("evidence" if phase=="before" else "checker",
                f"{self.writer.run_id}:{index}:observe:{phase}",{"operation":"observe","phase":phase},
                lambda:self._checked_observe(index,phase))

    def _checked_observe(self,index,phase,evaluate_only=False):
        if not self._supervised_observer:
            return self.observer.evaluate() if evaluate_only else self.observer.observe()
        stage_id=f"{self.writer.run_id}:{index}:execute" if phase!="before" else None
        wall=self.deadlines.remaining_seconds(stage_id)
        if wall<=0: raise BudgetExhausted("Deadline before checker")
        directory=self.writer.root/"checker-processes"
        directory.mkdir(exist_ok=True)
        output=directory/f"{index}-{phase}.json"
        command=[sys.executable,"-m","corva.observer_worker","--config",str(self.writer.root/"frozen-config.json"),"--output",str(output)]
        if evaluate_only: command.append("--evaluate-only")
        options=self.config.get("resource_limits",{})
        operation_id=(f"{self.writer.run_id}:{index}:observe:{phase}" if not evaluate_only
                      else self.worker.tools.operation_id)
        ledger_request=self.writer.operation(operation_id)
        try:
            receipt=run_durable_limited(command,limits=ResourceLimits(wall_seconds=wall,
            cpu_seconds=options.get("checker_cpu_seconds",wall),
            memory_bytes=options.get("checker_memory_bytes",8*1024**3),
            strict_memory=options.get("strict_host_memory",True),output_bytes=2_000_000),
            cwd=Path(__file__).resolve().parent.parent,
            receipt_directory=directory,operation_id=operation_id,request_hash=ledger_request["request_hash"],
            recovery={"kind":"checker","output_file":str(output)},trusted_fixed_program=True)
        except DurableExecutionIncomplete as exc: raise AuditIncomplete(str(exc)) from exc
        if receipt.get("execution_outcome_unknown") or receipt.get("supervision_incomplete") or receipt.get("status")=="supervisor_failed":
            raise AuditIncomplete("Checker supervision did not establish a complete outcome")
        if receipt["status"]!="completed" or not output.is_file():
            raise BudgetExhausted("Checker terminated: "+receipt["status"])
        if receipt.get("output_file_sha256")!=file_digest(output):
            raise AuditIncomplete("Checker output changed after supervised completion")
        result=json.loads(output.read_text())
        result["checker_process_receipt"]=receipt
        return result

    def _generate(self, index, role, messages):
        request=self.writer.get_checkpoint(index,"request:"+role)
        if request is None:
            request=self.writer.checkpoint(index,"request:"+role,{
                "messages":messages,"limit":min(self.config.get("controller_max_output",4096),self.writer.balance[1])})
        return self.meter.generate(role,f"{self.writer.run_id}:{index}:{role}",
            request["messages"],request["limit"],timeout_seconds=self.deadlines.remaining_seconds())

    def _role_manifest(self,manifest,role):
        # Worker instructions belong to execution, not to the controller role's
        # observations. Preserve their identity and the full host manifest hash.
        view=copy.deepcopy(manifest)
        view["worker_prompt_sha256"]=sha256(view.pop("worker_prompt",""))
        view["full_manifest_sha256"]=sha256(manifest)
        if role=="evidence":
            view.pop("operations",None)
        return view

    def _episode(self, index):
        return {"run_id":self.writer.run_id,"round":index,
                "episode_id":f"{self.writer.run_id}:{index}",
                **{k:self.manifest[k] for k in COMPATIBILITY_KEYS},
                "evidence":None,"candidates":[],"decision":None,"execution":None,
                "usage_receipts":[],"artifact_hashes":[],"checks":{"CurrentExecution":False,"PathOK":None,"SubmitOK":None,"OutOK":None},
                "promoted_profile_ids":[]}

    def run(self):
        terminal="round_limit"
        recover_supervised_operations(self.writer)
        sealed=self.writer.finalized()
        if sealed is not None:
            if sealed.get("status")=="audit_incomplete": return sealed
            try:
                if sha256(self.writer.records()) != sealed.get("episode_chain_hash"):
                    raise AuditIncomplete("Sealed episode history changed")
                current=self.writer.best_accepted()
                if current!=sealed.get("result"):
                    raise AuditIncomplete("Sealed validation selection changed")
                # A process can die after SQLite commit but before publishing
                # result.json. Rebuild only a missing export, never a conflict.
                export = self.writer.root / "result.json"
                if not export.exists():
                    atomic_json(export, sealed)
                elif _json_response(export.read_text()) != sealed:
                    raise AuditIncomplete("Exported result differs from durable finalization")
            except (AuditIncomplete, ValueError, OSError) as exc:
                return {"status":"audit_incomplete","reason":str(exc),"result":None,
                        "run_origin":"controller_execution"}
            return sealed
        try:
            self.writer.assert_reconciled()
            if self.sweep:
                from .sweeps import sweep_totals
                sweep_totals(self.writer, self.sweep)
            old=self.writer.records()
            settled={r["round"] for r in old}
            if sorted(settled)!=list(range(len(old))):
                raise AuditIncomplete("Noncontiguous settled round journal")
            for operation_id,role in self.writer.db.execute(
                    "SELECT id,role FROM operations WHERE run_id=?",(self.writer.run_id,)):
                suffix=operation_id.removeprefix(self.writer.run_id+":").split(":")
                if not suffix[0].isdigit() or int(suffix[0]) in settled: continue
                index=int(suffix[0])
                if role in ("evidence","action") and suffix[-1]==role:
                    if self.writer.get_checkpoint(index,"request:"+role) is None:
                        raise AuditIncomplete("Unsettled legacy controller request lacks its original checkpoint")
            previous=next((r.get("key") for r in reversed(old) if r.get("execution")),None)
            already_stopped=bool(old and old[-1].get("decision",{}).get("decision")=="Stop")
            if already_stopped: terminal="stopped"
            for index in range(len(old),len(old) if already_stopped else self.config.get("max_rounds",20)):
                resuming=bool(self.writer.round_checkpoints(index) or
                    self.writer.operation(f"{self.writer.run_id}:{index}:observe:before"))
                if not resuming and self.deadlines.remaining_seconds()<=0:
                    terminal="wall_limit"; break
                if not resuming and (self.writer.balance[0]<1 or self.writer.balance[1]<2):
                    terminal="controller_unaffordable"; break
                episode=self._episode(index)
                try:
                    before=self._observe(index,"before")
                    manifest=dict(self.manifest,workspace_hash=before["workspace_hash"],round=index)
                    source_id=f"{self.writer.run_id}:{index}:workspace-observation"
                    manifest["observation_source_id"]=source_id
                    sources=_sources(before,source_id)
                    # Preserve the pre-controller balance even when resuming after a debit.
                    start=self.writer.get_checkpoint(index,"controller:start")
                    if start is None:
                        start=self.writer.checkpoint(index,"controller:start",{"balance":self.writer.balance})
                    episode["sources"]=copy.deepcopy(sources)
                    full_bank=self.bank+self.writer.records()
                    memory=[] if self.variant["evidence_mode"]=="raw_forward" else self._memory(index,"evidence",full_bank,manifest,
                         {"fields":list(manifest["fields"]),"gaps":list(manifest["gap_registry"])})
                    # Only the live observation can certify the current workspace.
                    # Prior records are already present in the bounded role view.
                    envelope={"manifest":self._role_manifest(manifest,"evidence"),"sources":sources,"memory":memory,
                              "schema":EVIDENCE_SCHEMA,"round":index,"balance":start["balance"],
                              "observation_source_id":source_id,
                              "current_source":{"source_id":source_id,"sha256":sources[source_id]["sha256"],
                                                "observed_fields":before["state"]}}
                    if self.variant["controller_mode"]=="joint":
                        envelope["manifest"]=self._role_manifest(manifest,"joint")
                        envelope["action_memory"]=self._memory(index,"action",full_bank,manifest,
                            {"gaps":list(manifest["gap_registry"])})
                        profiles=self._profiles(index)
                        envelope["profiles"]=profiles
                        text=None
                        for draft in range(self.variant["joint_passes"]):
                            envelope["balance"]=self.writer.balance
                            prompt,payload=make_joint_request(self.variant["name"],envelope,draft,text)
                            text=self._generate(index,f"joint:{draft+1}",[
                                {"role":"system","content":prompt},{"role":"user","content":json_bytes(payload).decode()}])
                        pair=validate_joint_response(_json_response(text),manifest,sources,profiles,strict=True)
                        evidence,candidates=pair["evidence"],pair["candidates"]
                    else:
                        if self.variant["evidence_mode"]=="raw_forward":
                            evidence=raw_evidence(before,manifest,sources,source_id)
                        else:
                            text=self._generate(index,"evidence",[
                                {"role":"system","content":role_prompt(self.variant["name"],"evidence")},
                                {"role":"user","content":json_bytes(envelope).decode()}])
                            evidence=validate_evidence(_json_response(text),manifest,sources)
                        evidence["balance"]=start["balance"]
                        episode["evidence"]=evidence
                        memory=self._memory(index,"action",full_bank,manifest,{"gaps":[g["id"] for g in evidence["gaps"]]})
                        profiles=self._profiles(index)
                        envelope={"manifest":self._role_manifest(manifest,"action"),"evidence":evidence,"memory":memory,
                                  "profiles":profiles,"schema":CANDIDATE_SCHEMA,"balance":self.writer.balance}
                        if self.variant["evidence_mode"]=="raw_forward": envelope["raw_observation"]=before
                        text=self._generate(index,"action",[
                            {"role":"system","content":role_prompt(self.variant["name"],"action")},
                            {"role":"user","content":json_bytes(envelope).decode()}])
                        candidates=validate_candidates(_json_response(text),evidence,manifest,profiles)
                    evidence["balance"]=start["balance"]
                    episode["evidence"]=evidence
                    episode["variant"]=self.variant
                    if any(a["profile"]["executable_entry"]["kind"]!="react" for a in candidates):
                        raise ValidationError("Configured executor supports ReAct entries only")
                    episode["candidates"]=candidates
                    selected=self.writer.get_checkpoint(index,"budget:selected")
                    if selected is None:
                        budget_start=time.perf_counter(); budget_cpu=time.process_time()
                        base=self.writer.get_checkpoint(index,"budget:base")
                        if base is None:
                            base=budget_agent(evidence,candidates,self.writer.balance,self.bank,
                                              self.writer.ledger(),previous,manifest)
                            self.writer.checkpoint(index,"budget:base",base)
                        selection_response=None; selection_id=None
                        if self.variant["selection_mode"]=="model":
                            request=make_selection_request(base,candidates,evidence)
                            if request is not None:
                                prompt,payload=request
                                text=self._generate(index,"selection",[{"role":"system","content":prompt},
                                    {"role":"user","content":json_bytes(payload).decode()}])
                                selection_response=_json_response(text)
                                selection_id=f"{self.writer.run_id}:{index}:selection"
                                # Selection generation spends the same launch allowance.
                                # An option that ceased to fit is rejected, not executed.
                                base=budget_agent(evidence,candidates,self.writer.balance,self.bank,
                                                  self.writer.ledger(),previous,manifest)
                        decision=select_variant(self.variant["name"],base,candidates,previous,
                            response=selection_response,request_id=selection_id,
                            offered_ids=payload["allowed_selected_ids"] if selection_id else None,
                            blocker_order=self.config.get("blocker_order",list(self.manifest["gap_registry"])))
                        selected=self.writer.checkpoint(index,"budget:selected",{
                            "decision":decision,"stage_start":self.writer.spent,"balance":self.writer.balance,
                            "budget_timing":{"wall_seconds":time.perf_counter()-budget_start,
                                "cpu_seconds":time.process_time()-budget_cpu,
                                "model_calls":1 if selection_id else 0,
                                "generated_tokens":self.writer.operation(selection_id)["receipt"]["cost"][1] if selection_id else 0,
                                "tool_calls":0}})
                    decision=selected["decision"]
                    episode["budget_timing"]=selected["budget_timing"]
                    episode["decision"]=decision
                    if decision["selected_id"] is None:
                        terminal="stopped"
                        episode["usage_receipts"]=_receipt_ids(self.writer,index)
                        self._views(episode)
                        self.writer.settle(episode)
                        break
                    candidate=next(a for a in candidates if a["action_id"]==decision["selected_id"])
                    assessment=next(a for a in decision["assessments"] if a["action_id"]==candidate["action_id"])
                    allowance=[min(a,b) for a,b in zip(candidate["_stage_cap"],selected["balance"])]
                    reserve=candidate["_checker_reserve"]
                    if reserve[0]<1: raise ValidationError("Visual checker requires at least one reserved tool invocation")
                    worker_allowance=[a-b for a,b in zip(allowance,reserve)]
                    self.deadlines.stage_deadline(f"{self.writer.run_id}:{index}:execute",
                        self.config.get("stage_timeout_seconds",7200))
                    attempt=self.writer.reserve_dispatch(index,candidate,assessment["eligibility"],allowance)
                    stage_start=selected["stage_start"]
                    task_manifest=getattr(self.observer,"task_manifest",{})
                    task_summary={k:v for k,v in task_manifest.items() if k!="records"}
                    task_summary.update(record_count=len(task_manifest.get("records",[])),
                                        manifest_file="task_manifest.json",
                                        export_format=EXPORT_FORMAT.get(task_manifest.get("task")),
                                        require_model_bundle=self.config.get("require_model_bundle",False))
                    if self.config.get("validation_questions"):
                        task_summary["questions_file"]="/data/"+str(Path(self.config["validation_questions"]).resolve()
                            .relative_to(Path(self.config["dataset_root"]).resolve()))
                    execution=self.worker.execute(candidate,attempt,worker_allowance,
                        {"task_manifest":task_summary,
                         "artifact":self.config.get("artifact","predictions.json"),
                         "observations":before["state"], "checker_events":sources[source_id]["payload"]["checker_events"],
                         "dataset_root":"/data",
                         "dataset_description":self.config.get("dataset_description",{})},
                         lambda:self._checked_observe(index,"worker-evaluate-"+sha256(self.worker.tools.operation_id)[:12],True))
                    # The final checker is replayed from its receipt after interruption.
                    # If no checker ran before a deadline, stop without claiming acceptance.
                    unchecked = (self.writer.operation(f"{self.writer.run_id}:{index}:observe:after") is None
                                 and self.deadlines.remaining_seconds(attempt)<=0)
                    if unchecked:
                        execution.update(status="timeout",reason="Stage/run deadline before final check")
                        after={"state":{k:None for k in before["state"]},
                            "checks":{"passed":False,"payload_files":[], "status":"deadline_before_check"},
                            "evaluation":None, "snapshot":{}}
                    else:
                        after=self._observe(index,"after")
                    # Timestamps alone do not establish a new artifact version.
                    realized=[name for name,identity in after["snapshot"].items()
                              if before["snapshot"].get(name,{}).get("sha256")!=identity["sha256"]]
                    artifact=self.config.get("artifact","predictions.json")
                    submit_ok=bool(after["checks"]["passed"])
                    # Use the metered checker's own payload, never run a second
                    # unmetered validator on workspace files in the controller.
                    payload_files=[Path(f["path"]) for f in after["checks"]["payload_files"]] if submit_ok else []
                    path_ok=not unchecked and bool(after["state"].get("artifact_exists"))
                    dependencies=[]; bundle=None
                    if not unchecked and self.config.get("require_model_bundle",False):
                        try:
                            bundle,dependencies=model_files(self.workspace,artifact)
                            path_ok=path_ok and after["state"].get("model_bundle_ready") is True
                        except (ValueError,OSError,TypeError,KeyError) as exc:
                            path_ok=False
                            execution["dependency_failure"]=str(exc)
                    witnessed=any(str(f.relative_to(self.workspace)) in realized for f in payload_files+dependencies)
                    outputs_pass=not unchecked and all(evaluate_predicate(p,after["state"],manifest)
                                     for p in candidate["profile"]["output_contract"])
                    outcome_ok=execution["status"]=="success" and outputs_pass
                    quality_before,quality_after=before["state"].get("validation_score"),after["state"].get("validation_score")
                    delta=quality_after-quality_before if quality_before is not None and quality_after is not None else None
                    # Resolution concerns the targeted group, not unrelated output checks.
                    targets=[manifest["gap_registry"][g]["target_predicate"] for g in candidate["target_group"]]
                    delivery_gain=int(not unchecked and candidate["_tier"]==0 and
                                      all(evaluate_predicate(p,after["state"],manifest) for p in targets))
                    execution.update({"outcome_ok":outcome_ok,"delivery_gain":delivery_gain,
                        "measured_quality_delta":delta,"selection_utility":0 if delta is None else delta,
                        "cost":[a-b for a,b in zip(self.writer.spent,stage_start)],"produced_files":realized})
                    outcome_source={"identity":execution_identity(episode,attempt,candidate),
                                    "execution":copy.deepcopy(execution),"checks":after["checks"],"evaluation":after["evaluation"]}
                    outcome_id=attempt+":checked-outcome"
                    episode["sources"][outcome_id]={"payload":outcome_source,"sha256":source_digest(outcome_source),"partition":"validation"}
                    execution["source_refs"]=[{"source_id":outcome_id,"sha256":source_digest(outcome_source),"pointer":""}]
                    episode.update({"attempt_id":attempt,"key":candidate["_key"],"revision":candidate["_revision"],
                        "execution":execution,"checks":{"CurrentExecution":witnessed,
                            "PathOK":path_ok,"SubmitOK":submit_ok,"OutOK":outcome_ok}})
                    if any(a>b for a,b in zip(execution["cost"],allowance)):
                        raise AuditIncomplete("Stage exceeded declared execution/check allowance")
                    package=None
                    promoted=None
                    if witnessed and path_ok and submit_ok:
                        files=sorted(set(payload_files+dependencies))
                        expected={str(f.relative_to(self.workspace)):after["snapshot"][str(f.relative_to(self.workspace))]["sha256"] for f in files}
                        for f in after["checks"]["payload_files"]:
                            name=str(Path(f["path"]).relative_to(self.workspace))
                            if expected[name]!=f["sha256"]:
                                raise AuditIncomplete("Prediction changed between checker and workspace snapshot")
                        package=self.writer.package(self.workspace,[str(f.relative_to(self.workspace)) for f in files],quality_after,
                            {"run_id":self.writer.run_id,"round":index,"attempt_id":attempt,"contract_hash":sha256(manifest),
                             "checks":episode["checks"],"payload_checks":after["checks"],
                             "model_bundle":bundle,"runtime_image":self.config.get("sandbox",{}).get("image"),
                             "realized_code_hashes":execution["realized_code_hashes"]},expected_hashes=expected)
                        episode["artifact_hashes"]=list(package["files"].values())
                        if outcome_ok:
                            promoted=candidate["profile"]
                            episode["promoted_profile_ids"]=[promoted["profile_id"]]
                            episode["promoted_profile"]=promoted
                    episode["usage_receipts"]=_receipt_ids(self.writer,index)
                    self._views(episode)
                    self.writer.settle(episode,package,promoted)
                    previous=candidate["_key"]
                except AuditIncomplete:
                    raise
                except (ValidationError,ValueError,TypeError,KeyError,BudgetExhausted,OSError,RuntimeError) as exc:
                    episode["decision"]={"decision":"Stop","selected_id":None,"reason":type(exc).__name__,"detail":str(exc)}
                    episode["usage_receipts"]=_receipt_ids(self.writer,index)
                    self._views(episode)
                    if any(d["attempt_id"]==f"{self.writer.run_id}:{index}:execute" for d in self.writer.ledger()["dispatches"]):
                        selected=self.writer.get_checkpoint(index,"budget:selected")
                        settle_interrupted_dispatch(self.writer,index,episode,
                            stage_start=selected["stage_start"],reason=str(exc))
                    else:
                        self.writer.settle(episode)
                    terminal="budget_exhausted" if self.sweep and isinstance(exc,BudgetExhausted) else "controller_failure"
                    break
            result=self.writer.best_accepted()
            if self.sweep:
                totals=sweep_totals(self.writer, self.sweep)
        except AuditIncomplete as exc:
            terminal="audit_incomplete"
            result=None
            self.writer.export()
            output={"status":terminal,"reason":str(exc),"result":None,"balance":self.writer.balance,
                    "implementation":self.config.get("implementation",IMPLEMENTATION),"run_origin":"controller_execution"}
            self.writer.finalize(output)
            return output
        output={"status":terminal if result else "stopped_no_submission","termination_reason":terminal,
                "result":result,"balance":self.writer.balance,"implementation":self.config.get("implementation",IMPLEMENTATION),
                "run_origin":"controller_execution"}
        output["resources"]=self.deadlines.usage()
        if self.sweep:
            output["sweep"]=totals
        self.writer.finalize(output)
        self.writer.export()
        return output

    def _views(self, episode):
        evidence=episode.get("evidence") or {"fields":[],"gaps":[]}
        fields=[f["name"] for f in evidence.get("fields",[])]
        gaps=[g["id"] for g in evidence.get("gaps",[])]
        episode["retrieval_keys"]={"evidence":{"fields":fields,"gaps":gaps},"action":{"gaps":gaps}}
        episode["views"]={"evidence":{"fields":evidence.get("fields",[]),"gaps":evidence.get("gaps",[])},
                          "action":{"candidates":episode.get("candidates",[]),"execution":episode.get("execution"),"checks":episode["checks"]}}
