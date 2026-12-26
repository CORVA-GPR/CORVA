"""Restricted local execution of caller-reviewed, hash-frozen programs.

This is a functional allowlist, not an OS security sandbox. It is suitable for
the fixed visual smoke backends, not model-generated programs.
"""
from __future__ import annotations

import os
from pathlib import Path

from .executor import DockerTools, contained
from .files import file_digest
from .resources import ResourceLimits
from .supervisor import run_durable_limited,DurableExecutionIncomplete
from .usage import AuditIncomplete
from .usage import sha256


class TrustedProgramTools(DockerTools):
    def __init__(self,workspace,dataset_root,config):
        self.workspace=Path(workspace).resolve()
        self.dataset_root=Path(dataset_root).resolve()
        self.config=dict(config)
        self.workspace.mkdir(parents=True,exist_ok=True)
        if config.get("trusted_fixed_programs") is not True:
            raise ValueError("Local programs require explicit fixed-program trust")
        if not config.get("programs"):
            raise ValueError("No hash-frozen program allowlist")
        self.python=str(Path(config["python"]).resolve())
        if not Path(self.python).is_file(): raise ValueError("Missing fixed Python executable")
        for program in config["programs"]: self._verify(program)

    def _verify(self,program):
        if set(program)!={"path","sha256","args","dependencies"}:
            raise ValueError("Fixed program needs path/hash/argv/dependency hashes")
        file=contained(self.workspace,program["path"],True)
        if file_digest(file)!=program["sha256"]:
            raise ValueError("Fixed program changed")
        if not isinstance(program["args"],list) or any(type(a) is not str for a in program["args"]):
            raise ValueError("Fixed argv must be a string array")
        for name,expected in program["dependencies"].items():
            if file_digest(contained(self.workspace,name,True))!=expected:
                raise ValueError("Fixed dependency changed: "+name)
        return file

    def run_python(self,path,args,timeout):
        matches=[p for p in self.config["programs"] if p["path"]==path and p["args"]==args]
        if len(matches)!=1: raise ValueError("Program or argv is outside the frozen local allowlist")
        file=self._verify(matches[0])
        environment={"PATH":os.environ.get("PATH","/usr/bin:/bin"),
            "PYTHONPATH":self.config.get("pythonpath",""),"HF_HUB_OFFLINE":"1",
            "TRANSFORMERS_OFFLINE":"1","TOKENIZERS_PARALLELISM":"false",
            "OMP_NUM_THREADS":str(self.config.get("threads",2)),"MKL_NUM_THREADS":str(self.config.get("threads",2))}
        operation_id=getattr(self,"operation_id",None) or "fixed:"+sha256({"program":str(file),"args":args})
        directory=getattr(self,"receipt_directory",self.workspace/".corva-processes")
        metadata={"realized_code_hash":matches[0]["sha256"],"runtime_image":None,
            "backend":"trusted_fixed_program","program_dependencies":matches[0]["dependencies"]}
        try:
            receipt=run_durable_limited([self.python,str(file),*args],cwd=self.workspace,env=environment,
            limits=ResourceLimits(wall_seconds=timeout,
                cpu_seconds=self.config.get("cpu_seconds",timeout*max(1,self.config.get("threads",2))),
                memory_bytes=self.config.get("memory_bytes",8*1024**3),
                strict_memory=self.config.get("strict_memory",True),
                output_bytes=self.config.get("output_bytes",2_000_000)),
            receipt_directory=directory,operation_id=operation_id,
            request_hash=getattr(self,"operation_request_hash",None),
            recovery={"kind":"tool_result","result_metadata":metadata},trusted_fixed_program=True)
        except DurableExecutionIncomplete as exc: raise AuditIncomplete(str(exc)) from exc
        if receipt.get("execution_outcome_unknown") or receipt.get("supervision_incomplete") or receipt.get("status")=="supervisor_failed":
            raise AuditIncomplete("Fixed-program supervision did not establish a complete outcome")
        receipt.update(metadata)
        if receipt["status"]!="completed": receipt["reason"]="timeout" if "wall" in receipt["status"] else receipt["status"]
        return receipt

    def invoke(self,tool,arguments,timeout,evaluate):
        if tool=="write_file":
            raise ValueError("The trusted backend never executes or writes model-generated programs")
        return super().invoke(tool,arguments,timeout,evaluate)
