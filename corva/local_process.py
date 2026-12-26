"""One real local generation per independently supervised process."""
from __future__ import annotations
import json
import os
from pathlib import Path
import sys

from .files import file_digest
from .resources import ResourceLimits,atomic_json
from .supervisor import run_durable_limited,DurableExecutionIncomplete
from .usage import AuditIncomplete,Generation,sha256


class ProcessLocalProvider:
    def __init__(self,config):
        self.config=dict(config)
        if not config.get("model_snapshot_hash"): raise ValueError("Freeze the real local checkpoint hash")
        self.model=config["model"]

    def generate(self,messages,max_output_tokens,request_id,role):
        directory=Path(self.receipt_directory)
        directory.mkdir(parents=True,exist_ok=True)
        stem=sha256(request_id)
        request_file=directory/(stem+".input.json")
        output_file=directory/(stem+".generation.json")
        request={"config":self.config,"messages":messages,"max_output_tokens":max_output_tokens,
                 "request_id":request_id,"role":role}
        if request_file.exists():
            if json.loads(request_file.read_text())!=request:
                raise AuditIncomplete("Existing local generation request changed")
        else: atomic_json(request_file,request)
        environment={"PATH":os.environ.get("PATH","/usr/bin:/bin"),
            "PYTHONPATH":os.environ.get("PYTHONPATH",""),"TOKENIZERS_PARALLELISM":"false",
            "HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1"}
        try:
            process=run_durable_limited([sys.executable,"-m","corva.local_provider",
                "--request",str(request_file),"--output",str(output_file)],
                cwd=Path(__file__).resolve().parent.parent,env=environment,
                receipt_directory=directory,operation_id=request_id,
                request_hash=sha256({"messages":messages,"limit":max_output_tokens}),
                limits=ResourceLimits(wall_seconds=self.config.get("timeout_seconds",180),
                    gpu_count=1,gpu_allocation_seconds=self.config.get("timeout_seconds",180),
                    memory_bytes=self.config.get("memory_bytes",8*1024**3),
                    strict_memory=self.config.get("strict_memory",False),output_bytes=2_000_000),
                recovery={"kind":"local_generation","output_file":str(output_file)},trusted_fixed_program=True)
        except DurableExecutionIncomplete as exc: raise AuditIncomplete(str(exc)) from exc
        if process.get("execution_outcome_unknown") or process.get("supervision_incomplete") or process.get("status")=="supervisor_failed":
            raise AuditIncomplete("Local model supervision did not establish a complete outcome")
        if not output_file.is_file():
            raise AuditIncomplete("Local generation has no complete token receipt: "+process["status"])
        if process.get("output_file_sha256")!=file_digest(output_file):
            raise AuditIncomplete("Local generation output differs from supervised receipt")
        result=json.loads(output_file.read_text())
        if result["request_sha256"]!=sha256(request): raise AuditIncomplete("Local generation request identity differs")
        return Generation(result["text"],dict(result["receipt"],process_receipt=process))
