import sys
import pytest

from corva.files import file_digest
from corva.trusted_tools import TrustedProgramTools


def tools(tmp_path):
    workspace=tmp_path/"workspace"; workspace.mkdir()
    data=tmp_path/"data"; data.mkdir()
    program=workspace/"infer.py"
    program.write_text("from pathlib import Path\nPath('prediction.txt').write_text('real subprocess output')\nprint('executed')\n")
    return TrustedProgramTools(workspace,data,{"trusted_fixed_programs":True,"python":sys.executable,
        "memory_bytes":512*1024**2,"strict_memory":False,
        "programs":[{"path":"infer.py","sha256":file_digest(program),"args":[],"dependencies":{}}]})


def test_real_fixed_program_runs_and_receipt_identifies_code(tmp_path):
    backend=tools(tmp_path)
    result=backend.run_python("infer.py",[],5)
    assert result["returncode"]==0 and result["backend"]=="trusted_fixed_program"
    assert (backend.workspace/"prediction.txt").read_text()=="real subprocess output"
    assert result["realized_code_hash"]==file_digest(backend.workspace/"infer.py")
    assert result["security_sandbox"] is False


def test_tampering_argv_and_generated_code_are_rejected(tmp_path):
    backend=tools(tmp_path)
    with pytest.raises(ValueError,match="allowlist"): backend.run_python("infer.py",["--labels","private"],5)
    with pytest.raises(ValueError,match="generated"): backend.invoke("write_file",{"path":"infer.py","content":"bad"},5,None)
    (backend.workspace/"infer.py").write_text("raise SystemExit(0)")
    with pytest.raises(ValueError,match="changed"): backend.run_python("infer.py",[],5)


def test_local_backend_requires_explicit_trust(tmp_path):
    with pytest.raises(ValueError,match="trust"):
        TrustedProgramTools(tmp_path,tmp_path,{})
