"""Durable reservations, idempotent receipts and immutable accepted artifacts."""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import sqlite3
import fcntl
import os
import tempfile
import time
from pathlib import Path

from .usage import AuditIncomplete, BudgetExhausted, json_bytes, sha256
from .files import file_digest
from .resources import atomic_json


def _cost(value):
    if not isinstance(value, (list, tuple)) or len(value) != 2 or any(type(x) is not int or x < 0 for x in value):
        raise ValueError("Cost must be two nonnegative integers")
    return list(value)


class Writer:
    def __init__(self, directory, run_id, manifest, budget):
        self.root = Path(directory).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self.manifest = json.loads(json_bytes(manifest))
        from .recovery import process_identity
        self.owner_identity = process_identity(os.getpid())
        self.lock_file=(self.root/"writer.lock").open("a+")
        try:
            fcntl.flock(self.lock_file.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            self.lock_file.close()
            raise RuntimeError("Another Writer owns this run store") from None
        self.db = sqlite3.connect(self.root / "ledger.sqlite3")
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript("""
          CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY, manifest_hash TEXT, initial TEXT, spent TEXT, status TEXT);
          CREATE TABLE IF NOT EXISTS operations(id TEXT PRIMARY KEY, run_id TEXT, role TEXT, request TEXT, receipt TEXT, state TEXT);
          CREATE TABLE IF NOT EXISTS operation_debits(operation_id TEXT PRIMARY KEY, run_id TEXT, cost TEXT);
          CREATE TABLE IF NOT EXISTS dispatches(id TEXT PRIMARY KEY, run_id TEXT, round INTEGER, key TEXT, revision TEXT, eligibility TEXT, payload TEXT, UNIQUE(run_id,round));
          CREATE TABLE IF NOT EXISTS tickets(run_id TEXT, key TEXT, PRIMARY KEY(run_id,key));
          CREATE TABLE IF NOT EXISTS episodes(run_id TEXT, round INTEGER, payload TEXT, hash TEXT, PRIMARY KEY(run_id,round));
          CREATE TABLE IF NOT EXISTS accepted(id TEXT PRIMARY KEY, run_id TEXT, payload TEXT);
          CREATE TABLE IF NOT EXISTS profiles(id TEXT PRIMARY KEY, run_id TEXT, payload TEXT);
          CREATE TABLE IF NOT EXISTS finalizations(run_id TEXT PRIMARY KEY, payload TEXT);
          CREATE TABLE IF NOT EXISTS checkpoints(run_id TEXT, round INTEGER, phase TEXT, payload TEXT,
              hash TEXT, spent TEXT, created_ns INTEGER, PRIMARY KEY(run_id,round,phase));
          CREATE TABLE IF NOT EXISTS recovery_events(id INTEGER PRIMARY KEY AUTOINCREMENT,
              run_id TEXT, operation_id TEXT, kind TEXT, payload TEXT, created_ns INTEGER);
          CREATE TABLE IF NOT EXISTS recovery_metadata(key TEXT PRIMARY KEY, value TEXT);
        """)
        with self.db:
            row = self.db.execute("SELECT manifest_hash, initial FROM runs WHERE id=?", (run_id,)).fetchone()
            if row and (row[0] != sha256(manifest) or json.loads(row[1]) != _cost(budget)):
                raise ValueError("Existing run belongs to a different immutable manifest/budget")
            self.db.execute("INSERT OR IGNORE INTO runs VALUES(?,?,?,?,?)",
                            (run_id, sha256(manifest), json.dumps(_cost(budget)), "[0,0]", "active"))
            self.db.execute("INSERT OR REPLACE INTO recovery_metadata VALUES('schema_version','3')")
        # Bind the public validation record IDs to the ledger before any
        # generation. Offline scoring needs these IDs, never validation labels.
        if manifest.get("task_manifest"):
            from .tasks import load_manifest
            validation=load_manifest(manifest["task_manifest"])
            if validation["partition"]!="validation":
                raise ValueError("Online ledger needs a validation manifest")
            expected=manifest.get("manifest",{}).get("validation_partition")
            if expected is not None and sha256(validation["records"])!=expected:
                raise ValueError("Validation cohort changed")
            key="validation_cohort:"+run_id
            encoded=json_bytes(validation).decode()
            with self.db:
                self.db.execute("INSERT OR IGNORE INTO recovery_metadata VALUES(?,?)",(key,encoded))
                if self.db.execute("SELECT value FROM recovery_metadata WHERE key=?",(key,)).fetchone()[0]!=encoded:
                    raise AuditIncomplete("Validation identities differ from the recorded cohort")
        self._migrate_operation_debits()
        self.recover_spooled_receipts()

    def _migrate_operation_debits(self):
        """Mark old settled debits; charge old uncharged overrun receipts once.

        Before debit markers existed, complete operations were already debited
        but overrun operations retained only their receipt. Migration preserves
        those semantics explicitly instead of inferring from remaining balance.
        """
        with self.db:
            rows=list(self.db.execute("SELECT id,receipt,state FROM operations WHERE run_id=? AND state IN ('complete','overrun')",(self.run_id,)))
            for operation_id,encoded,state in rows:
                cost=_cost(json.loads(encoded)["cost"])
                marker=self.db.execute("SELECT run_id,cost FROM operation_debits WHERE operation_id=?",(operation_id,)).fetchone()
                if marker:
                    if marker[0]!=self.run_id or json.loads(marker[1])!=cost:
                        raise AuditIncomplete("Operation debit marker differs from its original receipt")
                    continue
                if state=="overrun":
                    before=self.spent
                    after=[a+b for a,b in zip(before,cost)]
                    self.db.execute("UPDATE runs SET spent=?,status='audit_incomplete' WHERE id=?",(json.dumps(after),self.run_id))
                    self.db.execute("INSERT INTO recovery_events(run_id,operation_id,kind,payload,created_ns) VALUES(?,?,?,?,?)",
                        (self.run_id,operation_id,"legacy_overrun_debit",json_bytes({"cost":cost,"spent_before":before,"spent_after":after}).decode(),time.time_ns()))
                self.db.execute("INSERT INTO operation_debits VALUES(?,?,?)",(operation_id,self.run_id,json.dumps(cost)))

    def close(self):
        self.db.close()
        fcntl.flock(self.lock_file.fileno(),fcntl.LOCK_UN)
        self.lock_file.close()

    @property
    def balance(self):
        initial, spent = self.db.execute("SELECT initial,spent FROM runs WHERE id=?", (self.run_id,)).fetchone()
        return [a-b for a,b in zip(json.loads(initial), json.loads(spent))]

    @property
    def spent(self):
        return json.loads(self.db.execute("SELECT spent FROM runs WHERE id=?", (self.run_id,)).fetchone()[0])

    def assert_reconciled(self):
        status = self.db.execute("SELECT status FROM runs WHERE id=?", (self.run_id,)).fetchone()[0]
        pending = self.db.execute("SELECT id FROM operations WHERE run_id=? AND state!='complete'", (self.run_id,)).fetchall()
        if status == "audit_incomplete" or pending:
            raise AuditIncomplete("Unreconciled operation receipts; resume requires original usage reconciliation")

    def operation(self, operation_id, role=None, request=None):
        row = self.db.execute("SELECT role,request,receipt,state FROM operations WHERE id=? AND run_id=?",
                              (operation_id,self.run_id)).fetchone()
        if row is None:
            return None
        if role is not None and row[0] != role:
            raise ValueError("Conflicting operation role")
        if request is not None and row[1] != json_bytes(request).decode():
            raise ValueError("Conflicting operation request identity")
        return {"operation_id":operation_id,"run_id":self.run_id,"role":row[0],
                "request":json.loads(row[1]),"request_hash":sha256(json.loads(row[1])),
                "receipt":json.loads(row[2]) if row[2] else None,"state":row[3]}

    def begin_operation(self, operation_id, role, request):
        """Reserve once; an exact complete replay returns its original receipt.

        A caller must use that return value instead of issuing the side effect.
        Unknown/pending requests are never converted into fresh requests.
        """
        existing = self.operation(operation_id,role,request)
        if existing is not None:
            if existing["state"] == "complete":
                if existing["receipt"].get("protocol_error"):
                    raise AuditIncomplete(existing["receipt"]["protocol_error"])
                return existing["receipt"]
            raise AuditIncomplete("Existing operation has no reconciled receipt; do not reissue")
        self.assert_reconciled()
        with self.db:
            self.db.execute("INSERT INTO operations VALUES(?,?,?,?,?,?)",
                            (operation_id, self.run_id, role, json_bytes(request).decode(), None, "pending"))
            self.db.execute("INSERT INTO recovery_events(run_id,operation_id,kind,payload,created_ns) VALUES(?,?,?,?,?)",
                (self.run_id,operation_id,"operation_owner",json_bytes(self.owner_identity).decode(),time.time_ns()))
        return None

    def _receipt_path(self, operation_id):
        return self.root / "receipt_spool" / (hashlib.sha256(operation_id.encode()).hexdigest()+".json")

    def spool_receipt(self, operation_id, receipt):
        """Persist a response before the debit transaction, surviving SIGKILL."""
        operation = self.operation(operation_id)
        if operation is None:
            raise ValueError("Operation was not durably reserved")
        _cost(receipt["cost"])
        if receipt.get("request_id",operation_id) != operation_id:
            raise ValueError("Receipt request ID differs from operation")
        if receipt.get("role",operation["role"]) != operation["role"]:
            raise ValueError("Receipt role differs from operation")
        envelope = {"schema_version":1,"run_id":self.run_id,"operation_id":operation_id,
                    "ledger_request_hash":operation["request_hash"],"role":operation["role"],
                    "receipt":receipt,"receipt_hash":sha256(receipt)}
        encoded=json_bytes(envelope)
        path=self._receipt_path(operation_id)
        path.parent.mkdir(exist_ok=True)
        if path.exists():
            if path.read_bytes()!=encoded:
                raise ValueError("Conflicting immutable receipt spool")
            return
        fd,temporary=tempfile.mkstemp(prefix=".receipt-",dir=path.parent)
        try:
            with os.fdopen(fd,"wb") as stream:
                stream.write(encoded); stream.flush(); os.fsync(stream.fileno())
            os.replace(temporary,path)
            directory_fd=os.open(path.parent,os.O_RDONLY)
            try: os.fsync(directory_fd)
            finally: os.close(directory_fd)
        finally:
            if os.path.exists(temporary): os.unlink(temporary)

    def recover_spooled_receipts(self):
        """Finish locally durable responses without invoking any external tool."""
        recovered=[]
        for path in sorted((self.root/"receipt_spool").glob("*.json")):
            try: envelope=json.loads(path.read_bytes())
            except (ValueError,OSError) as exc:
                raise AuditIncomplete("Corrupt receipt spool") from exc
            if envelope.get("run_id") != self.run_id:
                continue
            operation=self.operation(envelope.get("operation_id"))
            if operation is None or operation["request_hash"]!=envelope.get("ledger_request_hash"):
                raise AuditIncomplete("Receipt spool request identity mismatch")
            if sha256(envelope.get("receipt"))!=envelope.get("receipt_hash"):
                raise AuditIncomplete("Receipt spool content hash mismatch")
            if operation["role"]!=envelope.get("role"):
                raise AuditIncomplete("Receipt spool role mismatch")
            if operation["state"] != "complete":
                try:
                    self.finish_operation(operation["operation_id"],envelope["receipt"])
                except AuditIncomplete:
                    current=self.operation(operation["operation_id"])
                    if current["state"]!="overrun" and not (current["state"]=="complete" and current["receipt"].get("protocol_error")):
                        raise
                    # Keep the run inspectable, but assert_reconciled still
                    # blocks execution for the retained protocol violation.
                    continue
                recovered.append(operation["operation_id"])
            elif operation["receipt"]!=envelope["receipt"]:
                raise AuditIncomplete("Completed receipt conflicts with durable spool")
        # A process may die after the receipt/debit transaction commits but
        # before the prior audit-incomplete finalization is reopened.
        self._clear_reconciled_status()
        return recovered

    def finish_operation(self, operation_id, receipt):
        self.spool_receipt(operation_id,receipt)
        cost = _cost(receipt["cost"])
        encoded = json_bytes(receipt).decode()
        with self.db:
            row = self.db.execute("SELECT receipt,state FROM operations WHERE id=? AND run_id=?",
                                  (operation_id, self.run_id)).fetchone()
            if not row:
                raise ValueError("Operation was not durably reserved")
            if row[1] == "complete":
                if row[0] != encoded:
                    raise ValueError("Conflicting receipt for an existing operation")
                return
            marker=self.db.execute("SELECT run_id,cost FROM operation_debits WHERE operation_id=?",(operation_id,)).fetchone()
            if marker and (marker[0]!=self.run_id or json.loads(marker[1])!=cost):
                raise ValueError("Conflicting actual debit for an existing operation")
            if row[1]=="overrun" and row[0]!=encoded:
                raise ValueError("Conflicting receipt for an overrun operation")
            overrun=row[1]=="overrun" or (marker is None and any(a>b for a,b in zip(cost,self.balance)))
            if marker is None:
                spent=[a+b for a,b in zip(self.spent,cost)]
                self.db.execute("UPDATE runs SET spent=? WHERE id=?",(json.dumps(spent),self.run_id))
                self.db.execute("INSERT INTO operation_debits VALUES(?,?,?)",(operation_id,self.run_id,json.dumps(cost)))
            if overrun:
                self.db.execute("UPDATE runs SET status='audit_incomplete' WHERE id=?", (self.run_id,))
                self.db.execute("UPDATE operations SET receipt=?,state='overrun' WHERE id=?", (encoded,operation_id))
                # Known actual usage is charged even beyond the cap. A negative
                # balance is explicit evidence of overrun, never a fresh allowance.
            else:
                self.db.execute("UPDATE operations SET receipt=?,state='complete' WHERE id=?", (encoded,operation_id))
                if receipt.get("protocol_error"):
                    self.db.execute("UPDATE runs SET status='audit_incomplete' WHERE id=?", (self.run_id,))
        if overrun:
            raise AuditIncomplete("Actual usage exceeded the reserved global budget")
        if receipt.get("protocol_error"):
            raise AuditIncomplete(receipt["protocol_error"])
        self._clear_reconciled_status()

    def _clear_reconciled_status(self):
        operations=[(json.loads(receipt) if receipt else None,state) for receipt,state in
                    self.db.execute("SELECT receipt,state FROM operations WHERE run_id=?",(self.run_id,))]
        if any(state!="complete" or (receipt and receipt.get("protocol_error")) for receipt,state in operations):
            return
        with self.db:
            status=self.db.execute("SELECT status FROM runs WHERE id=?",(self.run_id,)).fetchone()[0]
            if status=="audit_incomplete":
                self.db.execute("UPDATE runs SET status='active' WHERE id=?",(self.run_id,))
                prior=self.finalized()
                if prior and prior.get("status")=="audit_incomplete":
                    self.db.execute("INSERT INTO recovery_events(run_id,operation_id,kind,payload,created_ns) VALUES(?,?,?,?,?)",
                        (self.run_id,None,"reopened_reconciled_audit",json_bytes(prior).decode(),time.time_ns()))
                    self.db.execute("DELETE FROM finalizations WHERE run_id=?",(self.run_id,))

    def checkpoint(self, round_index, phase, payload):
        """Immutable phase state. Unique worker turn names support resumption."""
        if type(round_index) is not int or round_index<0 or not isinstance(phase,str) or not phase:
            raise ValueError("Invalid checkpoint identity")
        encoded=json_bytes(payload).decode(); hashed=sha256(payload)
        with self.db:
            previous=self.db.execute("SELECT payload,hash FROM checkpoints WHERE run_id=? AND round=? AND phase=?",
                                     (self.run_id,round_index,phase)).fetchone()
            if previous:
                if previous[0]!=encoded or previous[1]!=hashed:
                    raise ValueError("Conflicting immutable checkpoint")
                return json.loads(previous[0])
            self.db.execute("INSERT INTO checkpoints VALUES(?,?,?,?,?,?,?)",
                (self.run_id,round_index,phase,encoded,hashed,json.dumps(self.spent),time.time_ns()))
        return json.loads(encoded)

    def get_checkpoint(self, round_index, phase):
        row=self.db.execute("SELECT payload,hash FROM checkpoints WHERE run_id=? AND round=? AND phase=?",
                            (self.run_id,round_index,phase)).fetchone()
        if row is None: return None
        payload=json.loads(row[0])
        if sha256(payload)!=row[1]: raise AuditIncomplete("Checkpoint content/hash mismatch")
        return payload

    def round_checkpoints(self, round_index):
        result=[]
        for phase,spent,created in self.db.execute("SELECT phase,spent,created_ns FROM checkpoints WHERE run_id=? AND round=? ORDER BY created_ns,rowid",
                                                  (self.run_id,round_index)):
            result.append({"phase":phase,"payload":self.get_checkpoint(round_index,phase),
                           "spent":json.loads(spent),"created_ns":created})
        return result

    def mark_unknown(self, operation_id, reason):
        current=self.operation(operation_id)
        if current is None: raise ValueError("Unknown operation")
        if current["state"] in ("complete","overrun"):
            raise ValueError("A known actual receipt cannot become unknown")
        with self.db:
            self.db.execute("UPDATE operations SET state='unknown',receipt=? WHERE id=?",
                            (json_bytes({"cost": None, "reason": reason}).decode(),operation_id))
            self.db.execute("UPDATE runs SET status='audit_incomplete' WHERE id=?", (self.run_id,))

    def reserve_dispatch(self, round_index, candidate, eligibility, allowance):
        self.assert_reconciled()
        _cost(allowance)
        attempt_id = f"{self.run_id}:{round_index}:execute"
        payload = {"attempt_id":attempt_id, "key":candidate["_key"],
                   "revision":candidate["_revision"], "eligibility":eligibility,
                   "allowance":list(allowance), "candidate":candidate}
        encoded = json_bytes(payload).decode()
        with self.db:
            row = self.db.execute("SELECT payload FROM dispatches WHERE id=?", (attempt_id,)).fetchone()
            if row:
                if row[0] != encoded:
                    raise ValueError("Conflicting dispatch reservation")
                return attempt_id
            if eligibility not in ("probe", "empirical", "retry", "correction"):
                raise ValueError("Dispatch requires an eligible route")
            if eligibility == "probe" and self.db.execute(
                    "SELECT 1 FROM dispatches WHERE run_id=? AND key=?",
                    (self.run_id, candidate["_key"])).fetchone():
                raise ValueError("Cold probe already consumed for this key")
            if any(a>b for a,b in zip(allowance,self.balance)):
                raise BudgetExhausted("Dispatch allowance exceeds remaining balance")
            if eligibility in ("retry", "correction"):
                self.db.execute("INSERT INTO tickets VALUES(?,?)", (self.run_id,candidate["_key"]))
            self.db.execute("INSERT INTO dispatches VALUES(?,?,?,?,?,?,?)", (
                attempt_id,self.run_id,round_index,candidate["_key"],candidate["_revision"],eligibility,encoded))
        return attempt_id

    def records(self):
        records = []
        for raw, expected in self.db.execute(
                "SELECT payload,hash FROM episodes WHERE run_id=? ORDER BY round", (self.run_id,)):
            episode = json.loads(raw)
            if sha256(episode) != expected:
                raise AuditIncomplete("Settled episode content/hash mismatch")
            records.append(episode)
        return records

    def ledger(self):
        return {"dispatches":[json.loads(row[0]) for row in self.db.execute(
                    "SELECT payload FROM dispatches WHERE run_id=? ORDER BY round", (self.run_id,))],
                "spent_recovery":[row[0] for row in self.db.execute("SELECT key FROM tickets WHERE run_id=?", (self.run_id,))],
                "executions":[r for r in self.records() if r.get("execution") is not None]}

    def profiles(self):
        return [json.loads(row[0]) for row in self.db.execute("SELECT payload FROM profiles WHERE run_id=? ORDER BY id", (self.run_id,))]

    def package(self, workspace, relative_paths, score, metadata, expected_hashes=None):
        root = Path(workspace).resolve()
        blobs = {}
        for relative in relative_paths:
            original = root / relative
            source = original.resolve()
            if (Path(relative).is_absolute() or source != original or not source.is_relative_to(root)
                    or not source.is_file() or original.is_symlink()):
                raise ValueError("Artifact escapes workspace or is not a regular file")
            blobs[str(source.relative_to(root))] = file_digest(source)
        if expected_hashes is not None:
            if set(expected_hashes) != set(blobs):
                raise AuditIncomplete("Package membership differs from checked files")
            for name,expected in expected_hashes.items():
                if blobs.get(name)!=expected:
                    raise AuditIncomplete("Artifact bytes changed after their accepting checks")
        if not blobs:
            raise ValueError("Cannot admit an empty package")
        if score is not None and (isinstance(score,bool) or not isinstance(score,(int,float)) or not math.isfinite(score)):
            raise ValueError("Validation score must be finite or null")
        package = {"files":blobs, "validation_score":score, "metadata":metadata}
        artifact_id = sha256(package)
        destination = self.root / "artifacts" / artifact_id
        destination.mkdir(parents=True, exist_ok=True)
        for name, expected in blobs.items():
            target = destination/name
            target.parent.mkdir(parents=True,exist_ok=True)
            if not target.exists():
                # A killed copy must never leave a partial immutable target:
                # resume can reuse complete files and retry unfinished copies.
                fd, temporary = tempfile.mkstemp(prefix=".package-", dir=target.parent)
                os.close(fd)
                try:
                    shutil.copyfile(root/name, temporary)
                    if file_digest(temporary) != expected:
                        raise AuditIncomplete("Immutable package copy failed integrity")
                    os.chmod(temporary, 0o444)
                    with open(temporary, "rb") as stream:
                        os.fsync(stream.fileno())
                    os.replace(temporary, target)
                    directory_fd = os.open(target.parent, os.O_RDONLY)
                    try:
                        os.fsync(directory_fd)
                    finally:
                        os.close(directory_fd)
                finally:
                    if os.path.exists(temporary):
                        os.unlink(temporary)
            if file_digest(target) != expected:
                raise AuditIncomplete("Immutable package copy failed integrity")
        return {"artifact_id":artifact_id, **package}

    def settle(self, episode, package=None, profile=None):
        self.assert_reconciled()
        index = episode["round"]
        encoded = json_bytes(episode).decode()
        with self.db:
            previous = self.db.execute("SELECT hash FROM episodes WHERE run_id=? AND round=?",(self.run_id,index)).fetchone()
            if previous:
                if previous[0] != sha256(episode):
                    raise ValueError("Conflicting duplicate round settlement")
                return
            dispatched = self.db.execute("SELECT id,payload FROM dispatches WHERE run_id=? AND round=?",
                                         (self.run_id,index)).fetchone()
            checks = episode.get("checks",{})
            executed = episode.get("execution") is not None and dispatched is not None
            if package and not (executed and checks.get("CurrentExecution",True) is True
                                and checks.get("PathOK") is True and checks.get("SubmitOK") is True):
                raise ValueError("Acceptance requires this round's dispatched execution and delivery checks")
            if profile and not (package and checks.get("OutOK") is True and episode["execution"]["status"] == "success"):
                raise ValueError("Promotion requires accepted artifact and successful output contract")
            if executed:
                dispatch = json.loads(dispatched[1])
                if any(k in episode and episode[k] != dispatch[k] for k in ("attempt_id", "key", "revision")):
                    raise AuditIncomplete("Execution differs from the reserved dispatch")
                if profile and profile != dispatch["candidate"].get("profile"):
                    raise ValueError("Promotion must use the dispatched Profile")
            if package:
                metadata = package["metadata"]
                expected = {"round":index, "run_id":self.run_id, "attempt_id":dispatched[0], "checks":checks}
                if (any(k in metadata and metadata[k] != v for k,v in expected.items())
                        or episode.get("decision",{}).get("decision") == "Stop"):
                    raise AuditIncomplete("Package does not belong to this execution")
                if "produced_files" in episode["execution"] and not set(
                        episode["execution"]["produced_files"]).intersection(package["files"]):
                    raise AuditIncomplete("Package lacks a current-execution file")
                self._check_package_id(package, package["artifact_id"])
            self.db.execute("INSERT INTO episodes VALUES(?,?,?,?)", (self.run_id,index,encoded,sha256(episode)))
            if package:
                self.db.execute("INSERT OR IGNORE INTO accepted VALUES(?,?,?)",(package["artifact_id"],self.run_id,json_bytes(package).decode()))
            if profile:
                self.db.execute("INSERT OR IGNORE INTO profiles VALUES(?,?,?)",(sha256(profile),self.run_id,json_bytes(profile).decode()))
        self.export()

    @staticmethod
    def _check_package_id(package, identifier):
        content = {k:v for k,v in package.items() if k != "artifact_id"}
        if package.get("artifact_id") != identifier or sha256(content) != identifier:
            raise AuditIncomplete("Accepted package metadata or validation score changed")

    def best_accepted(self):
        packages = []
        for identifier, raw in self.db.execute("SELECT id,payload FROM accepted WHERE run_id=?",(self.run_id,)):
            package = json.loads(raw)
            self._check_package_id(package, identifier)
            packages.append(package)
        def key(p):
            q=p["validation_score"]
            return (q is None, -q if q is not None else 0, p["artifact_id"])
        for package in sorted(packages,key=key):
            for name,expected in package["files"].items():
                path=self.root/"artifacts"/package["artifact_id"]/name
                if path.resolve() != path or not path.is_file() or file_digest(path)!=expected:
                    raise AuditIncomplete("Selected accepted package missing or corrupt")
            return package
        return None

    def export(self):
        records = self.records()
        (self.root/"episodes.jsonl").write_text("".join(json_bytes(r).decode()+"\n" for r in records))
        operations=[{"operation_id":row[0],"role":row[1],"request":json.loads(row[2]),
                     "receipt":json.loads(row[3]) if row[3] else None,"state":row[4]}
                    for row in self.db.execute("SELECT id,role,request,receipt,state FROM operations WHERE run_id=? ORDER BY rowid",(self.run_id,))]
        (self.root/"operations.jsonl").write_text("".join(json_bytes(r).decode()+"\n" for r in operations))

    def finalized(self):
        row=self.db.execute("SELECT payload FROM finalizations WHERE run_id=?",(self.run_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def finalize(self,result):
        sealed=dict(result,run_id=self.run_id,episode_chain_hash=sha256(self.records()))
        cohort=self.db.execute("SELECT value FROM recovery_metadata WHERE key=?",
                               ("validation_cohort:"+self.run_id,)).fetchone()
        if cohort:
            sealed["validation_cohort_hash"]=sha256(json.loads(cohort[0]))
        encoded=json_bytes(sealed).decode()
        with self.db:
            prior=self.db.execute("SELECT payload FROM finalizations WHERE run_id=?",(self.run_id,)).fetchone()
            if prior and prior[0]!=encoded: raise ValueError("A sealed run cannot choose a different result")
            self.db.execute("INSERT OR IGNORE INTO finalizations VALUES(?,?)",(self.run_id,encoded))
            self.db.execute("UPDATE runs SET status=? WHERE id=?",(result["status"],self.run_id))
        atomic_json(self.root/"result.json", sealed)
