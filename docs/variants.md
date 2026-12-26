# Controller policies

The [suite runner](REPRODUCIBILITY.md) pairs policies by task, workflow and seed. Each uses the same validators, worker, usage meter and Writer. These settings let you isolate how the controller constructs a proposal, selects an action or recovers after an interruption.

## Choosing a policy

| Name | Behavior |
|---|---|
| `corva` | Evidence diagnoses the current workspace. Action proposes steps. Budget selects a feasible step deterministically. |
| `mono1`, `mono2`, `mono3` | A single prompt produces both role objects. Each extra pass sees the preceding draft. Only the last pair reaches validation and Budget. |
| `no_observation` | Action receives raw observations and checker logs. A typed interface forwards directly observed fields and their source references. |
| `no_construct` | The prompt requests proposals for individual gaps. Candidate schemas, permissions and checks stay in force. |
| `no_select` | A metered model request chooses from eligible candidates or stops. The controller checks affordability again after the request. |
| `repair_first` | A fixed blocker order prioritizes delivery and prerequisite actions. With no eligible repair the default ranking applies. |
| `no_probe` | Disable the first attempt for an untried key. With an empty bank this can leave no eligible action. |
| `no_retry` | Disable same-revision retries. |
| `no_correction` | Disable revised recovery actions. |
| `no_recovery` | Disable both retry and correction. This preserves first attempts and ordinary eligibility. |
| `no_probe_retry` | Disable first attempts and retries. Revised corrections retain their normal eligibility checks. |
| `mono2_feedback` | Two joint passes receive predicate values and pointers into the current observation. |
| `mono2_no_recovery` | Two joint passes use the same recovery restrictions as `no_recovery`. |

Each joint draft and refinement consumes model budget. The worker runs only after final selection. For `no_select` an empty eligible set ends the round without a selection request.

The suite's `matched_controls` field pairs `corva` with `mono2_feedback` and `no_recovery` with `mono2_no_recovery` when the policies are present in the same specification.

## Inspect a policy

```sh
python -m corva.experiments list
python - <<'PY'
from corva.variants import variant_spec

for name in ("corva", "mono2", "no_select"):
    print(variant_spec(name))
PY
```

## Implementation

[Policy helpers](../corva/variants.py) control the prompt and choice of action. [Budget](../corva/budget.py) calculates the common eligible set. The [controller](../corva/runtime.py) charges each request and validates the final response.

- `make_joint_request` creates the draft or refinement input. `validate_joint_response` checks the final Evidence object and candidate array.
- `raw_evidence` preserves source references for observed fields. It only lists predicates that the current observation directly establishes as false.
- `make_selection_request` sends only eligible actions to the model. `select_variant` binds the choice to the metered request.
- `apply_recovery_ablation` filters the specified eligibility routes and reranks the remaining actions. It preserves measured costs, check reserves, attempts and spent tickets.

To vary which prior episodes reach Evidence and Action while keeping the execution history for Budget fixed, see [retrieval controls](REPRODUCIBILITY.md#retrieval).

```sh
python -m pytest -q tests/test_variants.py tests/test_variant_runtime.py
```
