# Mixed Precision Planner: Design

Internal design notes for contributors. User-facing usage lives in
`examples/torch/experimental/mixed_precision_planner/README.md`.

Update this file in the same PR whenever you change a contract described here.

## Scope

| Dimension | Supported today |
| --- | --- |
| Hardware | `mi355` |
| Models | Dense `qwen3`, `llama`; dense hybrid `qwen3_5`; MoE `minimax_m3_vl`, `qwen3_5_moe` (routed experts only) |
| Schemes | `native`, `fp8`, `ptpc_fp8`, `mxfp4_fp8`, `mxfp4`, `mxfp8_e4m3` |
| Granularity | `fine` (one decision per Linear or per fused group) |
| Sensitivity | `weight_mse`, `output_fisher`, `logit_kl` |
| Search | `linear_programming` (HiGHS through `scipy.optimize.milp`) |
| Budget scopes | `quantizable`, `searchable` |
| Quality metrics | `ppl` (`hf`, `vllm`), `kl` (`hf`), `gsm8k` (`vllm`); every gate must pass |
| Selection policies | `lowest_effective_bits` |
| Evaluators | `hf`, `vllm` |
| Deployment backends | `no_fusion`, `vllm` |

Everything outside this table is rejected by `MixedPrecisionStrategy` validation. That is intentional:
widen a validator only when the matching implementation lands.

## Pipeline

```text
Strategy ─┐
Model ────┴─> DecisionSpace ─> SensitivityProfile ─> Candidates ─> MixedPrecisionPlan ─> QConfig
              (model)          (model)               (no model)    (evaluator)            (no model)
```

| Stage | Entry point | Output artifact | Needs a model |
| --- | --- | --- | --- |
| Decision Space | `decision_space.build_decision_space` | `decision_space.json` | Yes |
| Sensitivity Profile | `sensitivity_profile.build_sensitivity_profile` | `sensitivity_profile.json` | Yes |
| Search | `search_algorithms.run_search` | `candidates.json` | No |
| Plan Selection | `plan_selection.select_best_plan_with_evaluator` | `mixed_precision_plan.json` | Via evaluator |
| QConfig | `qconfig_builder.build_qconfig` / `compile_qconfig` | `qconfig.json` | Optional (audit) |

`api.MixedPrecisionPlanner` composes the stages; `cli.py` exposes each one as a replayable `quark-cli`
subcommand. New logic belongs in a stage module, not in `api.py` or `cli.py`.

The planner ends at the QConfig. Quantizing, exporting and reloading the selected assignment is Quark's job
(`ModelQuantizer`, `export_safetensors`, `import_model_from_safetensors`); the planner does not wrap them. The
example (`run_planner.py --export [--verify-reload]`) shows that flow.

### Package Layout

| Path | Contents |
| --- | --- |
| `api.py`, `cli.py` | Stage composition and the `quark-cli` adapter; no stage logic |
| `mixed_precision_strategy.py` | The Strategy schema and every extension-point enum |
| `quantizable_modules.py`, `decision_space.py`, `sensitivity_profile.py`, `candidates.py`, `plan_selection.py`, `mixed_precision_plan.py`, `qconfig_builder.py` | One stage each: its builder and its artifact |
| `data.py` | Calibration and eval token manifests, generation prompt manifests |
| `fingerprints.py` | Model identity: structure, state, behavior |
| `kl_divergence.py` | FP64 full-vocabulary KL shared by the `kl` metric and the `logit_kl` method, device- and host-memory checks for cached logits |
| `accounting/` | `cost` (serialized bits per scheme and shape), `budget` (effective bits over a scope) |
| `hardware_capability.py` | Schemes per hardware target and their Quark configs |
| `model_source.py`, `placement.py` | Hub snapshot resolution and multi-GPU placement options |
| `_artifact.py`, `_serialization.py`, `errors.py` | Artifact envelope, strict schemas, error hierarchy |

Every extension point is a package with a `base.py` (the interface) and a registry keyed by its Strategy enum:

| Package | Registry | Strategy field |
| --- | --- | --- |
| `deployment_backends/` | `registry.DEPLOYMENT_BACKENDS` | `deployment_backend.name` |
| `sensitivity_methods/` | `SENSITIVITY_METHODS` | `sensitivity_profile.method` |
| `search_algorithms/` | `SEARCH_ALGORITHMS` | `search.algorithm` |
| `evaluators/` | `base.EVALUATOR_CAPABILITIES`, `factory.create_evaluator` | `plan_selection.evaluator.backend` |
| `quality_metrics/` | `QUALITY_METRICS` | `plan_selection.quality_metrics[].name` |
| `selection_policies/` | `SELECTION_POLICIES` | `plan_selection.selection_policy` |

`evaluators/__init__.py` re-exports only `base`: the backends import quality metrics, which import the evaluator
protocol, so import `evaluators.hf`, `evaluators.vllm` and `evaluators.factory` directly.

## Core Concepts

- **`QuantizableModule`** (`quantizable_modules.py`): one `nn.Linear` with shape, dtype, storage identity, and a
  `ModuleStatus`. Only `SEARCHABLE` modules are decided. The others are fixed `native`: user-excluded,
  storage-aliased (tied weights), forced by deployment fusion, excluded by the `LLMTemplate`, or
  `PREQUANTIZED`. Parameters on one storage must be full aliases or disjoint views; disjoint views (the
  per-expert weights `QuarkExperts` slices out of a fused 3D tensor) are independent modules, and any partial
  overlap is rejected.
- **Pre-quantized modules**: a Linear whose weight is already FP8 in the source checkpoint (HF `FP8Linear`, for
  example the MXFP8 attention of MiniMax-M3 on GPU) gets `PREQUANTIZED`. It is never searched, is left out of
  `total_quantizable_params` and of the fixed-native costs, and is kept as it is.
- **`DecisionUnit`** (`decision_space.py`): the smallest thing that gets one scheme. With `vllm` deployment,
  `q/k/v_proj` and `gate/up_proj` form one unit because vLLM serves them as one fused weight (`fused=True`: one
  concatenated weight, shared scales). vLLM's MiniMax-M3 also folds its sparse-attention `indexer`'s q/k
  projections into the attention's `qkv_proj`, so they join that unit. vLLM's Qwen3.5 stacks the Gated DeltaNet
  input projections `in_proj_qkv/z` into `in_proj_qkvz` and `in_proj_b/a` into `in_proj_ba`, so each pair is one
  fused unit; `out_proj` is its own unit. All routed experts of one MoE layer
  (`<moe>.experts.<i>.<proj>`) also form one unit, because vLLM's FusedMoE applies one scheme to the whole layer
  and ignores the layer if any expert is excluded. A routed-expert unit has `fused=False`: its members share the
  scheme, but every expert keeps its own weight and weight scales, so sensitivity and cost are computed per member
  and summed. Static input scales are the exception: vLLM's FusedMoE keeps one per layer (the max over experts),
  so the planner QConfig can sync them (`calibration.sync_moe_expert_input_amax`, see "Exact QConfig"). If any
  member is not searchable, the whole group is forced native
  (`deployment_backends.constraints.apply_deployment_constraints`). With `no_fusion`, every unit has one member.
  `allowed_schemes` always starts with `native` and only contains schemes Quark can export for every member's
  shape (`accounting.cost.supports_weight_shape`).
- **Candidate sets** (`decision_space.quantization_formats`, `decision_space.module_search_spaces`): a unit
  whose members a `module_search_spaces` rule matches takes that rule's schemes; every other searchable unit
  takes the global `quantization_formats` (the hardware default when omitted). A rule replaces the global set,
  it does not add to it, and it never makes an excluded module searchable. All members of a multi-member unit (a
  fused weight or the routed experts of one MoE layer) must be matched by the same rule or by none, and every
  rule must decide at least one unit (a rule whose modules are all excluded or forced native is an error, not
  dropped; one that also matches some excluded or forced-native modules logs a warning naming them). A module
  matched by two rules is an error even when it is excluded. Shapes still filter a rule's schemes per unit; a
  rule none of whose schemes reaches any of its units is an error, and one that loses a scheme on some units
  logs a warning. Listing `native` with `allow_no_quant: false` is rejected at Strategy load. Without rules
  `supported_schemes` is the global set; with rules it is the union of the sets some unit takes, so an unused
  global set is not listed. The payload's `module_search_spaces` records each rule as applied (patterns,
  resolved schemes, `allow_no_quant`, the `unit_ids` it decides) and is omitted without rules;
  `validate_compatibility` uses it to name the rule whose schemes, `allow_no_quant` or patterns changed, or that
  was added or removed. A rule with `allow_no_quant: false` sets `DecisionUnit.allow_no_quant = False`: `native`
  stays first in `allowed_schemes`, so it is still profiled and costed as the reference, but
  `selectable_schemes` drops it, and search, the minimum feasible budget and `candidates.validate_assignment`
  only use `selectable_schemes`. The Top-K diversity constraint picks its high-impact units only among units
  with more than one selectable scheme, since a fixed unit can never differ between candidates. `allow_no_quant`
  is omitted from the payload when true. `DecisionUnit.fused` is required, so Decision Spaces built before it
  existed must be regenerated.
- **`SensitivityRecord`**: one `(unit, scheme)` pair with a method-neutral `loss`, method-specific
  `diagnostics`, and a `cost`. The profile payload records the `method` and `method_version` that produced
  every record. The profile must cover the full `unit × allowed_scheme` matrix (`_validate_profile_matrix`).
- **Cost**: serialized weight plus scale bits from Quark's pack-shape rules, not a nominal bit width.
- **Budget scope** (`accounting/budget.py`): `quantizable` measures
  `effective_bits = total_bits / total_quantizable_params`, including fixed-native modules at their source dtype.
  `searchable` measures only the members of searchable units: fixed-native storage is not counted and the
  denominator is the searchable parameter count. `quantizable` rejects a Decision Space with `PREQUANTIZED`
  modules, because their storage cannot be priced at a source dtype. Candidates record `budget_scope` and
  `budget_param_count`.
- **Candidate**: a full assignment `module_name -> scheme` for every module in the Decision Space,
  including fixed-native ones. `candidate_id` is the hash of that assignment.
- **Plan**: the quality gates, the baseline measurement of every metric, the evaluated candidates, and the
  selected candidate. A candidate is eligible when it passes every gate; the selection policy picks among the
  eligible ones (`lowest_effective_bits`: the lowest `total_bits`, ties to the lower degradation of the first
  metric).
- **Quality metric** (`quality_metrics/`): measures the baseline and each candidate and turns the pair into a
  degradation that `max_degradation` bounds. `ppl`: relative PPL increase. `kl`: mean full-vocabulary
  `KL(baseline || candidate)` per position, with the natural logarithm (the baseline's own KL is 0; vocabulary
  entries the baseline gives zero probability contribute 0). `gsm8k`: relative drop of greedy few-shot accuracy.
  A Plan records each metric's `MetricResult` (`metric`, `version`, `value`, `count`,
  `details`) and the `degradations` by metric name.
- **Eval inputs**: `ppl` and `kl` share the Wikitext-2 token manifest (`plan_selection.eval_tokens`,
  `eval_tokens.json`). Every chunk starts with the `bos_token` of the tokenizer when it has one
  (`prepended_token_id`): without it MiniMax-M3 scores raw text at PPL ~160-190 instead of ~66, which also amplifies
  backend differences. Generation metrics use a `PromptDataset` (`<metric>_prompts.json`): exact token-id prompts
  and reference answers, starting with the same `bos_token`.

## Artifact Contract

Every stage output is an `_artifact.Artifact` envelope around a typed payload:

- `artifact_id` is the SHA-256 of the semantic content, which excludes `created_at`. Identical inputs
  produce identical ids.
- `input_fingerprints` hash the Strategy sections that affect this stage. `upstream` lists the ids of
  the artifacts this stage consumed.
- On load, the consumer calls `validate_integrity()` and `validate_compatibility(...)`. A mismatch raises
  `ArtifactCompatibilityError`. It never re-computes silently.
- Payloads are frozen dataclasses on `_serialization.StrictSchema`. `from_dict` rejects unknown and
  missing fields, and `__post_init__` validates the payload.
- Model identity is checked at three levels (`fingerprints.py`): `model_fingerprint` (structure),
  `model_state_fingerprint` (weights), and `model_behavior_fingerprint` (model/config class plus config).

Rules when touching artifacts:

1. If a new Strategy field changes a stage's output, add it to that stage's `inputs={...}` in
   `<Artifact>.create`. Otherwise stale artifacts are reused without any error.
2. Validate every new payload field in `__post_init__`.
3. Keep payload ordering deterministic: sorted names, sorted unit ids, and no wall-clock values in
   semantic content.

## Extension Points

### Adding a Sensitivity Method

Files: `mixed_precision_strategy.py` (`SensitivityMethod`), a new module in `sensitivity_methods/` next to
`weight_mse.py`, and `SENSITIVITY_METHODS` in `sensitivity_methods/__init__.py`.
`sensitivity_profile.build_sensitivity_profile` looks the method up in `SENSITIVITY_METHODS`, so it does not
change.

1. Add a `SensitivityMethod` value.
2. Subclass `sensitivity_methods.base.SensitivityMethodImpl`, set `name` and `version`, and implement
   `score(unit: UnitView, scheme) -> UnitScore`.
3. Map the new value to the class in `SENSITIVITY_METHODS`.

Rules:

- One method instance is created per profiling run from a `ProfileContext`. Do model-level setup in
  `__init__`, not once per unit. `ProfileContext.units` lists every unit, so a method that scores all units
  in one pass over the data can do so in `__init__` and look the result up in `score`.
- When `UnitView.unit.fused` is true, the deployment backend serves the members as one weight with shared
  scales; score that fused tensor (`UnitView.fused_weight()`), not the members separately.
- A method that runs the model on data sets `requires_calibration = True`. It then receives the
  calibration tokens in `ProfileContext.calibration_tokens`, validated against the Strategy, and the
  profile records their hash in its input fingerprints. Profiling without tokens fails. Methods without the
  flag never receive tokens, so a token change does not invalidate their profiles.
- The Strategy selects exactly one method (`sensitivity_profile.method`). Losses from different methods
  are not comparable and are never combined; search rejects a profile whose `method` differs from the Strategy.
- Search only consumes `record.loss` and assumes it is **additive across units**: the candidate loss is
  the sum over units. A method that is not additive (for example, joint end-to-end loss) needs a
  different search algorithm, not just a new loss.
- Losses must be finite and non-negative. `diagnostics` holds method-specific values for inspection and
  is ignored by search. Keep losses roughly in `[0, 1]`: search rounds `loss * 1e15` to integers, so much
  smaller values lose precision and much larger ones exceed the solver's exact integer range.
- Bump the class `version` whenever a method's numerical results change. It is recorded in the profile as
  `method_version`.

Built-in methods:

- `weight_mse` (no data): relative weight QDQ error, weighted by each unit's share of the quantizable
  parameters.
- `output_fisher` (calibration tokens): the Fisher-weighted output perturbation
  `sum((dL/dy * (y_q - y)) ** 2)` over the calibration tokens, where `y` is a member's output, `y_q` its output
  with the scheme's weight and input QDQ, and `L` the next-token cross entropy of the unquantized model. It is
  the second-order Taylor expansion of the loss change in `y`, with the diagonal of the empirical Fisher standing
  in for the Hessian; the Fisher is over the layer outputs, not over the weights (as in FIT or SqueezeLLM). One
  forward and backward pass per batch of `sensitivity_profile.batch_size` sequences (default 1) scores every
  pair; each unit is scored with all others unquantized. The loss of a batch is the sum of its per-sequence
  mean losses, so scores do not depend on the batch size, while the per-pass weight QDQ of every member is
  amortized over the batch. A batch size above 1 is rejected when an allowed scheme's input QDQ of a token
  depends on the other tokens of the tensor (`ptpc_fp8`'s dynamic per-channel scale). Pre-quantized Linears
  that stay in the model (HF `FP8Linear`, for example MiniMax-M3's MXFP8 attention and shared experts) run
  kernels without an autograd formula: while scoring they keep their own forward, so the loss is the one of
  the model as loaded and served, and backward returns `dL/dx = dL/dy @ dequant(W)` through them (the weight
  is frozen; their dynamic activation QDQ is straight-through). Pre-quantized modules that are not one Linear
  (HF `FP8Experts`, `FP8GroupedLinear`) are rejected.
  Parameters stay frozen, only member inputs are kept until their output gradient arrives, and raw scores
  are divided by the sum of each unit's largest one (`diagnostics["raw_score"]` keeps the raw value).
  Static input scales (`fp8`, `mxfp4_fp8`) are observed per member over all calibration sequences in a
  forward pass before scoring, as Quark calibration does. Known limitation: they are calibrated on the same
  tokens that are then scored, so the static-scheme error is underestimated (the scale has already seen
  these inputs), most of all for MoE per-expert scales, which come from the few tokens routed to each expert.
  Quark's MXFP4 input QDQ has no CPU path, so
  profiling `mxfp4` needs a GPU (`mxfp8_e4m3` runs on CPU). GPU backward is not bitwise deterministic, so two runs may give different
  profile ids.
- `logit_kl` (calibration tokens): the mean per-token full-vocabulary `KL(native || quantized)` of the
  logits on the calibration tokens, with only this unit quantized: its weights get the `weight_mse` QDQ recipe
  (a fused unit is quantized as one tensor and split back) and its inputs the `output_fisher` input QDQ.
  `__init__` runs the native model once per calibration sequence and keeps its logits in the model's dtype
  (`num_samples * max_length * vocab_size * element_size` bytes: about 2.5 GB for Qwen3 at 16 x 512 BF16
  tokens, 10 GB at 16 x 2048) on the device when they fit in half of its free memory, else in host memory (it
  fails before caching when they fit in neither). Host memory moves the logits back to the device in every
  score, about 4x slower on Qwen3-0.6B (3.4 s instead of 0.9 s per score on MI250X). In the same pass it observes the
  static input scales over all calibration tokens. They are then scored on the same tokens, the same known
  limitation as `output_fisher`, and profiling `mxfp4` needs a GPU. Each quantized `score()` runs one forward per
  sequence, so profiling costs `num_samples * (1 + quantized unit-scheme pairs)` forwards. The weights are swapped
  in place and the input QDQ hooks removed after every score, also on error. The KL is
  `kl_divergence.position_kl` (FP64), the same as the `kl` quality metric.

### Adding a Search Algorithm

Files: `mixed_precision_strategy.py` (`SearchAlgorithm`, `SearchConfig`), a new module in `search_algorithms/`
next to `linear_programming.py`, and `SEARCH_ALGORITHMS` in `search_algorithms/__init__.py`. `run_search` looks
the algorithm up in `SEARCH_ALGORITHMS`, so `api` does not change.

- Subclass `search_algorithms.base.SearchAlgorithmImpl`, set `name`, and implement
  `search(DecisionSpace, SensitivityProfile, MixedPrecisionStrategy) -> Candidates`.
  Search **must not** touch the model or run inference. Everything it needs is in the profile.
- Reuse the existing budget and cost accounting instead of re-implementing it.
- Output must satisfy `CandidatesPayload` validation: every candidate is within budget, ranks are
  contiguous, ids are unique, and the recorded diversity constraint holds. Results must be deterministic
  for a fixed `seed`. `linear_programming` does not use the seed: HiGHS is deterministic and
  `scipy.optimize.milp` exposes no random seed.
- `CandidatesPayload.solver_name` currently only accepts `"scipy_highs"`. Widen it together with the new
  algorithm.
- Put algorithm-specific knobs under `SearchConfig`, so they are fingerprinted into `candidates.json`.

### Adding an Evaluator Backend

Files: a new module under `evaluators/`, `mixed_precision_strategy.py` (`EvaluatorBackend`),
`evaluators.base.EVALUATOR_CAPABILITIES`, `evaluators.factory.create_evaluator`.

- Implement the `evaluators.base.CandidateEvaluator` protocol: `descriptor`, `capabilities`, `baseline()`,
  `candidate(...)`, and `close`. `baseline()` and `candidate()` are context managers that yield the model with the
  baseline or one candidate applied (`MetricRuntime`, or `AppliedCandidate` with its audit) and restore
  isolation on exit. The evaluator does not compute metrics; quality metrics call the runtime's primitives.
- Declare the primitives the runtime implements in `EVALUATOR_CAPABILITIES` (`prompt_logprobs`,
  `full_vocab_logits`, `generate`); Strategy load rejects a metric whose primitives the backend lacks. Raise
  `EvaluatorUnavailableError` from a primitive outside the capabilities.
- `descriptor.backend` must match the Strategy and `descriptor.protocol` must be `evaluators.base.EVALUATOR_PROTOCOL`.
  Bump `implementation_version` when the measurement changes, and the protocol when the primitives' semantics do.
- `baseline()` and `candidate()` must release their runtime on exit (`release()`): a caller may keep the runtime,
  and it must neither keep the model alive nor measure whatever the engine holds next.
- `close()` must free the model or engine explicitly (vLLM: shut down the engine core and its TP workers) instead of
  waiting for garbage collection.
- `candidate()` must apply exactly the given `QConfig` and yield a `RuntimeQConfigAudit` that proves it: the
  assignment hash, the calibration token counts, and the resolved quantized/native targets. `plan_selection`
  cross-checks every field.
- Primitives take exact token ids and never encode text again.
- Error semantics: raise `CandidateQuantizationError` or `CandidateEvaluationError` for a per-candidate
  failure, which is recorded and skipped. Any other exception aborts selection. Use
  `EvaluatorStateError` when the runtime can no longer guarantee isolation between candidates.
- No automatic fallback to another backend.
- `evaluators.factory.create_evaluator` loads the HF model once more to check that the checkpoint vLLM reads has the
  profiled fingerprints. A caller that profiled the model from the same resolved checkpoint directory earlier in the
  same process may build `VllmEvaluator` directly from the profile's fingerprints instead
  (`examples/.../minimax_m3/run_minimax_m3_planner.py`, because a second in-process load of MiniMax-M3 is not robust). Any other
  caller goes through `create_evaluator`.

### Adding a Quality Metric

Files: `mixed_precision_strategy.py` (`QualityMetricName`), a new module in `quality_metrics/` next to `ppl.py`,
and `QUALITY_METRICS` in `quality_metrics/__init__.py`. `plan_selection` looks metrics up in `QUALITY_METRICS`,
so it does not change.

1. Add a `QualityMetricName` value.
2. Subclass `quality_metrics.base.QualityMetricImpl`: set `name`, `version`, `requires` (the runtime primitives
   it calls), and `options_schema` when it has options; implement `measure` and `degradation`.
3. Map the new value to the class in `QUALITY_METRICS`.

Rules:

- The Strategy lists metrics in `plan_selection.quality_metrics`, each with `max_degradation` and `options`.
  `options` is validated by the metric's `options_schema` at Strategy load and is fingerprinted with
  `plan_selection`. A metric appears at most once.
- One instance runs a whole selection: `measure_baseline` (defaults to `measure`) runs first on the
  unquantized model, then `measure` runs once per candidate. Keep cross-candidate state (the KL teacher) on the
  instance. Every candidate must score the same `count` as the baseline.
- `degradation(baseline, result)` must be deterministic, finite, and larger when worse; the Plan payload
  recomputes it on load.
- A metric that needs its own data sets `uses_prompts = True` and implements `materialize_prompts` and
  `validate_prompts`. Its `PromptDataset` hash is recorded in the Plan (`prompt_hashes`) and its inputs.
- Bump `version` whenever the metric's numbers change for the same inputs.
- `kl` keeps the teacher's logits in host memory in the runtime's dtype: `num_chunks * max_length * vocab_size *
  element_size` bytes (about 0.8 GB per 2048-token BF16 chunk for a 200k vocabulary). The log-softmax of both and the
  vocabulary sum run in FP64 (`kl_divergence.position_kl`): in FP32 their rounding is as large as a small KL and
  can reverse two close candidates. `gsm8k` reuses the scorer in
  `quark/experimental/torch/mix_precision/eval.py` (lm-evaluation-harness flexible-extract); a few hundred
  questions have a binomial standard error of a few percent, so size `max_degradation` accordingly.

### Adding a Selection Policy

Files: `mixed_precision_strategy.py` (`SelectionPolicyName`), a new module in `selection_policies/` next to
`lowest_effective_bits.py`, and `SELECTION_POLICIES` in `selection_policies/__init__.py`. Subclass
`selection_policies.base.SelectionPolicy` and implement a deterministic `select(eligible, quality_metrics)`. A policy only chooses among candidates that already pass every gate.

### Adding a Deployment Backend

Files: `mixed_precision_strategy.py` (`DeploymentBackendName`), a new module in `deployment_backends/` next to
`vllm.py`, and `DEPLOYMENT_BACKENDS` in `deployment_backends/registry.py`.
`deployment_backends.constraints.apply_deployment_constraints` looks the backend up in `DEPLOYMENT_BACKENDS`, so
it does not change. Planned backends:

- SGLang: its Quark loader fuses QKV and gate/up and uses one scheme per FusedMoE layer like vLLM, so it can
  likely reuse the vLLM rules. It can also fuse shared experts into the routed-expert FusedMoE.
- ATOM: derived from `nano-vllm`; likely shares the vLLM rules.
- llama.cpp: no QKV or gate/up fusion, but the routed experts of one layer are one tensor per projection
  (`ffn_{gate,up,down}_exps`), so each (layer, projection) shares one scheme. Needs GGUF schemes and a
  non-MI355 hardware target.

Verify each runtime's model code before reusing the rules of another backend.

1. Add a `DeploymentBackendName` value.
2. Subclass `deployment_backends.base.DeploymentBackend` and implement
   `build_groups(modules) -> tuple[DeploymentGroup, ...]`.
3. Map the new value to the class in `DEPLOYMENT_BACKENDS`.

Rules:

- A group is the set of modules the runtime must serve with one scheme. Every module belongs to exactly one
  group, groups are sorted by `unit_id`, and members are sorted.
- Set `fused=True` only when the runtime serves the members as one concatenated weight with shared scales.
  Members that only share the scheme (routed experts) are `fused=False`.
- Derive the rules from the runtime's model code, not from another runtime. Reuse the rules of an existing
  backend only after checking that they match.
- Changing how a backend groups modules changes the Decision Space of existing strategies; old artifacts are
  then rejected.

### Adding a Scheme, Hardware Target, or Model Type

Files: `hardware_capability.py`, and possibly `accounting/cost.py`.

- Scheme configs come from `LLMTemplate.get(model_type).get_config(scheme)`. Register a new scheme in the
  Quark template system first. Do not hand-build a `QLayerConfig` here.
- A new hardware target means a new `HardwareTarget` value plus its scheme list in
  `get_supported_schemes` and `validate_requested_schemes`.
- Check that `calculate_weight_storage` produces the true serialized size for the new format, and that
  `supports_weight_shape` covers its shape constraints.
- A new model type needs an `LLMTemplate` and an entry in `hardware_capability._SUPPORTED_MODEL_TYPES`.
- MoE models are supported when `preprocess_for_quantization` turns their routed experts into
  `<moe>.experts.<i>.<proj>` Linears (`QuarkExperts`); the vLLM backend then groups each layer's experts into
  one unit. Check that the model's vLLM implementation matches the rules in
  `deployment_backends/vllm.py`. Routed experts that get a static input scheme must also match Quark's
  `MOE_EXPERT_INPUT_QUANTIZER_PATTERN` (`<...>.mlp.experts.<i>.<proj>`), or `audit_qconfig` rejects a synced
  QConfig, because `sync_moe_expert_input_amax` would not sync them.
  Hybrid models need a Decision Unit rule for every searchable projection of their non-standard layers.
  `qwen3_5` (Gated DeltaNet linear attention and full attention) searches both attention kinds with the Gated
  DeltaNet fusions above. `qwen3_5_moe` is the same hybrid, but its `LLMTemplate` excludes both attention kinds,
  the shared experts, the routers and the vision tower, so only its routed experts are searched. Another hybrid
  (for example `qwen3_next`, whose checkpoint already stores `in_proj_qkvz` and `in_proj_ba` fused) needs its vLLM
  implementation checked against `deployment_backends/vllm.py` first.

## Hard Constraints (Do Not Break)

- **Exact QConfig**: `layer_quant_config` keys are exact module names (no globs), `global_quant_config`
  is empty, and `native` modules go to `exclude`. `qconfig_builder.audit_qconfig` enforces this. Do not
  add a global or layer-type fallback. `build_qconfig` also sets Quark's `sync_moe_expert_input_amax` from the
  Strategy field `calibration.sync_moe_expert_input_amax` (default `false`, as in Quark; every caller passes it
  explicitly): after calibration Quark gives every routed expert of one MoE layer the max calibrated input `amax` per
  projection. Quark's own `QConfig.to_dict` does not serialize the flag and is not changed; the planner adds it
  (`qconfig_builder.qconfig_to_dict` / `qconfig_from_dict`, written only when set), so `qconfig.json` and the QConfig
  hash carry it, and the Plan fingerprints the Strategy field. The exported `config.json` does not: the synced scales
  are already in the exported weights. When it is set, `audit_qconfig` rejects a routed expert the sync
  cannot cover (name not matched, asymmetric static input). The Strategy rejects the field unless
  `deployment_backend.name` is `vllm`: with `no_fusion` every expert is its own unit and may get its own scheme,
  but Quark syncs by name across all experts of a layer. The planner never turns the field on by itself and
  does not reject a Strategy that leaves it off: set it when the HF evaluator selects a Plan with static-input
  routed experts for vLLM. The vLLM evaluator shares the scale per layer itself and needs no field. Per-expert
  static scales are calibrated on only the tokens routed to each expert, clip at evaluation and make the HF
  evaluator overstate the error of `fp8`/`mxfp4_fp8` (Qwen3.5-35B-A3B, all-W4A8 routed experts: +3.7% PPL per
  expert against +0.9% synced; the vLLM evaluator measures +1.0%). Dense models and dynamic or weight-only schemes
  are unchanged.
- **Hash chain**: a plan's QConfig hash must match the evaluated one (`api.build_qconfig*`). If you change
  how a QConfig is built, old plans are expected to fail.
- **Fail loudly**: use the `errors.py` hierarchy and never fall back silently (to another evaluator,
  scheme, or budget).
- **One device type**: all Linear weights must share one device type (`cuda` or `cpu`;
  `decision_space.linear_weight_device_type`). An HF model may be sharded over several GPUs
  (`--multi-gpu`), but mixed GPU/CPU or offloaded `meta` weights are rejected.
- **vLLM tensor parallelism**: the vLLM evaluator accepts `tensor_parallel_size > 1` only when every scheme the
  candidates assign is TP-invariant (MX formats with E8M0 block scales for weights and activations) and every searchable
  member's input dimension is a multiple of `group_size * tensor_parallel_size`
  (`evaluators.vllm.validate_vllm_tensor_parallel`). Per-tensor and per-channel scales would be computed per
  shard and no longer match the exported model. TP-invariant scales do not make PPL TP-invariant: the BF16
  all-reduce order changes with TP, and 4-bit activation quantization amplifies that noise. On Qwen3-0.6B-Base
  (Wikitext-2, 8 x 2048 tokens, two attention backends), TP=2 against TP=1 moved the baseline by up to 0.02%,
  `mxfp4_weight_only` by up to 0.06% and `mxfp4` (W4A4) by 0.5% to 0.8%. Measure the baseline and every
  candidate of one plan at the same TP and attention backend, and keep `max_degradation` well above that noise.
- **vLLM runtime QConfig**: the evaluator excludes every runtime-quantizable module that is not a quantized
  target by exact name. The fake-quant worker widens routed-expert rules to `*experts*`, which would otherwise
  also quantize shared experts and pre-quantized modules. HF -> vLLM name differences that the
  `layers.`-relative match cannot resolve go into `evaluators.vllm._RUNTIME_SUFFIX_ALIASES` per model type. The
  worker also turns any excluded shared-expert module into a global `*shared_expert*` exclude, so the vLLM
  evaluator rejects a Decision Space with searchable shared experts; exclude them.
- **No export in the planner**: the last artifact is `qconfig.json`. Do not add quantization, export or reload
  of the final model here; extend Quark or the example instead.
- **Isolation**: nothing under `quark/torch/` (core) may import from this package. Reuse core Quark
  APIs (`ModelQuantizer`, `LLMTemplate`, pack methods) rather than copying them.

## Testing

- Tests live in `test/test_for_torch/experimental/mixed_precision_planner/`. Prefer tiny models and fake
  runtimes where possible (see `test_vllm_evaluator.py` for an evaluator fake).
- For a new extension, consider covering Strategy validation and an artifact round-trip
  (`save` -> `load` -> `validate_compatibility`).
