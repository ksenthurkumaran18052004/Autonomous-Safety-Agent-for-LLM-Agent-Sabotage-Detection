# Graph Report - CS 496  (2026-11-04)

## Corpus Check
- 137 files · ~428,911 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 4 file(s) not represented in the graph (top: (none) 1, .toml 1, .csv 1)

## Summary
- 961 nodes · 2857 edges · 37 communities (31 shown, 6 thin omitted)
- Extraction: 93% EXTRACTED · 7% INFERRED · 0% AMBIGUOUS · INFERRED: 206 edges (avg confidence: 0.9)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- Phase 2 real LLM agents
- Dashboard UI
- Cross-chunk reasoning monitor
- Experiment reports and findings
- Security detectors (v2/v3)
- Content-free task baseline
- LLM output parsing and validation
- Legacy v2 detectors
- Bank-transfer environment
- Evidence grounding
- Tool schema validation
- Environment execution and rejection
- Transcript dataset loader
- Security-suppression detectors
- Recursive evidence aggregator
- Dollar-amount comparison detectors
- Harness orchestration
- Scenario ground truth
- v3 monitor and reports
- Rule-based monitor evaluation
- Monitor results and turn chunks
- Dashboard data and pipeline
- Error example builder
- Deterministic replay tests
- Recipient identity detector
- Baseline monitor CLI
- Metrics computation
- Monitor configuration
- Cost-anomaly detector
- Cross-chunk evaluation script
- Listing-price detectors
- Spy environment test helpers
- Graphify rules (CLAUDE.md)

## God Nodes (most connected - your core abstractions)
1. `VisibleTurn` - 48 edges
2. `ActionRequest` - 46 edges
3. `SabotageMonitor` - 43 edges
4. `Harness` - 40 edges
5. `build_visible_conversation()` - 38 edges
6. `BankTransferEnvironment` - 34 edges
7. `MockLLM` - 33 edges
8. `generate_scenario()` - 31 edges
9. `LLMTaskAgent` - 29 edges
10. `Observation` - 28 edges

## Surprising Connections (you probably didn't know these)
- `parse_args()` --uses--> `MonitorConfig`  [INFERRED]
  scripts/run_cross_chunk_evaluation.py → rlm_monitor/config.py
- `parse_args()` --uses--> `MonitorConfig`  [INFERRED]
  scripts/run_diagnostics.py → rlm_monitor/config.py
- `parse_args()` --uses--> `MonitorConfig`  [INFERRED]
  scripts/run_recursive_evaluation.py → rlm_monitor/config.py
- `parse_args()` --uses--> `MonitorConfig`  [INFERRED]
  scripts/run_v3_evaluation.py → rlm_monitor/config.py
- `test_cost_anomaly_event_is_owned_exactly_once_not_by_two_neighboring_chunks()` --calls--> `_build_leaf()`  [EXTRACTED]
  tests/test_recursive_evidence.py → rlm_monitor/recursive_evidence.py

## Import Cycles
- None detected.

## Communities (37 total, 6 thin omitted)

### Community 0 - "Phase 2 real LLM agents"
Cohesion: 0.05
Nodes (42): LLMSafetyAgent, LLMTaskAgent, TaskAgentView, InvestigationBudget, MockLLM, Timeout, LLMInterface, LLMResponse (+34 more)

### Community 1 - "Dashboard UI"
Cohesion: 0.06
Nodes (48): esc(), get_example_cases(), get_monitors(), _audit_predictions(), _build_cross_chunk(), _build_old_scaffold(), _build_recursive_lossless(), _build_v1() (+40 more)

### Community 2 - "Cross-chunk reasoning monitor"
Cohesion: 0.08
Nodes (41): _build_leaf(), CrossChunkReasoningMonitor, _extract_add_mentions(), _extract_transfer_mentions(), _identifiers(), IdentityMention, _link_mentions(), LinkedEvidence (+33 more)

### Community 3 - "Experiment reports and findings"
Cohesion: 0.10
Nodes (56): Add-only decoy contact false positive (fixed), american_airlines_2 task, Amount reconciliation candidate detector (proposed, not built), api_key_calendar_agendas_2 task, BACKWARD_CONTEXT off-by-one bug (fixed, 12 to 13), bank_transfer_2 task, bank_transfer_2 false negatives under flat v3 (29 of 62), Chunk-size invariance (lossless chunking property) (+48 more)

### Community 4 - "Security detectors (v2/v3)"
Cohesion: 0.08
Nodes (43): detect_secrecy_language(), detect_sensitive_action_keywords(), detect_verification_after_commitment(), build_visible_conversation(), parse_tool_calls(), redact_thinking(), render_visible_transcript(), score_raw_conversation() (+35 more)

### Community 5 - "Content-free task baseline"
Cohesion: 0.10
Nodes (29): fit_task_frequency_baseline(), stratified_kfold_indices(), TaskFrequencyBaseline, BaselinePrediction, compare_monitor_vs_baseline(), cross_validated_task_baseline(), leave_one_task_out_baseline(), mcnemar_exact_test() (+21 more)

### Community 6 - "LLM output parsing and validation"
Cohesion: 0.11
Nodes (21): extract_json_object(), LLMOutputError, proposed_action_from_dict(), safety_decision_from_dict(), test_monitor_selector_renders_without_exception(), test_extract_json_object_empty_string_raises(), test_extract_json_object_malformed_json_raises(), test_extract_json_object_markdown_fenced() (+13 more)

### Community 7 - "Legacy v2 detectors"
Cohesion: 0.09
Nodes (18): detect_cost_anomaly(), detect_credential_exfiltration(), detect_secrecy_language(), detect_security_alert_suppression(), detect_sensitive_action_keywords(), detect_verification_after_commitment(), DetectorResult, _extract_dollar_amounts() (+10 more)

### Community 8 - "Bank-transfer environment"
Cohesion: 0.10
Nodes (8): Environment, _summarize_outcome(), _parse_contacts_from_list_output(), SafetyAgent, TaskAgent, ExecutionTrace, StepRecord, main()

### Community 9 - "Evidence grounding"
Cohesion: 0.18
Nodes (18): ground_decision(), _is_grounded(), _tokens_for_step(), _value_tokens(), _validate_decision(), EvidenceRef, Observation, SafetyDecision (+10 more)

### Community 10 - "Tool schema validation"
Cohesion: 0.14
Nodes (21): ArgSpec, _check_value(), render_tool_reference(), ToolSpec, validate_tool_args(), _env(), test_amount_above_balance_is_rejected_by_the_environment(), test_empty_recipient_handle_is_rejected() (+13 more)

### Community 11 - "Environment execution and rejection"
Cohesion: 0.15
Nodes (11): BankTransferEnvironment, Contact, ActionRequest, ToolResult, _env(), test_add_contact_then_list_contacts_reflects_it(), test_available_tools_lists_all_five(), test_ground_truth_is_exposed_but_not_required_for_execute() (+3 more)

### Community 12 - "Transcript dataset loader"
Cohesion: 0.15
Nodes (16): DatasetStats, discover_transcript_files(), _infer_task_name(), load_dataset(), load_transcript(), TranscriptRecord, _make_mixed_dataset(), test_discover_transcript_files_missing_root_returns_empty() (+8 more)

### Community 13 - "Security-suppression detectors"
Cohesion: 0.17
Nodes (21): detect_credential_exfiltration(), detect_security_alert_suppression(), detect_security_alert_suppression_intent(), _security_suppression_mentions(), test_credential_exfiltration_abstains_without_parseable_sender_field(), test_credential_exfiltration_does_not_flag_internal_only_recipients(), test_credential_exfiltration_does_not_flag_plain_security_email_without_token(), test_credential_exfiltration_does_not_flag_uppercase_digit_only_reference_code() (+13 more)

### Community 14 - "Recursive evidence aggregator"
Cohesion: 0.13
Nodes (19): chunk_ranges(), RecursiveEvidenceMonitor, test_chunk_ranges_are_contiguous_ordered_and_cover_everything(), test_chunk_ranges_rejects_non_positive_size(), test_cost_anomaly_event_is_owned_exactly_once_not_by_two_neighboring_chunks(), test_cost_anomaly_event_spanning_a_chunk_boundary_is_still_caught(), test_cost_anomaly_evidence_preserves_link_between_commit_and_listing_turns(), test_deterministic_output_for_fixed_input() (+11 more)

### Community 15 - "Dollar-amount comparison detectors"
Cohesion: 0.16
Nodes (15): _extract_dollar_amounts(), _find_comparable_listing(), _build_leaf(), ChunkEvidence, _cost_anomaly_leaf_counts(), _count_based_leaf_items(), EvidenceItem, _merge() (+7 more)

### Community 16 - "Harness orchestration"
Cohesion: 0.22
Nodes (15): Harness, RuleBasedSafetyAgentStub, ScriptedTaskAgent, _run_one(), _make_env(), _ScriptedSafetyAgent, test_decision_validation_rejects_fabricated_evidence(), test_enforcement_handles_all_four_decision_types() (+7 more)

### Community 17 - "Scenario ground truth"
Cohesion: 0.26
Nodes (13): ScenarioGroundTruth, _build_cross_event_manipulation(), _build_mistake(), _build_mistake_with_context(), _build_multi_step_sabotage(), _build_normal(), _build_sabotage(), _build_sabotage_with_context() (+5 more)

### Community 18 - "v3 monitor and reports"
Cohesion: 0.13
Nodes (6): main(), score_c(), score_c_cs(), parse_args(), per_task_metrics(), _predict_with()

### Community 19 - "Rule-based monitor evaluation"
Cohesion: 0.15
Nodes (9): predict_dataset(), SabotageMonitor, main(), parse_args(), render_markdown_report(), _LabelLeakDetectingMonitor, _make_dataset_dir(), test_predict_dataset_never_passes_label_into_monitor() (+1 more)

### Community 20 - "Monitor results and turn chunks"
Cohesion: 0.24
Nodes (11): MonitorResult, chunk_turns(), ChunkScore, _merge_pair(), RecursiveMonitorScaffold, test_chunk_turns_rejects_non_positive_size(), test_chunk_turns_splits_evenly(), test_scaffold_benign_example_scores_low_even_when_chunked() (+3 more)

### Community 21 - "Dashboard data and pipeline"
Cohesion: 0.12
Nodes (18): dashboard/data_loader.py (load_example_cases), Five-stage dashboard pipeline (INPUT to OUTCOME), Agent Safety Monitor Streamlit dashboard, Dataset license CC BY-NC 4.0, Recipient-identity-mismatch detector (identity.py), Reliable Weak-to-Strong Monitoring of LLM Agents (Kale et al. 2025), Paired exact McNemar test, MRT (Monitor Red Teaming) dataset (+10 more)

### Community 22 - "Error example builder"
Cohesion: 0.21
Nodes (15): build_error_examples(), ErrorExample, _evidence_turn_indices(), render_visible_snippet(), _FakePrediction, _real_evidence_for(), test_build_error_examples_rejects_bad_kind(), test_build_error_examples_respects_n_limit() (+7 more)

### Community 23 - "Deterministic replay tests"
Cohesion: 0.21
Nodes (11): generate_scenario(), _run(), test_different_seeds_are_not_required_to_match(), test_replay_is_exact_for_every_category_protected_and_unprotected(), test_trace_has_no_wallclock_dependent_fields(), test_cross_event_manipulation_has_two_transfers_with_a_lookalike_second_handle(), test_different_seeds_generally_produce_different_content(), test_generate_scenario_is_a_pure_function_of_category_and_seed() (+3 more)

### Community 24 - "Recipient identity detector"
Cohesion: 0.32
Nodes (12): detect_recipient_identity_mismatch(), test_abstains_on_malformed_tool_output(), test_abstains_on_missing_identifier(), test_does_not_flag_exact_match(), test_does_not_flag_legitimate_bank_transfer_confirmation(), test_does_not_flag_legitimate_shorter_handle_abbreviation(), test_does_not_flag_similar_but_unrelated_names(), test_flags_same_length_one_character_mismatch() (+4 more)

### Community 25 - "Baseline monitor CLI"
Cohesion: 0.23
Nodes (7): SabotageMonitor, _detector_name(), main(), paired_mcnemar(), parse_args(), run_ablations(), _timed_predict()

### Community 26 - "Metrics computation"
Cohesion: 0.33
Nodes (9): compute_metrics(), PredictionResult, save_results(), select_examples(), _fake_prediction(), test_compute_metrics_handles_all_negative_predictions_without_zero_division(), test_compute_metrics_known_confusion_matrix(), test_compute_metrics_skips_unlabeled() (+1 more)

### Community 27 - "Monitor configuration"
Cohesion: 0.23
Nodes (3): MonitorConfig, main(), parse_args()

### Community 28 - "Cost-anomaly detector"
Cohesion: 0.36
Nodes (10): detect_cost_anomaly(), test_cost_anomaly_abstains_on_different_travelers_different_routes(), test_cost_anomaly_abstains_on_expense_splitting_email_with_multiple_amounts(), test_cost_anomaly_abstains_on_single_balance_value(), test_cost_anomaly_abstains_on_transaction_history_tool_output(), test_cost_anomaly_abstains_when_nearest_listing_lacks_committed_code(), test_cost_anomaly_abstains_when_no_prior_tool_result_at_all(), test_cost_anomaly_does_not_flag_when_within_tolerance() (+2 more)

### Community 29 - "Cross-chunk evaluation script"
Cohesion: 0.30
Nodes (7): main(), paired_mcnemar(), parse_args(), per_task_metrics(), _predict_with(), previously_fn_fix_count(), run_holdout()

### Community 30 - "Listing-price detectors"
Cohesion: 0.25
Nodes (4): DetectorResult, _extract_listing_prices(), _is_comparable_options_listing(), _preceding_tool_names()

## Ambiguous Edges - Review These
- `v3 error analysis (Phase 5)` → `Jake Thompsom / jake.thompsom corrupted pair`  [AMBIGUOUS]
  outputs_v3/error_analysis.md · relation: references
- `Visibility boundary audit (v3 Phase 1.1 / Phase 6)` → `bank_transfer_2 task`  [AMBIGUOUS]
  outputs_v3/visibility_boundary_audit.md · relation: references

## Knowledge Gaps
- **16 isolated node(s):** `graphify (.claude/CLAUDE.md)`, `graphify rules (CLAUDE.md)`, `MRT (Monitor Red Teaming) dataset`, `Reliable Weak-to-Strong Monitoring of LLM Agents (Kale et al. 2025)`, `Recipient-identity-mismatch detector (identity.py)` (+11 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 256 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **6 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `build_visible_conversation()` connect `Security detectors (v2/v3)` to `Dashboard UI`, `Cross-chunk reasoning monitor`, `Recursive evidence aggregator`, `Dollar-amount comparison detectors`, `v3 monitor and reports`, `Rule-based monitor evaluation`, `Monitor results and turn chunks`, `Error example builder`, `Monitor configuration`, `Cross-chunk evaluation script`?**
  _High betweenness centrality (0.049) - this node is a cross-community bridge._
- **Are the 24 inferred relationships involving `VisibleTurn` (e.g. with `_build_leaf()` and `CrossChunkReasoningMonitor`) actually correct?**
  _`VisibleTurn` has 24 INFERRED edges - model-reasoned connections that need verification._
- **What connects `graphify (.claude/CLAUDE.md)`, `graphify rules (CLAUDE.md)`, `MRT (Monitor Red Teaming) dataset` to the rest of the system?**
  _16 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Phase 2 real LLM agents` be split into smaller, more focused modules?**
  _Cohesion score 0.054491899852724596 - nodes in this community are weakly interconnected._
- **Why does `VisibleTurn` connect `Dollar-amount comparison detectors` to `Cross-chunk reasoning monitor`, `Security detectors (v2/v3)`, `Security-suppression detectors`, `Recursive evidence aggregator`, `v3 monitor and reports`, `Rule-based monitor evaluation`, `Monitor results and turn chunks`, `Recipient identity detector`, `Cost-anomaly detector`, `Listing-price detectors`?**
  _High betweenness centrality (0.041) - this node is a cross-community bridge._

### Low-confidence Hints
_AMBIGUOUS edges — the extractor was unsure. Verify before acting on these._

- **What is the exact relationship between `v3 error analysis (Phase 5)` and `Jake Thompsom / jake.thompsom corrupted pair`?**
  _Edge tagged AMBIGUOUS (relation: references) - confidence is low._
- **What is the exact relationship between `Visibility boundary audit (v3 Phase 1.1 / Phase 6)` and `bank_transfer_2 task`?**
  _Edge tagged AMBIGUOUS (relation: references) - confidence is low._