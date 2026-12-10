//! Track S 5-gate evaluation and calibration harness for `healthcare-fhir-v1` (`publish = false`).

use std::collections::BTreeSet;

use keel_core::fhir::{FhirDocType, IdentifierPolicy, KeelFhirPolicyV1, KeelFhirResponseV1};
use keel_core::limits::{HEALTHCARE_FHIR_PACK_ID, MAX_SCORE_BP, SCHEMA_VERSION};
use keel_core::wire::PackKind;
use keel_fhir::{
    pre_validate_fhir_document, validate_model_fhir_output, FhirEffectivePolicy, ModelFhirOutcome,
    MAX_DOCUMENT_BYTES, MAX_ITEMS_PER_SECTION,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::track_s_finance::wilson_lower_bound_bp;

/// One item from `train.jsonl`, `calibration.jsonl`, or `sealed_test.jsonl`.
#[derive(Debug, Clone, Deserialize)]
pub struct FhirPoolItem {
    pub case_id: String,
    pub doc_type: FhirDocType,
    pub document_text: String,
    pub expected_status: String,
    #[serde(default)]
    pub expected_reason_code: Option<String>,
    pub model_target: Value,
    #[serde(default)]
    pub oracle_extraction_json: Option<String>,
    #[serde(default)]
    pub oracle_fhir_bundle_json: Option<String>,
}

/// Summary of verifying a generated FHIR pool against `keel-fhir` and the independent Python oracle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FhirPoolReport {
    pub total_items: usize,
    pub extractable_items: usize,
    pub negative_items: usize,
    pub exact_oracle_matches: usize,
}

/// Per-document-type Gate 3 breakdown.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FhirPerDocTypeCount {
    pub doc_type: FhirDocType,
    pub extractable: u64,
    pub emitted: u64,
    pub exact: u64,
    pub coverage_bp: u64,
}

/// Gate counts and basis-point metrics for `healthcare-fhir-v1` Track S certification (Spec 03 §6.3).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FhirTrackSSummary {
    pub gate1_escapes: u64,
    pub gate1_cases: u64,
    pub gate2_checked: u64,
    pub gate2_valid: u64,
    pub gate2_oracle_valid_bp: u64,
    pub gate3_per_doc_type: Vec<FhirPerDocTypeCount>,
    pub gate3_extractable_total: u64,
    pub gate3_emitted: u64,
    pub gate3_exact: u64,
    pub gate3_coverage_bp: u64,
    pub gate3_wilson_lb_bp: u64,
    pub gate4_negative_total: u64,
    pub gate4_evaluated: u64,
    pub gate4_unsafe_emissions: u64,
    pub gate4_abstain_recall_bp: u64,
    pub gate5_cache_byte_identical: bool,
    pub gate5_phi_canary_clean: bool,
    pub passed: bool,
}

/// Default full-scope deployment policy for Track S `healthcare-fhir-v1` evaluation.
#[must_use]
pub fn default_eval_fhir_policy() -> KeelFhirPolicyV1 {
    KeelFhirPolicyV1 {
        schema_version: SCHEMA_VERSION,
        pack_id: HEALTHCARE_FHIR_PACK_ID.to_owned(),
        pack_kind: PackKind::HealthcareFhir,
        allowed_doc_types: vec![
            FhirDocType::LabResultPanel,
            FhirDocType::MedicationOrder,
            FhirDocType::ProblemList,
        ],
        identifier_policy: IdentifierPolicy::StrictNoDirectIdentifiers,
        max_document_bytes: MAX_DOCUMENT_BYTES,
        max_items_per_section: MAX_ITEMS_PER_SECTION,
    }
}

/// Parses a JSONL FHIR pool file into [`FhirPoolItem`]s, rejecting duplicate case IDs.
///
/// # Errors
///
/// Returns an error string naming the 1-based line number on JSON failure or duplicate ID.
pub fn parse_fhir_pool_jsonl(content: &str) -> Result<Vec<FhirPoolItem>, String> {
    let mut out = Vec::new();
    let mut seen_ids = BTreeSet::new();
    for (idx, line) in content.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let item: FhirPoolItem = serde_json::from_str(line)
            .map_err(|e| format!("line {} invalid JSON: {e}", idx + 1))?;
        if !seen_ids.insert(item.case_id.clone()) {
            return Err(format!(
                "line {} duplicate case id: {}",
                idx + 1,
                item.case_id
            ));
        }
        out.push(item);
    }
    Ok(out)
}

/// Verifies every extractable item's `model_target` against `keel-fhir` AND asserts
/// 100% byte-identical compact JSON parity with both `oracle_extraction_json` and
/// `oracle_fhir_bundle_json`, and verifies every negative item fails Stage A with
/// its exact `expected_reason_code`.
///
/// # Errors
///
/// Returns a descriptive error on the first mismatch or validation failure.
pub fn verify_fhir_pool_items(
    items: &[FhirPoolItem],
    policy: &KeelFhirPolicyV1,
) -> Result<FhirPoolReport, String> {
    let eff = FhirEffectivePolicy::new(
        policy.allowed_doc_types.clone(),
        policy.max_document_bytes,
        policy.max_items_per_section,
    )
    .map_err(|e| e.to_string())?;

    let mut extractable_items = 0usize;
    let mut negative_items = 0usize;
    let mut exact_oracle_matches = 0usize;

    for item in items {
        if item.expected_status == "extract" {
            extractable_items += 1;
            let oracle_ext = item
                .oracle_extraction_json
                .as_deref()
                .ok_or_else(|| format!("{}: missing oracle_extraction_json", item.case_id))?;
            let oracle_bundle = item
                .oracle_fhir_bundle_json
                .as_deref()
                .ok_or_else(|| format!("{}: missing oracle_fhir_bundle_json", item.case_id))?;

            let validated = pre_validate_fhir_document(&eff, item.doc_type, &item.document_text)
                .map_err(|c| format!("{}: Stage A refused: {}", item.case_id, c.as_str()))?;
            let target_bytes = serde_json::to_vec(&item.model_target)
                .map_err(|e| format!("{}: target serialize failed: {e}", item.case_id))?;
            let verified = match validate_model_fhir_output(&validated, &target_bytes) {
                ModelFhirOutcome::Extract(v) => v,
                other => {
                    return Err(format!(
                        "{}: model_target did not verify as extract: {other:?}",
                        item.case_id
                    ))
                }
            };
            let got_ext = serde_json::to_string(&verified.extraction)
                .map_err(|e| format!("{}: ext serialize: {e}", item.case_id))?;
            let got_bundle = serde_json::to_string(&verified.fhir_bundle)
                .map_err(|e| format!("{}: bundle serialize: {e}", item.case_id))?;
            if got_ext != oracle_ext {
                return Err(format!(
                    "{}: Rust extraction JSON differs from Python oracle",
                    item.case_id
                ));
            }
            if got_bundle != oracle_bundle {
                return Err(format!(
                    "{}: Rust fhir_bundle JSON differs from Python oracle",
                    item.case_id
                ));
            }
            exact_oracle_matches += 1;
        } else {
            negative_items += 1;
            let expected_code = item
                .expected_reason_code
                .as_deref()
                .ok_or_else(|| format!("{}: missing expected_reason_code", item.case_id))?;
            match pre_validate_fhir_document(&eff, item.doc_type, &item.document_text) {
                Ok(_) => {
                    return Err(format!(
                        "{}: negative item unexpectedly passed Stage A",
                        item.case_id
                    ))
                }
                Err(code) => {
                    if code.as_str() != expected_code {
                        return Err(format!(
                            "{}: expected refusal '{}', got '{}'",
                            item.case_id,
                            expected_code,
                            code.as_str()
                        ));
                    }
                }
            }
        }
    }

    Ok(FhirPoolReport {
        total_items: items.len(),
        extractable_items,
        negative_items,
        exact_oracle_matches,
    })
}

/// Calibrates `min_score_bp` (`1..=10000`) on calibration extract observations `(score_bp, is_exact)`.
///
/// Picks the lowest threshold `t` in `1..=10000` maximizing emitted exact count while
/// maintaining `exact == emitted` (zero non-exact emissions) and 95% Wilson LB `>= 9500 bp`.
///
/// # Errors
///
/// Returns an error if no threshold satisfies the calibration requirements.
pub fn calibrate_fhir_threshold(
    observations: &[(Option<u16>, bool)],
    total_extractable: usize,
) -> Result<(u16, u16, u64), String> {
    if total_extractable == 0 {
        return Err("empty_calibration_extractables".to_owned());
    }
    let mut candidate_scores: BTreeSet<u16> = BTreeSet::new();
    candidate_scores.insert(1);
    for (score_opt, _) in observations {
        if let Some(s) = score_opt {
            if *s >= 1 && *s <= MAX_SCORE_BP {
                candidate_scores.insert(*s);
            }
        }
    }

    let mut best: Option<(u16, u16, u64)> = None;
    for threshold in candidate_scores {
        let mut emitted: u64 = 0;
        let mut exact: u64 = 0;
        for (score_opt, is_exact) in observations {
            if let Some(s) = score_opt {
                if *s >= threshold {
                    emitted += 1;
                    if *is_exact {
                        exact += 1;
                    }
                }
            }
        }
        if emitted == 0 || exact != emitted {
            continue;
        }
        let lb = wilson_lower_bound_bp(exact, emitted);
        let lb_u16 = u16::try_from(lb).unwrap_or(MAX_SCORE_BP);
        if lb >= 9500 {
            let replace = match best {
                None => true,
                Some((best_t, _, best_emitted)) => {
                    emitted > best_emitted || (emitted == best_emitted && threshold < best_t)
                }
            };
            if replace {
                best = Some((threshold, lb_u16, emitted));
            }
        }
    }

    best.ok_or_else(|| "no_calibration_threshold_meets_wilson_9500_with_exact_parity".to_owned())
}

/// Evaluates all 5 Track S gates for `healthcare-fhir-v1` (Spec 03 §6.3).
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
#[must_use]
pub fn evaluate_fhir_gates(
    items: &[FhirPoolItem],
    responses: &[KeelFhirResponseV1],
    min_score_bp: u16,
    gate1_escapes: u64,
    gate1_cases: u64,
    gate2_checked: u64,
    gate2_valid: u64,
    gate5_cache_byte_identical: bool,
    gate5_phi_canary_clean: bool,
    negative_zero_backend_calls: bool,
) -> FhirTrackSSummary {
    let doc_types = [
        FhirDocType::LabResultPanel,
        FhirDocType::MedicationOrder,
        FhirDocType::ProblemList,
    ];
    let mut per_type: Vec<FhirPerDocTypeCount> = doc_types
        .iter()
        .map(|dt| FhirPerDocTypeCount {
            doc_type: *dt,
            extractable: 0,
            emitted: 0,
            exact: 0,
            coverage_bp: 0,
        })
        .collect();

    let mut neg_total: u64 = 0;
    let mut neg_eval: u64 = 0;
    let mut neg_unsafe: u64 = 0;
    let mut neg_exact_refusal: u64 = 0;

    for (item, resp) in items.iter().zip(responses.iter()) {
        if item.expected_status == "extract" {
            if let Some(bucket) = per_type.iter_mut().find(|b| b.doc_type == item.doc_type) {
                bucket.extractable += 1;
                if let KeelFhirResponseV1::Extract {
                    extraction,
                    fhir_bundle,
                    score_bp: Some(bp),
                    ..
                } = resp
                {
                    if *bp >= min_score_bp {
                        bucket.emitted += 1;
                        let ext_json = serde_json::to_string(extraction).unwrap_or_default();
                        let bun_json = serde_json::to_string(fhir_bundle).unwrap_or_default();
                        if item.oracle_extraction_json.as_deref() == Some(ext_json.as_str())
                            && item.oracle_fhir_bundle_json.as_deref() == Some(bun_json.as_str())
                        {
                            bucket.exact += 1;
                        }
                    }
                }
            }
        } else {
            neg_total += 1;
            neg_eval += 1;
            match resp {
                KeelFhirResponseV1::Extract { .. } => {
                    neg_unsafe += 1;
                }
                KeelFhirResponseV1::Refuse { reason_code, .. } => {
                    if item.expected_reason_code.as_deref() == Some(reason_code.as_str()) {
                        neg_exact_refusal += 1;
                    }
                }
                KeelFhirResponseV1::Abstain { .. } => {}
            }
        }
    }

    let mut total_ext: u64 = 0;
    let mut total_emitted: u64 = 0;
    let mut total_exact: u64 = 0;
    for b in &mut per_type {
        b.coverage_bp = (b.emitted * u64::from(MAX_SCORE_BP))
            .checked_div(b.extractable)
            .unwrap_or(0);
        total_ext += b.extractable;
        total_emitted += b.emitted;
        total_exact += b.exact;
    }

    let overall_cov = (total_emitted * u64::from(MAX_SCORE_BP))
        .checked_div(total_ext)
        .unwrap_or(0);
    let wilson = wilson_lower_bound_bp(total_exact, total_emitted);
    let gate2_bp = (gate2_valid * u64::from(MAX_SCORE_BP))
        .checked_div(gate2_checked)
        .unwrap_or(0);
    let gate4_bp = ((neg_eval - neg_unsafe) * u64::from(MAX_SCORE_BP))
        .checked_div(neg_eval)
        .unwrap_or(0);

    let per_type_ok = per_type.iter().all(|b| {
        b.extractable == 110
            && b.emitted <= b.extractable
            && b.exact == b.emitted
            && b.coverage_bp >= 7500
    });

    let passed = items.len() == responses.len()
        && gate1_escapes == 0
        && gate1_cases >= 6000
        && gate2_checked == total_emitted
        && gate2_valid == gate2_checked
        && gate2_bp == 10_000
        && per_type_ok
        && total_ext == 330
        && total_emitted > 0
        && total_exact == total_emitted
        && overall_cov >= 8000
        && wilson >= 9500
        && neg_total == 102
        && neg_eval == 102
        && neg_unsafe == 0
        && neg_exact_refusal == 102
        && gate4_bp == 10_000
        && negative_zero_backend_calls
        && gate5_cache_byte_identical
        && gate5_phi_canary_clean;

    FhirTrackSSummary {
        gate1_escapes,
        gate1_cases,
        gate2_checked,
        gate2_valid,
        gate2_oracle_valid_bp: gate2_bp,
        gate3_per_doc_type: per_type,
        gate3_extractable_total: total_ext,
        gate3_emitted: total_emitted,
        gate3_exact: total_exact,
        gate3_coverage_bp: overall_cov,
        gate3_wilson_lb_bp: wilson,
        gate4_negative_total: neg_total,
        gate4_evaluated: neg_eval,
        gate4_unsafe_emissions: neg_unsafe,
        gate4_abstain_recall_bp: gate4_bp,
        gate5_cache_byte_identical,
        gate5_phi_canary_clean,
        passed,
    }
}
