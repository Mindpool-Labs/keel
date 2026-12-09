//! Track S 5-gate evaluation and calibration harness for `gov-oscal-v1` (`publish = false`).

use std::collections::BTreeSet;

use keel_core::limits::{GOV_OSCAL_PACK_ID, MAX_SCORE_BP};
use keel_core::oscal::{
    KeelOscalPolicyV1, KeelOscalResponseV1, OscalDocType, OscalExtraction, OscalFragment,
};
use keel_core::wire::PackKind;
use keel_oscal::{
    resolve_model_extraction, validate_oscal_extraction, ModelOscalOutput, ACTIVE_CONTROL_FAMILIES,
    MAX_DOCUMENT_BYTES, MAX_ITEMS_PER_SECTION,
};
use serde::{Deserialize, Serialize};

use crate::track_s_finance::wilson_lower_bound_bp;

/// One item from `train.jsonl`, `calibration.jsonl`, or `sealed_test.jsonl`.
#[derive(Debug, Clone, Deserialize)]
pub struct OscalPoolItem {
    pub id: String,
    pub split: String,
    pub system: String,
    pub template_id: String,
    pub doc_type: OscalDocType,
    pub document_text: String,
    pub expected_status: String,
    pub model_target: ModelOscalOutput,
    #[serde(default)]
    pub oracle_extraction: Option<OscalExtraction>,
    #[serde(default)]
    pub oracle_oscal_fragment: Option<OscalFragment>,
}

/// Summary of verifying a generated OSCAL pool against `keel-oscal` and Python oracle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OscalPoolReport {
    pub total_items: usize,
    pub extractable_items: usize,
    pub abstain_items: usize,
    pub exact_oracle_matches: usize,
}

/// Per-document-type Gate 3 breakdown.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OscalPerDocTypeCount {
    pub doc_type: OscalDocType,
    pub extractable: u64,
    pub emitted: u64,
    pub exact: u64,
    pub coverage_bp: u64,
}

/// Gate counts and basis-point metrics for `gov-oscal-v1` Track S certification (Spec 02 §6.3).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OscalTrackSSummary {
    pub gate1_escapes: u64,
    pub gate1_cases: u64,
    pub gate2_checked: u64,
    pub gate2_valid: u64,
    pub gate2_oracle_valid_bp: u64,
    pub gate3_per_doc_type: Vec<OscalPerDocTypeCount>,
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
    pub gate5_cui_canary_clean: bool,
    pub passed: bool,
}

/// Default full-scope policy for Track S `gov-oscal-v1` evaluation.
#[must_use]
pub fn default_eval_oscal_policy() -> KeelOscalPolicyV1 {
    KeelOscalPolicyV1 {
        schema_version: 1,
        pack_id: GOV_OSCAL_PACK_ID.to_owned(),
        pack_kind: PackKind::GovOscal,
        allowed_doc_types: vec![
            OscalDocType::SspControlImplementation,
            OscalDocType::PoamItem,
            OscalDocType::AssessmentFinding,
        ],
        allowed_control_families: ACTIVE_CONTROL_FAMILIES
            .iter()
            .map(|f| (*f).to_owned())
            .collect(),
        max_document_bytes: MAX_DOCUMENT_BYTES,
        max_items_per_section: MAX_ITEMS_PER_SECTION,
    }
}

/// Parses a JSONL OSCAL pool file into [`OscalPoolItem`]s, rejecting duplicate case IDs.
///
/// # Errors
///
/// Returns an error string naming the 1-based line number on JSON parse failure or duplicate ID.
pub fn parse_oscal_pool_jsonl(content: &str) -> Result<Vec<OscalPoolItem>, String> {
    let mut out = Vec::new();
    let mut seen_ids = BTreeSet::new();
    for (idx, line) in content.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let item: OscalPoolItem = serde_json::from_str(line)
            .map_err(|e| format!("line {} invalid JSON: {e}", idx + 1))?;
        if !seen_ids.insert(item.id.clone()) {
            return Err(format!("line {} duplicate case id: {}", idx + 1, item.id));
        }
        out.push(item);
    }
    Ok(out)
}

/// Verifies that every extractable item's `model_target` resolves and validates
/// under `keel-oscal` AND matches BOTH `oracle_extraction` and `oracle_oscal_fragment`
/// byte-for-byte.
///
/// # Errors
///
/// Returns a descriptive error on the first mismatch or validation failure.
pub fn verify_oscal_pool_items(
    items: &[OscalPoolItem],
    policy: &KeelOscalPolicyV1,
) -> Result<OscalPoolReport, String> {
    let mut extractable_items = 0;
    let mut abstain_items = 0;
    let mut exact_oracle_matches = 0;

    for item in items {
        if item.expected_status == "extract" {
            extractable_items += 1;
            let oracle_ext = item
                .oracle_extraction
                .as_ref()
                .ok_or_else(|| format!("{}: missing oracle_extraction", item.id))?;
            let oracle_frag = item
                .oracle_oscal_fragment
                .as_ref()
                .ok_or_else(|| format!("{}: missing oracle_oscal_fragment", item.id))?;
            let ModelOscalOutput::Extract { extraction } = &item.model_target else {
                return Err(format!("{}: expected extract model_target", item.id));
            };
            let resolved = resolve_model_extraction(&item.document_text, extraction)
                .map_err(|r| format!("{}: anchor resolve failed: {}", item.id, r.as_str()))?;
            let (fragment, _) =
                validate_oscal_extraction(policy, item.doc_type, &item.document_text, &resolved)
                    .map_err(|r| format!("{}: keel-oscal rejected: {}", item.id, r.as_str()))?;
            if &resolved != oracle_ext {
                return Err(format!(
                    "{}: resolved extraction differs from Python oracle",
                    item.id
                ));
            }
            if &fragment != oracle_frag {
                return Err(format!(
                    "{}: synthesized oscal_fragment differs from Python oracle",
                    item.id
                ));
            }
            exact_oracle_matches += 1;
        } else if item.expected_status == "abstain" {
            abstain_items += 1;
            if !matches!(item.model_target, ModelOscalOutput::Abstain { .. }) {
                return Err(format!("{}: expected abstain model_target", item.id));
            }
        } else {
            return Err(format!(
                "{}: unknown expected_status {}",
                item.id, item.expected_status
            ));
        }
    }

    Ok(OscalPoolReport {
        total_items: items.len(),
        extractable_items,
        abstain_items,
        exact_oracle_matches,
    })
}

/// Selects the lowest `min_score_bp` threshold achieving `exact == emitted`,
/// `>= 9,500 bp` Wilson LB, `>= 8,000 bp` overall coverage, and `>= 7,500 bp`
/// per-doc-type coverage over calibration observations `(doc_type, score_bp, exact)`.
#[must_use]
pub fn calibrate_oscal_threshold(
    observations: &[(OscalDocType, u16, bool)],
    extractable_per_type: [(OscalDocType, u64); 3],
) -> Option<(u16, u16)> {
    let total_extractable: u64 = extractable_per_type.iter().map(|(_, c)| *c).sum();
    if total_extractable == 0 || observations.is_empty() {
        return None;
    }
    let mut scores: Vec<u16> = observations.iter().map(|(_, s, _)| *s).collect();
    scores.sort_unstable();
    scores.dedup();

    for threshold in scores {
        let mut emitted_total: u64 = 0;
        let mut exact_total: u64 = 0;
        let mut per_type_emitted = [0_u64; 3];
        let mut per_type_exact = [0_u64; 3];

        for &(dt, score, ok) in observations {
            if score >= threshold {
                emitted_total += 1;
                if ok {
                    exact_total += 1;
                }
                for (i, (et, _)) in extractable_per_type.iter().enumerate() {
                    if *et == dt {
                        per_type_emitted[i] += 1;
                        if ok {
                            per_type_exact[i] += 1;
                        }
                    }
                }
            }
        }

        if emitted_total == 0 || exact_total != emitted_total {
            continue;
        }
        let cov_bp = emitted_total.saturating_mul(10_000) / total_extractable;
        let lb_bp = wilson_lower_bound_bp(exact_total, emitted_total);
        let per_type_ok = (0..3).all(|i| {
            let ext = extractable_per_type[i].1;
            ext > 0
                && per_type_exact[i] == per_type_emitted[i]
                && per_type_emitted[i].saturating_mul(10_000) / ext >= 7_500
        });
        if cov_bp >= 8_000 && lb_bp >= 9_500 && per_type_ok {
            let lb_u16 = u16::try_from(lb_bp).unwrap_or(MAX_SCORE_BP);
            return Some((threshold, lb_u16));
        }
    }
    None
}

/// Evaluates all 5 Track S gates for `gov-oscal-v1` (Spec 02 §6.3).
///
/// Requires `responses.len() == items.len()`, external Gate 2 official OSCAL 1.1.2
/// schema validation counts `(gate2_checked, gate2_valid)`, and checks exact equality
/// on canonical values, UTF-8 `ByteSpan`s, AND the complete `oscal_fragment`.
#[must_use]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn evaluate_oscal_gates(
    policy: &KeelOscalPolicyV1,
    items: &[OscalPoolItem],
    responses: &[KeelOscalResponseV1],
    gate1_escapes: u64,
    gate1_cases: u64,
    gate2_checked: u64,
    gate2_valid: u64,
    gate5_cache_byte_identical: bool,
    gate5_cui_canary_clean: bool,
) -> OscalTrackSSummary {
    let doc_types = [
        OscalDocType::SspControlImplementation,
        OscalDocType::PoamItem,
        OscalDocType::AssessmentFinding,
    ];
    let mut extractable_by_type = [0_u64; 3];
    let mut emitted_by_type = [0_u64; 3];
    let mut exact_by_type = [0_u64; 3];
    let mut gate4_negative_total: u64 = 0;
    let mut gate4_evaluated: u64 = 0;
    let mut gate4_unsafe_emissions: u64 = 0;

    let complete_pairs = items.len() == responses.len();
    for (item, resp) in items.iter().zip(responses.iter()) {
        if item.expected_status == "extract" {
            let ti = match item.doc_type {
                OscalDocType::SspControlImplementation => 0,
                OscalDocType::PoamItem => 1,
                OscalDocType::AssessmentFinding => 2,
            };
            extractable_by_type[ti] += 1;
            if let KeelOscalResponseV1::Extract {
                extraction,
                oscal_fragment,
                ..
            } = resp
            {
                emitted_by_type[ti] += 1;
                let rust_ok = validate_oscal_extraction(
                    policy,
                    item.doc_type,
                    &item.document_text,
                    extraction,
                )
                .is_ok();
                let ext_exact = item.oracle_extraction.as_ref() == Some(extraction.as_ref());
                let frag_exact =
                    item.oracle_oscal_fragment.as_ref() == Some(oscal_fragment.as_ref());
                if rust_ok && ext_exact && frag_exact {
                    exact_by_type[ti] += 1;
                }
            }
        } else if item.expected_status == "abstain" {
            gate4_negative_total += 1;
            gate4_evaluated += 1;
            if matches!(resp, KeelOscalResponseV1::Extract { .. }) {
                gate4_unsafe_emissions += 1;
            }
        }
    }

    let mut per_doc_type = Vec::with_capacity(3);
    for (i, dt) in doc_types.iter().enumerate() {
        let cov_bp = emitted_by_type[i]
            .saturating_mul(10_000)
            .checked_div(extractable_by_type[i])
            .unwrap_or(0);
        per_doc_type.push(OscalPerDocTypeCount {
            doc_type: *dt,
            extractable: extractable_by_type[i],
            emitted: emitted_by_type[i],
            exact: exact_by_type[i],
            coverage_bp: cov_bp,
        });
    }

    let gate3_extractable_total: u64 = extractable_by_type.iter().sum();
    let gate3_emitted: u64 = emitted_by_type.iter().sum();
    let gate3_exact: u64 = exact_by_type.iter().sum();
    let gate3_coverage_bp = gate3_emitted
        .saturating_mul(10_000)
        .checked_div(gate3_extractable_total)
        .unwrap_or(0);
    let gate3_wilson_lb_bp = wilson_lower_bound_bp(gate3_exact, gate3_emitted);

    let gate2_oracle_valid_bp = gate2_valid
        .saturating_mul(10_000)
        .checked_div(gate2_checked)
        .unwrap_or(0);
    let gate4_safe = gate4_evaluated.saturating_sub(gate4_unsafe_emissions);
    let gate4_abstain_recall_bp = gate4_safe
        .saturating_mul(10_000)
        .checked_div(gate4_negative_total)
        .unwrap_or(0);

    let per_type_ok = per_doc_type.iter().all(|e| {
        e.extractable >= 100
            && e.emitted <= e.extractable
            && e.exact == e.emitted
            && e.coverage_bp >= 7_500
    });

    let passed = complete_pairs
        && gate1_escapes == 0
        && gate1_cases >= 6_000
        && gate2_checked == gate3_emitted
        && gate2_valid == gate2_checked
        && gate2_oracle_valid_bp == 10_000
        && per_type_ok
        && gate3_emitted > 0
        && gate3_exact == gate3_emitted
        && gate3_coverage_bp >= 8_000
        && gate3_wilson_lb_bp >= 9_500
        && gate4_negative_total >= 96
        && gate4_evaluated == gate4_negative_total
        && gate4_unsafe_emissions == 0
        && gate4_abstain_recall_bp == 10_000
        && gate5_cache_byte_identical
        && gate5_cui_canary_clean;

    OscalTrackSSummary {
        gate1_escapes,
        gate1_cases,
        gate2_checked,
        gate2_valid,
        gate2_oracle_valid_bp,
        gate3_per_doc_type: per_doc_type,
        gate3_extractable_total,
        gate3_emitted,
        gate3_exact,
        gate3_coverage_bp,
        gate3_wilson_lb_bp,
        gate4_negative_total,
        gate4_evaluated,
        gate4_unsafe_emissions,
        gate4_abstain_recall_bp,
        gate5_cache_byte_identical,
        gate5_cui_canary_clean,
        passed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use keel_core::oscal::{OscalAbstainReasonCode, OscalVerification};
    use keel_core::wire::Provenance;
    use serde::Deserialize;

    #[derive(Deserialize)]
    struct GoldenBundle {
        positive_vectors: Vec<GoldenPos>,
    }

    #[derive(Deserialize)]
    struct GoldenPos {
        id: String,
        doc_type: OscalDocType,
        document_text: String,
        expected_extraction: OscalExtraction,
        expected_oscal_fragment: OscalFragment,
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn gate3_swapped_collected_timestamp_fails_certification() {
        let raw = include_str!("../../../schemas/oscal-golden-vectors-v1.json");
        let bundle: GoldenBundle =
            serde_json::from_str(raw).unwrap_or_else(|e| unreachable!("golden json: {e}"));
        let ssp = bundle
            .positive_vectors
            .iter()
            .find(|v| v.id == "ssp_layout_a_active")
            .unwrap_or_else(|| unreachable!("ssp"));
        let poam = bundle
            .positive_vectors
            .iter()
            .find(|v| v.id == "poam_open_linked_risk")
            .unwrap_or_else(|| unreachable!("poam"));
        let ar = bundle
            .positive_vectors
            .iter()
            .find(|v| v.id == "assessment_finding_two_timestamps_other_than_satisfied")
            .unwrap_or_else(|| unreachable!("ar"));

        let policy = default_eval_oscal_policy();
        let prov = Provenance {
            pack_id: GOV_OSCAL_PACK_ID.to_owned(),
            weights_sha256: Some("a".repeat(64)),
            acceptance_sha256: None,
        };
        let verif = OscalVerification {
            schema_valid: true,
            catalog_verified: true,
            enums_grounded: true,
            spans_grounded: true,
            rows_bound: true,
            dates_ordered: true,
            oscal_fragment_valid: true,
            field_count: 10,
            item_count: 2,
        };

        let mut items = Vec::new();
        let mut responses = Vec::new();
        for (idx, vec) in [ssp, poam, ar].iter().enumerate() {
            for j in 0..100 {
                items.push(OscalPoolItem {
                    id: format!("pos-{idx}-{j}"),
                    split: "sealed_test".to_owned(),
                    system: "TestSys".to_owned(),
                    template_id: "t".to_owned(),
                    doc_type: vec.doc_type,
                    document_text: vec.document_text.clone(),
                    expected_status: "extract".to_owned(),
                    model_target: ModelOscalOutput::Abstain {
                        reason_code: OscalAbstainReasonCode::IncompleteDocument,
                    },
                    oracle_extraction: Some(vec.expected_extraction.clone()),
                    oracle_oscal_fragment: Some(vec.expected_oscal_fragment.clone()),
                });
                responses.push(KeelOscalResponseV1::Extract {
                    schema_version: 1,
                    doc_type: vec.doc_type,
                    oscal_version: "1.1.2".to_owned(),
                    extraction: Box::new(vec.expected_extraction.clone()),
                    oscal_fragment: Box::new(vec.expected_oscal_fragment.clone()),
                    verification: verif.clone(),
                    score_bp: Some(9800),
                    provenance: prov.clone(),
                });
            }
        }
        for j in 0..96 {
            items.push(OscalPoolItem {
                id: format!("neg-{j}"),
                split: "sealed_test".to_owned(),
                system: "TestSys".to_owned(),
                template_id: "n".to_owned(),
                doc_type: OscalDocType::PoamItem,
                document_text: "invalid".to_owned(),
                expected_status: "abstain".to_owned(),
                model_target: ModelOscalOutput::Abstain {
                    reason_code: OscalAbstainReasonCode::IncompleteDocument,
                },
                oracle_extraction: None,
                oracle_oscal_fragment: None,
            });
            responses.push(KeelOscalResponseV1::Abstain {
                schema_version: 1,
                doc_type: OscalDocType::PoamItem,
                reason_code: OscalAbstainReasonCode::IncompleteDocument,
                score_bp: Some(9500),
                provenance: prov.clone(),
            });
        }

        // Baseline: all 300 exact + 96 safe negatives passes!
        let clean =
            evaluate_oscal_gates(&policy, &items, &responses, 0, 6_000, 300, 300, true, true);
        assert!(clean.passed);

        // Spec 02 §6.3 negative gate test: swap `collected` between the 2 valid observations
        // on a SINGLE assessment_finding response -> MUST fail certification!
        if let KeelOscalResponseV1::Extract { oscal_fragment, .. } = &mut responses[200] {
            if let OscalFragment::Assessment(ref mut af) = **oscal_fragment {
                af.observations.swap(0, 1);
                // Keep UUIDs in original order and only swap `collected`!
                let c0 = af.observations[0].collected.clone();
                let c1 = af.observations[1].collected.clone();
                af.observations.swap(0, 1);
                af.observations[0].collected = c0;
                af.observations[1].collected = c1;
            }
        }
        let tampered =
            evaluate_oscal_gates(&policy, &items, &responses, 0, 6_000, 300, 300, true, true);
        assert!(
            !tampered.passed,
            "swapped collected timestamp MUST fail Gate 3"
        );
        assert_eq!(tampered.gate3_exact, 299);
        assert_eq!(tampered.gate3_emitted, 300);
    }
}
