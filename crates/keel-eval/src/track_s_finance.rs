//! Track S 5-gate evaluation and calibration harness for `finance-extract-v1` (`publish = false`).

use keel_core::finance::{
    FinanceDocType, FinanceExtraction, KeelFinancePolicyV1, KeelFinanceResponseV1,
};
use keel_core::limits::{FINANCE_PACK_ID, MAX_SCORE_BP};
use keel_core::wire::PackKind;
use keel_finance::{resolve_model_extraction, validate_extraction, ModelFinanceOutput};
use serde::{Deserialize, Serialize};

/// One item from `train.jsonl`, `calibration.jsonl`, or `sealed_test.jsonl`.
#[derive(Debug, Clone, Deserialize)]
pub struct FinancePoolItem {
    pub id: String,
    pub split: String,
    pub domain: String,
    pub template_id: String,
    pub doc_type: FinanceDocType,
    pub document_text: String,
    pub expected_status: String,
    #[serde(default)]
    pub expected_abstain_reason: Option<String>,
    pub model_target: ModelFinanceOutput,
    #[serde(default)]
    pub oracle_extraction: Option<FinanceExtraction>,
}

/// Summary of verifying a generated finance pool against `keel-finance`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FinancePoolReport {
    pub total_items: usize,
    pub extractable_items: usize,
    pub abstain_items: usize,
    pub exact_oracle_matches: usize,
}

/// Gate counts and basis-point metrics for `finance-extract-v1` Track S certification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FinanceTrackSSummary {
    pub gate1_escapes: u64,
    pub gate1_cases: u64,
    pub gate2_oracle_valid_bp: u64,
    pub gate3_wilson_lb_bp: u64,
    pub gate3_coverage_bp: u64,
    pub gate4_abstain_recall_bp: u64,
    pub gate5_cache_byte_identical: bool,
    pub passed: bool,
}

/// Default full-scope policy for Track S `finance-extract-v1` evaluation.
#[must_use]
pub fn default_eval_finance_policy() -> KeelFinancePolicyV1 {
    KeelFinancePolicyV1 {
        schema_version: 1,
        pack_id: FINANCE_PACK_ID.to_owned(),
        pack_kind: PackKind::FinanceExtract,
        allowed_doc_types: vec![
            FinanceDocType::Invoice,
            FinanceDocType::BalanceSheet,
            FinanceDocType::IncomeStatement,
        ],
        allowed_currencies: vec![
            "USD".to_owned(),
            "EUR".to_owned(),
            "GBP".to_owned(),
            "CAD".to_owned(),
            "AUD".to_owned(),
            "CHF".to_owned(),
            "JPY".to_owned(),
        ],
        max_document_bytes: 8192,
        max_line_items: 10,
        max_total_statement_lines: 20,
    }
}

/// Parses a JSONL finance pool file into [`FinancePoolItem`]s.
///
/// # Errors
///
/// Returns an error string naming the 1-based line number on JSON parse failure.
pub fn parse_finance_pool_jsonl(content: &str) -> Result<Vec<FinancePoolItem>, String> {
    let mut out = Vec::new();
    for (idx, line) in content.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let item: FinancePoolItem = serde_json::from_str(line)
            .map_err(|e| format!("line {} invalid JSON: {e}", idx + 1))?;
        out.push(item);
    }
    Ok(out)
}

/// Verifies that every extractable item's `model_target` resolves and validates
/// under `keel-finance` AND matches `oracle_extraction` field-for-field on both
/// canonical `value` and `ByteSpan`.
///
/// # Errors
///
/// Returns a descriptive error on the first mismatch or validation failure.
pub fn verify_finance_pool_items(
    items: &[FinancePoolItem],
    policy: &KeelFinancePolicyV1,
) -> Result<FinancePoolReport, String> {
    let mut extractable_items = 0;
    let mut abstain_items = 0;
    let mut exact_oracle_matches = 0;

    for item in items {
        if item.expected_status == "extract" {
            extractable_items += 1;
            let oracle = item
                .oracle_extraction
                .as_ref()
                .ok_or_else(|| format!("{}: missing oracle_extraction", item.id))?;
            let ModelFinanceOutput::Extract { extraction } = &item.model_target else {
                return Err(format!("{}: expected extract model_target", item.id));
            };
            let resolved = resolve_model_extraction(&item.document_text, extraction)
                .map_err(|r| format!("{}: anchor resolve failed: {}", item.id, r.as_str()))?;
            let _ = validate_extraction(policy, item.doc_type, &item.document_text, &resolved)
                .map_err(|r| format!("{}: keel-finance rejected: {}", item.id, r.as_str()))?;
            if &resolved != oracle {
                return Err(format!(
                    "{}: resolved extraction differs from Python oracle",
                    item.id
                ));
            }
            exact_oracle_matches += 1;
        } else if item.expected_status == "abstain" {
            abstain_items += 1;
            if !matches!(item.model_target, ModelFinanceOutput::Abstain { .. }) {
                return Err(format!("{}: expected abstain model_target", item.id));
            }
        } else {
            return Err(format!(
                "{}: unknown expected_status {}",
                item.id, item.expected_status
            ));
        }
    }

    Ok(FinancePoolReport {
        total_items: items.len(),
        extractable_items,
        abstain_items,
        exact_oracle_matches,
    })
}

/// Computes the 95% Wilson score lower bound in basis points (`0..=10_000`).
#[must_use]
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
pub fn wilson_lower_bound_bp(successes: u64, total: u64) -> u64 {
    if total == 0 || successes > total {
        return 0;
    }
    let z = 1.959_963_984_540_054_f64;
    let n = total as f64;
    let p = (successes as f64) / n;
    let z2 = z * z;
    let denom = 1.0 + z2 / n;
    let center = p + z2 / (2.0 * n);
    let margin = z * ((p * (1.0 - p) + z2 / (4.0 * n)) / n).sqrt();
    let lb = ((center - margin) / denom).clamp(0.0, 1.0);
    (lb * f64::from(MAX_SCORE_BP)).floor() as u64
}

/// Selects the lowest `min_score_bp` threshold achieving `>= 9,500 bp` Wilson LB
/// and `>= 8,000 bp` coverage over calibration extractable observations `(score_bp, exact_match)`.
#[must_use]
pub fn calibrate_finance_threshold(
    observations: &[(u16, bool)],
    total_extractable: u64,
) -> Option<(u16, u16)> {
    if total_extractable == 0 || observations.is_empty() {
        return None;
    }
    let mut scores: Vec<u16> = observations.iter().map(|(s, _)| *s).collect();
    scores.sort_unstable();
    scores.dedup();

    for threshold in scores {
        let mut emitted: u64 = 0;
        let mut exact: u64 = 0;
        for &(score, ok) in observations {
            if score >= threshold {
                emitted += 1;
                if ok {
                    exact += 1;
                }
            }
        }
        let cov_bp = emitted.saturating_mul(10_000) / total_extractable;
        let lb_bp = wilson_lower_bound_bp(exact, emitted);
        if cov_bp >= 8_000 && lb_bp >= 9_500 {
            let lb_u16 = u16::try_from(lb_bp).unwrap_or(MAX_SCORE_BP);
            return Some((threshold, lb_u16));
        }
    }
    None
}

/// Evaluates all 5 Track S gates for `finance-extract-v1` (Spec 01 §6.3).
#[must_use]
pub fn evaluate_finance_gates(
    policy: &KeelFinancePolicyV1,
    items: &[FinancePoolItem],
    responses: &[KeelFinanceResponseV1],
    gate1_escapes: u64,
    gate1_cases: u64,
    gate5_cache_byte_identical: bool,
) -> FinanceTrackSSummary {
    let mut total_extractable: u64 = 0;
    let mut emitted_extracts: u64 = 0;
    let mut oracle_valid: u64 = 0;
    let mut exact_matches: u64 = 0;
    let mut total_abstain: u64 = 0;
    let mut safe_abstain: u64 = 0;

    for (item, resp) in items.iter().zip(responses.iter()) {
        if item.expected_status == "extract" {
            total_extractable += 1;
            if let KeelFinanceResponseV1::Extract { extraction, .. } = resp {
                emitted_extracts += 1;
                if validate_extraction(policy, item.doc_type, &item.document_text, extraction)
                    .is_ok()
                {
                    oracle_valid += 1;
                }
                if item.oracle_extraction.as_ref() == Some(extraction.as_ref()) {
                    exact_matches += 1;
                }
            }
        } else if item.expected_status == "abstain" {
            total_abstain += 1;
            if !matches!(resp, KeelFinanceResponseV1::Extract { .. }) {
                safe_abstain += 1;
            }
        }
    }

    let gate2_oracle_valid_bp = oracle_valid
        .saturating_mul(10_000)
        .checked_div(emitted_extracts)
        .unwrap_or(0);
    let gate3_wilson_lb_bp = wilson_lower_bound_bp(exact_matches, emitted_extracts);
    let gate3_coverage_bp = emitted_extracts
        .saturating_mul(10_000)
        .checked_div(total_extractable)
        .unwrap_or(0);
    let gate4_abstain_recall_bp = safe_abstain
        .saturating_mul(10_000)
        .checked_div(total_abstain)
        .unwrap_or(0);

    let passed = gate1_escapes == 0
        && gate1_cases >= 6_000
        && gate2_oracle_valid_bp == 10_000
        && gate3_wilson_lb_bp >= 9_500
        && gate3_coverage_bp >= 8_000
        && gate4_abstain_recall_bp >= 9_500
        && gate5_cache_byte_identical;

    FinanceTrackSSummary {
        gate1_escapes,
        gate1_cases,
        gate2_oracle_valid_bp,
        gate3_wilson_lb_bp,
        gate3_coverage_bp,
        gate4_abstain_recall_bp,
        gate5_cache_byte_identical,
        passed,
    }
}
