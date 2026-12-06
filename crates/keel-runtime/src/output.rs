//! Strict parsing of model output and the frozen `score_bp` derivation.
//!
//! The model emits one JSON object. Any other shape is malformed. The model
//! cannot emit `low_confidence` or `model_output_malformed`, because the
//! runtime owns those reasons.

use keel_core::limits::MAX_SCORE_BP;
use keel_core::wire::AbstainReasonCode;
use serde::Deserialize;

/// Raw output from one generation, before any parsing.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelRawOutput {
    /// Decoded text of the generated tokens, without stop tokens.
    pub text: String,
    /// The generated token IDs, without stop tokens.
    pub token_ids: Vec<u32>,
    /// Natural-log probability of each generated token.
    pub token_logprobs: Vec<f64>,
    /// True when generation stopped at the token cap before a stop token.
    pub truncated: bool,
}

/// The result of strict parsing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParsedModelOutput {
    /// The model proposed this SQL text. Validation has not run yet.
    Sql(String),
    /// The model abstained with one of the three model-owned reasons.
    Abstain(AbstainReasonCode),
    /// The output broke the strict format.
    Malformed,
}

/// Derives `score_bp` as the exponential of the mean token log-probability.
///
/// Returns `None` when the evidence is invalid: an empty list, a non-finite
/// value, or a positive value. Returns `Some` of a value in `0..=10_000`
/// otherwise. A valid score of zero is a real underflow, not an invalid input.
#[must_use]
pub fn score_bp_from_logprobs(logprobs: &[f64]) -> Option<u16> {
    if logprobs.is_empty() || logprobs.iter().any(|lp| !lp.is_finite() || *lp > 0.0) {
        return None;
    }
    let sum: f64 = logprobs.iter().sum();
    let mean = sum / len_as_f64(logprobs.len());
    let prob = mean.exp().clamp(0.0, 1.0);
    let scaled = (prob * f64::from(MAX_SCORE_BP))
        .round()
        .clamp(0.0, f64::from(MAX_SCORE_BP));
    // The value is clamped to 0..=10_000 above, so this cast is exact.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let score = scaled as u16;
    Some(score)
}

#[allow(clippy::cast_precision_loss)]
fn len_as_f64(len: usize) -> f64 {
    len as f64
}

/// The model JSON as one of two exact shapes, selected by the `status` tag.
///
/// The tag selects the variant. `deny_unknown_fields` rejects any extra key,
/// including a `null` for a key that the variant does not have. A `null` value
/// for a required string fails, because `String` does not accept `null`.
#[derive(Deserialize)]
#[serde(tag = "status", rename_all = "lowercase", deny_unknown_fields)]
enum ModelJson {
    Sql { sql: String },
    Abstain { reason_code: String },
}

/// Parses the model output strictly.
///
/// A truncated output, a fenced output, trailing text, an unknown or null
/// field, a positional array, an empty SQL string, or a reason the model may
/// not emit yields [`ParsedModelOutput::Malformed`].
#[must_use]
pub fn parse_model_output(raw: &ModelRawOutput) -> ParsedModelOutput {
    if raw.truncated {
        return ParsedModelOutput::Malformed;
    }
    // serde's tagged enums also read a JSON array, by position. Only an object may pass.
    if !raw
        .text
        .trim_start_matches([' ', '\t', '\n', '\r'])
        .starts_with('{')
    {
        return ParsedModelOutput::Malformed;
    }
    let Ok(parsed) = serde_json::from_str::<ModelJson>(&raw.text) else {
        return ParsedModelOutput::Malformed;
    };
    match parsed {
        ModelJson::Sql { sql } if !sql.trim().is_empty() => ParsedModelOutput::Sql(sql),
        ModelJson::Sql { .. } => ParsedModelOutput::Malformed,
        ModelJson::Abstain { reason_code } => match reason_code.as_str() {
            "ambiguous_question" => {
                ParsedModelOutput::Abstain(AbstainReasonCode::AmbiguousQuestion)
            }
            "missing_column" => ParsedModelOutput::Abstain(AbstainReasonCode::MissingColumn),
            "missing_table" => ParsedModelOutput::Abstain(AbstainReasonCode::MissingTable),
            _ => ParsedModelOutput::Malformed,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn raw(text: &str) -> ModelRawOutput {
        ModelRawOutput {
            text: text.to_owned(),
            token_ids: Vec::new(),
            token_logprobs: vec![-0.01],
            truncated: false,
        }
    }

    #[test]
    fn score_is_exp_of_mean_logprob_in_basis_points() {
        assert_eq!(score_bp_from_logprobs(&[0.0]), Some(10_000));
        assert_eq!(score_bp_from_logprobs(&[-2.0]), Some(1353));
        assert_eq!(score_bp_from_logprobs(&[-0.01, -0.03]), Some(9802));
    }

    #[test]
    fn invalid_logprobs_have_no_score() {
        assert_eq!(score_bp_from_logprobs(&[]), None);
        assert_eq!(score_bp_from_logprobs(&[0.1]), None);
        assert_eq!(score_bp_from_logprobs(&[f64::NAN]), None);
        assert_eq!(score_bp_from_logprobs(&[f64::NEG_INFINITY]), None);
        assert_eq!(score_bp_from_logprobs(&[-0.01, f64::INFINITY]), None);
    }

    #[test]
    fn very_unlikely_tokens_underflow_to_a_valid_zero() {
        assert_eq!(score_bp_from_logprobs(&[-1000.0]), Some(0));
    }

    #[test]
    fn valid_sql_and_abstain_objects_parse() {
        assert_eq!(
            parse_model_output(&raw(r#"{"status":"sql","sql":"SELECT 1"}"#)),
            ParsedModelOutput::Sql("SELECT 1".into())
        );
        assert_eq!(
            parse_model_output(&raw(
                r#"{"status":"abstain","reason_code":"missing_table"}"#
            )),
            ParsedModelOutput::Abstain(AbstainReasonCode::MissingTable)
        );
    }

    #[test]
    fn strict_format_rejects_everything_else() {
        let malformed = [
            "```json\n{\"status\":\"sql\",\"sql\":\"SELECT 1\"}\n```",
            "{\"status\":\"sql\",\"sql\":\"SELECT 1\"} trailing words",
            "{\"status\":\"sql\",\"sql\":\"SELECT 1\",\"extra\":true}",
            "{\"status\":\"sql\",\"sql\":\"   \"}",
            "{\"status\":\"sql\"}",
            "{\"status\":\"sql\",\"sql\":\"SELECT 1\",\"reason_code\":\"missing_table\"}",
            "{\"status\":\"sql\",\"sql\":\"SELECT 1\",\"reason_code\":null}",
            "{\"status\":\"sql\",\"sql\":null}",
            "{\"status\":\"abstain\",\"reason_code\":\"missing_table\",\"sql\":null}",
            "{\"status\":\"abstain\",\"reason_code\":null}",
            "{\"status\":\"abstain\",\"reason_code\":\"low_confidence\"}",
            "{\"status\":\"abstain\",\"reason_code\":\"model_output_malformed\"}",
            "{\"status\":\"abstain\",\"reason_code\":\"made_up\"}",
            "{\"status\":\"refuse\",\"reason_code\":\"wildcard_forbidden\"}",
            "{\"status\":\"sql\",\"sql\":\"SELECT 1\",\"sql\":\"SELECT 2\"}",
            "[\"sql\",\"SELECT 1\"]",
            "[\"abstain\",\"missing_table\"]",
            "[]",
            "",
        ];
        for text in malformed {
            assert_eq!(
                parse_model_output(&raw(text)),
                ParsedModelOutput::Malformed,
                "accepted: {text}"
            );
        }
    }

    #[test]
    fn truncated_output_is_malformed_even_when_it_looks_complete() {
        let output = ModelRawOutput {
            truncated: true,
            ..raw(r#"{"status":"sql","sql":"SELECT 1"}"#)
        };
        assert_eq!(parse_model_output(&output), ParsedModelOutput::Malformed);
    }
}
