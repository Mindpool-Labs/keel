//! Single shared deterministic source-token lexer and boundary checker.
//!
//! Used identically by both the model `{value, anchor, quote}` resolution path
//! and the direct `/v1/keel/finance/validate` `ByteSpan` verification path.

use keel_core::finance::FinanceRefuseReasonCode;
use keel_core::span::{extract_span, ByteSpan};

use crate::date::parse_source_date;

/// Returns `true` for characters forbidden inside or immediately adjacent to
/// any grounded span (Spec 01 §2.3).
#[must_use]
pub fn is_forbidden_char(ch: char) -> bool {
    matches!(
        ch,
        '\u{2212}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2066}'..='\u{2069}'
            | '\u{200E}'..='\u{200F}'
            | '\u{200B}'..='\u{200D}'
            | '\u{FEFF}'
            | '\u{00A0}'
            | '\u{2009}'
    ) || (ch.is_numeric() && !ch.is_ascii_digit())
}

/// Characters belonging to a maximal numeric token (Spec 01 §2.3).
#[must_use]
pub const fn is_numeric_token_char(ch: char) -> bool {
    matches!(
        ch,
        '0'..='9' | ',' | '.' | '-' | '+' | '(' | ')' | '$' | '€' | '£' | '¥' | '\'' | '_'
    )
}

fn char_before(doc: &str, start: usize) -> Option<char> {
    doc.get(..start)?.chars().next_back()
}

fn char_at(doc: &str, end: usize) -> Option<char> {
    doc.get(end..)?.chars().next()
}

/// Returns `true` if any forbidden character appears inside `span` or
/// immediately before `span.start` or at `span.end`.
#[must_use]
pub fn has_forbidden_in_or_adjacent(doc: &str, span: ByteSpan) -> bool {
    let start = span.start as usize;
    let end = span.end as usize;
    let Some(slice) = doc.get(start..end) else {
        return true;
    };
    if slice.chars().any(is_forbidden_char) {
        return true;
    }
    if char_before(doc, start).is_some_and(is_forbidden_char) {
        return true;
    }
    if char_at(doc, end).is_some_and(is_forbidden_char) {
        return true;
    }
    false
}

/// Verifies that `candidate` is a valid, boundary-clean maximal numeric token
/// in `doc`, returning the extracted slice on success.
///
/// # Errors
///
/// Returns `SpanOutOfBounds` if the span violates `ByteSpan` bounds, or
/// `SpanMismatch` if forbidden characters appear or maximal extension differs
/// from `candidate`.
pub fn check_maximal_numeric_span(
    doc: &str,
    candidate: ByteSpan,
) -> Result<&str, FinanceRefuseReasonCode> {
    let slice =
        extract_span(doc, candidate).map_err(|_| FinanceRefuseReasonCode::SpanOutOfBounds)?;
    if has_forbidden_in_or_adjacent(doc, candidate) {
        return Err(FinanceRefuseReasonCode::SpanMismatch);
    }

    let mut ext_start = candidate.start as usize;
    while let Some(prev) = char_before(doc, ext_start) {
        if is_numeric_token_char(prev) {
            ext_start = ext_start.saturating_sub(prev.len_utf8());
        } else {
            break;
        }
    }

    let mut ext_end = candidate.end as usize;
    while let Some(next) = char_at(doc, ext_end) {
        if is_numeric_token_char(next) {
            ext_end = ext_end.saturating_add(next.len_utf8());
        } else {
            break;
        }
    }

    // Exclude a single trailing sentence `.` or `,` only when immediately
    // followed by ASCII whitespace or EOF.
    let followed_by_ws_or_eof = char_at(doc, ext_end).is_none_or(|c| c.is_ascii_whitespace());
    if followed_by_ws_or_eof && ext_end > ext_start.saturating_add(1) {
        if let Some(last) = char_before(doc, ext_end) {
            if matches!(last, '.' | ',') {
                ext_end = ext_end.saturating_sub(1);
            }
        }
    }

    let ext_start_u32 =
        u32::try_from(ext_start).map_err(|_| FinanceRefuseReasonCode::SpanOutOfBounds)?;
    let ext_end_u32 =
        u32::try_from(ext_end).map_err(|_| FinanceRefuseReasonCode::SpanOutOfBounds)?;
    let extended = ByteSpan {
        start: ext_start_u32,
        end: ext_end_u32,
    };

    if has_forbidden_in_or_adjacent(doc, extended) || extended != candidate {
        return Err(FinanceRefuseReasonCode::SpanMismatch);
    }
    // Reject numeric tokens directly glued to alphabetic characters (e.g. `EUR100.00` or `100.00EUR`).
    if char_before(doc, ext_start).is_some_and(char::is_alphabetic)
        || char_at(doc, ext_end).is_some_and(char::is_alphabetic)
    {
        return Err(FinanceRefuseReasonCode::SpanMismatch);
    }

    Ok(slice)
}

/// Verifies a grounded text span: exact byte equality (`slice == expected_value`),
/// no forbidden characters, and Unicode `!ch.is_alphanumeric()` boundaries.
///
/// # Errors
///
/// Returns `SpanOutOfBounds` or `SpanMismatch`.
pub fn check_text_span(
    doc: &str,
    span: ByteSpan,
    expected_value: &str,
) -> Result<(), FinanceRefuseReasonCode> {
    let slice = extract_span(doc, span).map_err(|_| FinanceRefuseReasonCode::SpanOutOfBounds)?;
    if has_forbidden_in_or_adjacent(doc, span) {
        return Err(FinanceRefuseReasonCode::SpanMismatch);
    }
    if slice != expected_value {
        return Err(FinanceRefuseReasonCode::SpanMismatch);
    }
    if char_before(doc, span.start as usize).is_some_and(char::is_alphanumeric) {
        return Err(FinanceRefuseReasonCode::SpanMismatch);
    }
    if char_at(doc, span.end as usize).is_some_and(char::is_alphanumeric) {
        return Err(FinanceRefuseReasonCode::SpanMismatch);
    }
    Ok(())
}

/// Verifies a grounded date span's boundaries (`!ch.is_alphanumeric()` and not
/// `/`, `-`, `.`) and absence of forbidden characters, returning the slice.
///
/// # Errors
///
/// Returns `SpanOutOfBounds` or `SpanMismatch`.
pub fn check_date_span(doc: &str, span: ByteSpan) -> Result<&str, FinanceRefuseReasonCode> {
    let slice = extract_span(doc, span).map_err(|_| FinanceRefuseReasonCode::SpanOutOfBounds)?;
    if has_forbidden_in_or_adjacent(doc, span) {
        return Err(FinanceRefuseReasonCode::SpanMismatch);
    }
    let bad_boundary = |ch: char| ch.is_alphanumeric() || matches!(ch, '/' | '-' | '.');
    if char_before(doc, span.start as usize).is_some_and(bad_boundary) {
        return Err(FinanceRefuseReasonCode::SpanMismatch);
    }
    if char_at(doc, span.end as usize).is_some_and(bad_boundary) {
        return Err(FinanceRefuseReasonCode::SpanMismatch);
    }
    Ok(slice)
}

fn is_date_boundary_ok(line: &str, start: usize, end: usize) -> bool {
    let bad_boundary = |ch: char| ch.is_alphanumeric() || matches!(ch, '/' | '-' | '.');
    !char_before(line, start).is_some_and(bad_boundary)
        && !char_at(line, end).is_some_and(bad_boundary)
}

/// Returns `true` ONLY for explicit benign parenthesized statement notes such
/// as `(Note 4)`, `(Notes 2-3)`, `(See Note 1)`, `(Schedule A)`, `(in USD)`, or
/// `(unaudited)`. Never masks arbitrary parenthesized text with amounts like
/// `(Prior 1000)` or `(FY2024 500)`.
fn is_benign_paren_note(inner: &str) -> bool {
    let trimmed = inner.trim();
    if trimmed.is_empty() || trimmed.contains('(') || trimmed.contains(')') {
        return false;
    }
    if trimmed
        .chars()
        .any(|c| matches!(c, '$' | '€' | '£' | '¥' | '.' | ','))
    {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    let is_note_prefix = lower.starts_with("note ")
        || lower.starts_with("notes ")
        || lower.starts_with("see note ")
        || lower.starts_with("schedule ")
        || lower.starts_with("ref ")
        || lower == "unaudited"
        || lower == "audited"
        || lower == "restated";
    if is_note_prefix {
        return true;
    }
    if lower.starts_with("in ") && !trimmed.bytes().any(|b| b.is_ascii_digit()) {
        return true;
    }
    false
}

/// Returns a copy of `line` with §3.4 date spans and (when `mask_paren_notes`
/// is true) benign parenthesized text notes replaced by equal-byte-length ASCII
/// spaces so all remaining token byte offsets stay aligned with `line`.
#[must_use]
pub fn mask_dates_and_paren_notes_with_mode(line: &str, mask_paren_notes: bool) -> String {
    let mut masked = line.as_bytes().to_vec();

    // 1. Mask benign parenthesized text notes (statements only).
    if mask_paren_notes {
        let mut open_pos: Option<usize> = None;
        for (idx, ch) in line.char_indices() {
            if ch == '(' {
                open_pos = Some(idx);
            } else if ch == ')' {
                if let Some(start) = open_pos.take() {
                    let end = idx.saturating_add(1);
                    if let Some(inner) = line.get(start.saturating_add(1)..idx) {
                        if is_benign_paren_note(inner) {
                            if let Some(slice) = masked.get_mut(start..end) {
                                slice.fill(b' ');
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. Mask §3.4 ISO dates (`YYYY-MM-DD`, 10 ASCII bytes).
    for (idx, ch) in line.char_indices() {
        if ch.is_ascii_digit() {
            let end = idx.saturating_add(10);
            if let Some(cand) = line.get(idx..end) {
                if is_date_boundary_ok(line, idx, end) && parse_source_date(cand).is_some() {
                    if let Some(slice) = masked.get_mut(idx..end) {
                        slice.fill(b' ');
                    }
                }
            }
        }
    }

    // 3. Mask §3.4 English month-name dates (`Month D, YYYY` / `D Month YYYY`).
    let tokens: Vec<(usize, usize)> = split_ws_tokens(line);
    let mut i: usize = 0;
    while i.saturating_add(2) < tokens.len() {
        if let (Some(&(s0, _)), Some(&(_, e2))) = (tokens.get(i), tokens.get(i.saturating_add(2))) {
            if let Some(cand) = line.get(s0..e2) {
                let lead_stripped = cand.trim_start_matches(['[', '(']);
                let lead_offset = cand.len().saturating_sub(lead_stripped.len());
                let trimmed = lead_stripped.trim_end_matches(['.', ':', ';', ')', ']']);
                let start = s0.saturating_add(lead_offset);
                let end = start.saturating_add(trimmed.len());
                if is_date_boundary_ok(line, start, end) && parse_source_date(trimmed).is_some() {
                    if let Some(slice) = masked.get_mut(start..end) {
                        slice.fill(b' ');
                    }
                    i = i.saturating_add(3);
                    continue;
                }
            }
        }
        i = i.saturating_add(1);
    }

    String::from_utf8(masked).unwrap_or_else(|_| line.to_owned())
}

/// Backward-compatible convenience wrapper that masks dates and benign statement notes.
#[must_use]
pub fn mask_dates_and_paren_notes(line: &str) -> String {
    mask_dates_and_paren_notes_with_mode(line, true)
}

fn split_ws_tokens(line: &str) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut start: Option<usize> = None;
    for (idx, ch) in line.char_indices() {
        if ch.is_ascii_whitespace() {
            if let Some(s) = start.take() {
                out.push((s, idx));
            }
        } else if start.is_none() {
            start = Some(idx);
        }
    }
    if let Some(s) = start {
        out.push((s, line.len()));
    }
    out
}

/// Scans a single line for maximal numeric tokens, returning document-relative [`ByteSpan`]s.
///
/// When `mask_paren_notes` is true (statements), benign parenthesized text notes
/// like `(Note 4)` are masked before scanning; for invoices, `mask_paren_notes`
/// should be false so parenthesized tokens inside invoice rows are never dropped.
#[must_use]
pub fn scan_line_numeric_tokens_with_mode(
    line: &str,
    line_start: usize,
    mask_paren_notes: bool,
) -> Vec<ByteSpan> {
    let masked = mask_dates_and_paren_notes_with_mode(line, mask_paren_notes);
    let mut spans = Vec::new();
    let mut run_start: Option<usize> = None;

    for (idx, ch) in masked.char_indices() {
        if is_numeric_token_char(ch) {
            if run_start.is_none() {
                run_start = Some(idx);
            }
        } else if let Some(s) = run_start.take() {
            push_if_numeric_token(&masked, line_start, s, idx, &mut spans);
        }
    }
    if let Some(s) = run_start {
        push_if_numeric_token(&masked, line_start, s, masked.len(), &mut spans);
    }
    spans
}

/// Convenience wrapper scanning a statement line (masking dates and benign paren notes).
#[must_use]
pub fn scan_line_numeric_tokens(line: &str, line_start: usize) -> Vec<ByteSpan> {
    scan_line_numeric_tokens_with_mode(line, line_start, true)
}

fn push_if_numeric_token(
    masked: &str,
    line_start: usize,
    start: usize,
    mut end: usize,
    out: &mut Vec<ByteSpan>,
) {
    let followed_by_ws_or_eof = char_at(masked, end).is_none_or(|c| c.is_ascii_whitespace());
    if followed_by_ws_or_eof && end > start.saturating_add(1) {
        if let Some(last) = char_before(masked, end) {
            if matches!(last, '.' | ',') {
                end = end.saturating_sub(1);
            }
        }
    }
    let Some(tok) = masked.get(start..end) else {
        return;
    };
    if !tok.bytes().any(|b| b.is_ascii_digit()) {
        return;
    }
    // Only skip bare alphanumeric-attached identifiers like `INV-1001`, `Q4`, or `Item1`.
    // Never drop tokens that contain a currency symbol, decimal point, or thousands comma
    // (e.g., `USD1,200.00` or `$500.00USD`), which must remain visible to column guards.
    let looks_monetary = tok
        .chars()
        .any(|c| matches!(c, '$' | '€' | '£' | '¥' | '.' | ','));
    if !looks_monetary
        && (char_before(masked, start).is_some_and(char::is_alphabetic)
            || char_at(masked, end).is_some_and(char::is_alphabetic))
    {
        return;
    }
    let abs_start = line_start.saturating_add(start);
    let abs_end = line_start.saturating_add(end);
    if let (Ok(s_u32), Ok(e_u32)) = (u32::try_from(abs_start), u32::try_from(abs_end)) {
        out.push(ByteSpan {
            start: s_u32,
            end: e_u32,
        });
    }
}
