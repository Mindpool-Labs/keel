//! Single-statement parsing in the `DuckDB` dialect.

use sqlparser::ast::Statement;
use sqlparser::dialect::DuckDbDialect;
use sqlparser::parser::{Parser, ParserError};
use sqlparser::tokenizer::{Token, Tokenizer};

use keel_core::wire::RefuseReasonCode;

use crate::PARSER_RECURSION_LIMIT;

/// Maximum non-whitespace tokens in one candidate.
pub(crate) const MAX_TOKENS: usize = 2048;
/// Maximum parenthesis nesting depth in one candidate.
pub(crate) const MAX_PAREN_DEPTH: usize = 32;

/// Parses `sql` and requires exactly one statement.
///
/// The token budget runs first, so the parser never builds an owned tree
/// for an oversized candidate. The parser consumes every token. Trailing
/// tokens fail the parse.
///
/// # Errors
///
/// Returns `parse_error` for malformed input, `resource_limit_exceeded` when
/// the token budget, the nesting budget, or the recursion limit trips, and
/// `multi_statement` for two or more statements.
pub(crate) fn parse_single(sql: &str) -> Result<Statement, RefuseReasonCode> {
    let dialect = DuckDbDialect {};
    check_token_budget(sql)?;
    let mut statements = Parser::new(&dialect)
        .with_recursion_limit(PARSER_RECURSION_LIMIT)
        .try_with_sql(sql)
        .and_then(|mut parser| parser.parse_statements())
        .map_err(|error| map_parser_error(&error))?;
    match statements.len() {
        0 => Err(RefuseReasonCode::ParseError),
        1 => statements.pop().ok_or(RefuseReasonCode::ParseError),
        _ => Err(RefuseReasonCode::MultiStatement),
    }
}

/// Counts tokens and parenthesis depth before any parse.
///
/// A left-nested chain such as `a + a + ...` nests one level per term, so
/// the token cap also bounds the depth of the owned tree.
fn check_token_budget(sql: &str) -> Result<(), RefuseReasonCode> {
    let tokens = Tokenizer::new(&DuckDbDialect {}, sql)
        .tokenize()
        .map_err(|_| RefuseReasonCode::ParseError)?;
    let mut count = 0usize;
    let mut depth = 0usize;
    for token in &tokens {
        match token {
            Token::Whitespace(_) | Token::EOF => continue,
            Token::LParen => {
                depth += 1;
                if depth > MAX_PAREN_DEPTH {
                    return Err(RefuseReasonCode::ResourceLimitExceeded);
                }
            }
            Token::RParen => depth = depth.saturating_sub(1),
            _ => {}
        }
        count += 1;
        if count > MAX_TOKENS {
            return Err(RefuseReasonCode::ResourceLimitExceeded);
        }
    }
    Ok(())
}

fn map_parser_error(error: &ParserError) -> RefuseReasonCode {
    if matches!(error, ParserError::RecursionLimitExceeded) {
        RefuseReasonCode::ResourceLimitExceeded
    } else {
        RefuseReasonCode::ParseError
    }
}
