//! Pure-Rust exact fixed-point decimal arithmetic (`i128` scaled mantissa).
//!
//! Zero IEEE-754 floating point, zero panics, zero indexing/slicing, and
//! overflow-checked arithmetic throughout.

use std::fmt;

use thiserror::Error;

use crate::iso4217::currency_symbol_matches;

/// Maximum integer digits for monetary amounts (`0..=999_999_999_999`).
const MAX_MONEY_INT_DIGITS: usize = 12;
/// Maximum integer digits for quantities (`0..=999_999_999`).
const MAX_QTY_INT_DIGITS: usize = 9;
/// Maximum fractional digits for quantities.
const MAX_QTY_FRAC_DIGITS: usize = 4;

/// Deterministic failure returned by decimal parsing or arithmetic.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum DecimalError {
    #[error("decimal syntax is invalid")]
    InvalidSyntax,
    #[error("decimal scale is invalid")]
    InvalidScale,
    #[error("currency symbol does not match document currency")]
    CurrencySymbolMismatch,
    #[error("decimal arithmetic overflow")]
    Overflow,
}

/// Exact fixed-point decimal representing `mantissa / 10^scale`.
///
/// Equality compares **numeric value** after rescaling to a common scale.
#[derive(Debug, Clone, Copy)]
pub struct ExactDecimal {
    mantissa: i128,
    scale: u8,
}

fn pow10_i128(exp: u8) -> Result<i128, DecimalError> {
    let mut acc: i128 = 1;
    let mut remaining = exp;
    while remaining > 0 {
        acc = acc.checked_mul(10).ok_or(DecimalError::Overflow)?;
        remaining = remaining.checked_sub(1).ok_or(DecimalError::Overflow)?;
    }
    Ok(acc)
}

impl PartialEq for ExactDecimal {
    fn eq(&self, other: &Self) -> bool {
        if self.mantissa == 0 && other.mantissa == 0 {
            return true;
        }
        if self.scale == other.scale {
            return self.mantissa == other.mantissa;
        }
        if self.scale < other.scale {
            let Some(diff) = other.scale.checked_sub(self.scale) else {
                return false;
            };
            let Ok(factor) = pow10_i128(diff) else {
                return false;
            };
            let Some(scaled) = self.mantissa.checked_mul(factor) else {
                return false;
            };
            scaled == other.mantissa
        } else {
            let Some(diff) = self.scale.checked_sub(other.scale) else {
                return false;
            };
            let Ok(factor) = pow10_i128(diff) else {
                return false;
            };
            let Some(scaled) = other.mantissa.checked_mul(factor) else {
                return false;
            };
            self.mantissa == scaled
        }
    }
}

impl Eq for ExactDecimal {}

impl ExactDecimal {
    /// Zero at the given scale.
    #[must_use]
    pub const fn zero(scale: u8) -> Self {
        Self { mantissa: 0, scale }
    }

    /// Raw scaled integer mantissa.
    #[must_use]
    pub const fn mantissa(self) -> i128 {
        self.mantissa
    }

    /// Decimal scale (number of fractional digits).
    #[must_use]
    pub const fn scale(self) -> u8 {
        self.scale
    }

    #[must_use]
    pub const fn is_zero(self) -> bool {
        self.mantissa == 0
    }

    #[must_use]
    pub const fn is_negative(self) -> bool {
        self.mantissa < 0
    }

    #[must_use]
    pub const fn is_positive(self) -> bool {
        self.mantissa > 0
    }

    /// Returns `|self|`, refusing on `i128::MIN` overflow.
    ///
    /// # Errors
    ///
    /// Returns [`DecimalError::Overflow`] if `mantissa == i128::MIN`.
    pub fn checked_abs(self) -> Result<Self, DecimalError> {
        Ok(Self {
            mantissa: self.mantissa.checked_abs().ok_or(DecimalError::Overflow)?,
            scale: self.scale,
        })
    }

    /// Rescales `self` to a larger or equal `target_scale`.
    ///
    /// # Errors
    ///
    /// Returns [`DecimalError::InvalidScale`] if `target_scale < self.scale`, or
    /// [`DecimalError::Overflow`] on multiplication overflow.
    pub fn rescale_up(self, target_scale: u8) -> Result<Self, DecimalError> {
        let diff = target_scale
            .checked_sub(self.scale)
            .ok_or(DecimalError::InvalidScale)?;
        let factor = pow10_i128(diff)?;
        let mantissa = self
            .mantissa
            .checked_mul(factor)
            .ok_or(DecimalError::Overflow)?;
        Ok(Self {
            mantissa,
            scale: target_scale,
        })
    }

    /// Checked addition at the maximum scale of `self` and `other`.
    ///
    /// # Errors
    ///
    /// Returns [`DecimalError::Overflow`] on overflow.
    pub fn checked_add(self, other: Self) -> Result<Self, DecimalError> {
        let scale = if self.scale >= other.scale {
            self.scale
        } else {
            other.scale
        };
        let lhs = self.rescale_up(scale)?;
        let rhs = other.rescale_up(scale)?;
        let mantissa = lhs
            .mantissa
            .checked_add(rhs.mantissa)
            .ok_or(DecimalError::Overflow)?;
        Ok(Self { mantissa, scale })
    }

    /// Checked subtraction at the maximum scale of `self` and `other`.
    ///
    /// # Errors
    ///
    /// Returns [`DecimalError::Overflow`] on overflow.
    pub fn checked_sub(self, other: Self) -> Result<Self, DecimalError> {
        let scale = if self.scale >= other.scale {
            self.scale
        } else {
            other.scale
        };
        let lhs = self.rescale_up(scale)?;
        let rhs = other.rescale_up(scale)?;
        let mantissa = lhs
            .mantissa
            .checked_sub(rhs.mantissa)
            .ok_or(DecimalError::Overflow)?;
        Ok(Self { mantissa, scale })
    }

    /// Exact multiplication followed by one single deterministic `half_even`
    /// rounding step to `target_scale`.
    ///
    /// # Errors
    ///
    /// Returns [`DecimalError::Overflow`] on intermediate overflow.
    pub fn mul_round_half_even(self, other: Self, target_scale: u8) -> Result<Self, DecimalError> {
        let raw_mantissa = self
            .mantissa
            .checked_mul(other.mantissa)
            .ok_or(DecimalError::Overflow)?;
        let raw_scale = self
            .scale
            .checked_add(other.scale)
            .ok_or(DecimalError::Overflow)?;

        if raw_scale <= target_scale {
            let diff = target_scale
                .checked_sub(raw_scale)
                .ok_or(DecimalError::Overflow)?;
            let factor = pow10_i128(diff)?;
            let mantissa = raw_mantissa
                .checked_mul(factor)
                .ok_or(DecimalError::Overflow)?;
            return Ok(Self {
                mantissa,
                scale: target_scale,
            });
        }

        let shift = raw_scale
            .checked_sub(target_scale)
            .ok_or(DecimalError::Overflow)?;
        let divisor = pow10_i128(shift)?;
        // `shift >= 1`, so `divisor` is a positive even power of 10 (`>= 10`).
        let half = divisor.checked_div(2).ok_or(DecimalError::Overflow)?;
        let quot = raw_mantissa
            .checked_div(divisor)
            .ok_or(DecimalError::Overflow)?;
        let rem = raw_mantissa
            .checked_rem(divisor)
            .ok_or(DecimalError::Overflow)?;
        let abs_rem = rem.checked_abs().ok_or(DecimalError::Overflow)?;

        let step: i128 = if raw_mantissa < 0 { -1 } else { 1 };
        let rounded = match abs_rem.cmp(&half) {
            std::cmp::Ordering::Greater => quot.checked_add(step).ok_or(DecimalError::Overflow)?,
            std::cmp::Ordering::Equal => {
                // Tie: round to even.
                let parity = quot.checked_rem(2).ok_or(DecimalError::Overflow)?;
                if parity != 0 {
                    quot.checked_add(step).ok_or(DecimalError::Overflow)?
                } else {
                    quot
                }
            }
            std::cmp::Ordering::Less => quot,
        };

        Ok(Self {
            mantissa: rounded,
            scale: target_scale,
        })
    }

    /// Formats `self` in canonical fixed-scale wire form (`0.00`, `-45.50`, `15000`).
    #[must_use]
    pub fn format_fixed(self) -> String {
        if self.scale == 0 {
            return self.mantissa.to_string();
        }
        let Ok(divisor) = pow10_i128(self.scale) else {
            return String::new();
        };
        let negative = self.mantissa < 0;
        let abs_val = self.mantissa.unsigned_abs();
        let div_u = divisor.unsigned_abs();
        let whole = abs_val.checked_div(div_u).unwrap_or(0);
        let frac = abs_val.checked_rem(div_u).unwrap_or(0);
        let width = usize::from(self.scale);
        if negative {
            format!("-{whole}.{frac:0width$}")
        } else {
            format!("{whole}.{frac:0width$}")
        }
    }
}

impl fmt::Display for ExactDecimal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.format_fixed())
    }
}

fn parse_unsigned_digits(digits: &str) -> Result<i128, DecimalError> {
    if digits.is_empty() {
        return Err(DecimalError::InvalidSyntax);
    }
    let mut acc: i128 = 0;
    for byte in digits.bytes() {
        if !byte.is_ascii_digit() {
            return Err(DecimalError::InvalidSyntax);
        }
        let d = i128::from(byte.checked_sub(b'0').ok_or(DecimalError::InvalidSyntax)?);
        acc = acc
            .checked_mul(10)
            .and_then(|v| v.checked_add(d))
            .ok_or(DecimalError::Overflow)?;
    }
    Ok(acc)
}

fn check_no_leading_zeros(int_part: &str) -> Result<(), DecimalError> {
    if int_part.is_empty() {
        return Err(DecimalError::InvalidSyntax);
    }
    if int_part.len() > 1 && int_part.starts_with('0') {
        return Err(DecimalError::InvalidSyntax);
    }
    Ok(())
}

/// Parses a canonical wire monetary string (`scale` in `{0, 2}`).
///
/// Enforces:
/// - `scale == 2`: `^-?(0|[1-9][0-9]{0,11})\.[0-9]{2}$`
/// - `scale == 0`: `^-?(0|[1-9][0-9]{0,11})$`
/// - Rejects `-0`, `-0.00`, `+`, scientific notation, leading zeros, and wrong scale.
///
/// # Errors
///
/// Returns [`DecimalError`] if the string violates canonical wire format.
pub fn parse_canonical_money(
    input: &str,
    currency_scale: u8,
) -> Result<ExactDecimal, DecimalError> {
    if currency_scale != 0 && currency_scale != 2 {
        return Err(DecimalError::InvalidScale);
    }
    let (negative, rest) = match input.strip_prefix('-') {
        Some(stripped) => (true, stripped),
        None => (false, input),
    };
    if rest.is_empty() || rest.starts_with('+') {
        return Err(DecimalError::InvalidSyntax);
    }

    let (int_part, frac_part) = if currency_scale == 2 {
        let Some((i, f)) = rest.split_once('.') else {
            return Err(DecimalError::InvalidSyntax);
        };
        if f.len() != 2 || f.contains('.') {
            return Err(DecimalError::InvalidSyntax);
        }
        (i, f)
    } else {
        if rest.contains('.') {
            return Err(DecimalError::InvalidSyntax);
        }
        (rest, "")
    };

    if int_part.len() > MAX_MONEY_INT_DIGITS {
        return Err(DecimalError::Overflow);
    }
    check_no_leading_zeros(int_part)?;

    let int_val = parse_unsigned_digits(int_part)?;
    let frac_val = if frac_part.is_empty() {
        0
    } else {
        parse_unsigned_digits(frac_part)?
    };
    let factor = pow10_i128(currency_scale)?;
    let abs_mantissa = int_val
        .checked_mul(factor)
        .and_then(|v| v.checked_add(frac_val))
        .ok_or(DecimalError::Overflow)?;

    if negative && abs_mantissa == 0 {
        // Explicitly bans `-0` and `-0.00`.
        return Err(DecimalError::InvalidSyntax);
    }

    let mantissa = if negative {
        abs_mantissa.checked_neg().ok_or(DecimalError::Overflow)?
    } else {
        abs_mantissa
    };
    Ok(ExactDecimal {
        mantissa,
        scale: currency_scale,
    })
}

/// Parses a canonical wire `quantity` string (`^(0|[1-9][0-9]{0,8})(\.[0-9]{0,3}[1-9])?$`, `> 0`).
///
/// # Errors
///
/// Returns [`DecimalError`] if syntax, trailing zeros, scale, or positivity (`> 0`) fails.
pub fn parse_canonical_quantity(input: &str) -> Result<ExactDecimal, DecimalError> {
    if input.is_empty() || input.starts_with('-') || input.starts_with('+') {
        return Err(DecimalError::InvalidSyntax);
    }
    let (int_part, frac_part) = match input.split_once('.') {
        Some((i, f)) => {
            if f.is_empty() || f.len() > MAX_QTY_FRAC_DIGITS || f.ends_with('0') || f.contains('.')
            {
                return Err(DecimalError::InvalidSyntax);
            }
            (i, f)
        }
        None => (input, ""),
    };
    if int_part.len() > MAX_QTY_INT_DIGITS {
        return Err(DecimalError::Overflow);
    }
    check_no_leading_zeros(int_part)?;

    let scale = u8::try_from(frac_part.len()).map_err(|_| DecimalError::InvalidScale)?;
    let int_val = parse_unsigned_digits(int_part)?;
    let frac_val = if frac_part.is_empty() {
        0
    } else {
        parse_unsigned_digits(frac_part)?
    };
    let factor = pow10_i128(scale)?;
    let mantissa = int_val
        .checked_mul(factor)
        .and_then(|v| v.checked_add(frac_val))
        .ok_or(DecimalError::Overflow)?;
    if mantissa <= 0 {
        return Err(DecimalError::InvalidSyntax);
    }
    Ok(ExactDecimal { mantissa, scale })
}

/// Strips strict US/ISO 3-digit thousands grouping (`1,234,567`) from an integer part.
fn parse_grouped_integer(int_part: &str, max_digits: usize) -> Result<i128, DecimalError> {
    if int_part.is_empty() {
        return Err(DecimalError::InvalidSyntax);
    }
    if !int_part.contains(',') {
        if int_part.len() > max_digits {
            return Err(DecimalError::Overflow);
        }
        check_no_leading_zeros(int_part)?;
        return parse_unsigned_digits(int_part);
    }

    let mut groups = int_part.split(',');
    let first = groups.next().ok_or(DecimalError::InvalidSyntax)?;
    if first.is_empty() || first.len() > 3 || first.starts_with('0') {
        return Err(DecimalError::InvalidSyntax);
    }
    let mut digits = String::with_capacity(int_part.len());
    for byte in first.bytes() {
        if !byte.is_ascii_digit() {
            return Err(DecimalError::InvalidSyntax);
        }
        digits.push(char::from(byte));
    }
    let mut has_tail = false;
    for group in groups {
        has_tail = true;
        if group.len() != 3 {
            return Err(DecimalError::InvalidSyntax);
        }
        for byte in group.bytes() {
            if !byte.is_ascii_digit() {
                return Err(DecimalError::InvalidSyntax);
            }
            digits.push(char::from(byte));
        }
    }
    if !has_tail || digits.len() > max_digits {
        return Err(DecimalError::Overflow);
    }
    parse_unsigned_digits(&digits)
}

/// Parses a maximal source numeric token (from [`crate::lexer`]) into an [`ExactDecimal`].
///
/// Enforces:
/// - Balanced accounting parentheses `( ... )` OR leading `-` (never both `(-100.00)`).
/// - Currency symbol attachment check (`$` for USD/CAD/AUD, `€` for EUR, `£` for GBP, `¥` for JPY;
///   disallowed for `is_quantity`).
/// - Strict 3-digit US/ISO thousands grouping (rejects `12,34.56`, `1'234.56`, `_`).
/// - Monetary fractional digits must be either `0` (rescaled to `currency_scale`) or exact
///   `currency_scale`.
///
/// # Errors
///
/// Returns [`DecimalError`] on any syntax, grouping, currency-symbol, scale, or overflow violation.
fn strip_sign_and_symbol<'a>(
    token: &'a str,
    expected_currency: &str,
    is_quantity: bool,
) -> Result<(bool, &'a str), DecimalError> {
    let (paren_neg, inner) = if let Some(rest) = token.strip_prefix('(') {
        let Some(unwrapped) = rest.strip_suffix(')') else {
            return Err(DecimalError::InvalidSyntax);
        };
        if unwrapped.is_empty() || unwrapped.contains('(') || unwrapped.contains(')') {
            return Err(DecimalError::InvalidSyntax);
        }
        (true, unwrapped)
    } else {
        if token.contains('(') || token.contains(')') {
            return Err(DecimalError::InvalidSyntax);
        }
        (false, token)
    };

    let (minus_neg, after_sign) = if let Some(rest) = inner.strip_prefix('-') {
        if paren_neg {
            return Err(DecimalError::InvalidSyntax);
        }
        (true, rest)
    } else {
        (false, inner)
    };
    let negative = paren_neg || minus_neg;
    if is_quantity && negative {
        return Err(DecimalError::InvalidSyntax);
    }
    if after_sign.starts_with('+') || after_sign.starts_with('-') {
        return Err(DecimalError::InvalidSyntax);
    }

    let mut chars = after_sign.chars();
    let first_ch = chars.next().ok_or(DecimalError::InvalidSyntax)?;
    let num_str = if matches!(first_ch, '$' | '€' | '£' | '¥') {
        if is_quantity {
            return Err(DecimalError::CurrencySymbolMismatch);
        }
        if !currency_symbol_matches(first_ch, expected_currency) {
            return Err(DecimalError::CurrencySymbolMismatch);
        }
        chars.as_str()
    } else {
        after_sign
    };
    Ok((negative, num_str))
}

/// Parses a maximal source numeric token (from [`crate::lexer`]) into an [`ExactDecimal`].
///
/// # Errors
///
/// Returns [`DecimalError`] on any syntax, grouping, currency-symbol, scale, or overflow violation.
pub fn parse_source_decimal(
    token: &str,
    expected_currency: &str,
    currency_scale: u8,
    is_quantity: bool,
) -> Result<ExactDecimal, DecimalError> {
    if token.is_empty() {
        return Err(DecimalError::InvalidSyntax);
    }
    if !is_quantity && currency_scale != 0 && currency_scale != 2 {
        return Err(DecimalError::InvalidScale);
    }

    let (negative, num_str) = strip_sign_and_symbol(token, expected_currency, is_quantity)?;

    if num_str.is_empty()
        || num_str.contains('\'')
        || num_str.contains('_')
        || num_str.contains('+')
        || num_str.contains('-')
    {
        return Err(DecimalError::InvalidSyntax);
    }

    let (int_part, frac_part) = match num_str.split_once('.') {
        Some((i, f)) => {
            if f.is_empty() || f.contains('.') {
                return Err(DecimalError::InvalidSyntax);
            }
            (i, f)
        }
        None => (num_str, ""),
    };

    let max_int = if is_quantity {
        MAX_QTY_INT_DIGITS
    } else {
        MAX_MONEY_INT_DIGITS
    };
    let int_val = parse_grouped_integer(int_part, max_int)?;

    if is_quantity {
        if frac_part.len() > MAX_QTY_FRAC_DIGITS {
            return Err(DecimalError::InvalidScale);
        }
        let scale = u8::try_from(frac_part.len()).map_err(|_| DecimalError::InvalidScale)?;
        let frac_val = if frac_part.is_empty() {
            0
        } else {
            parse_unsigned_digits(frac_part)?
        };
        let factor = pow10_i128(scale)?;
        let mantissa = int_val
            .checked_mul(factor)
            .and_then(|v| v.checked_add(frac_val))
            .ok_or(DecimalError::Overflow)?;
        if mantissa <= 0 {
            return Err(DecimalError::InvalidSyntax);
        }
        return Ok(ExactDecimal { mantissa, scale });
    }

    // Monetary amount: fractional digits must be 0 (whole units) or exact currency_scale.
    let frac_len = frac_part.len();
    if frac_len != 0 && frac_len != usize::from(currency_scale) {
        return Err(DecimalError::InvalidScale);
    }
    let parsed_scale = u8::try_from(frac_len).map_err(|_| DecimalError::InvalidScale)?;
    let frac_val = if frac_part.is_empty() {
        0
    } else {
        parse_unsigned_digits(frac_part)?
    };
    let factor = pow10_i128(parsed_scale)?;
    let abs_mantissa = int_val
        .checked_mul(factor)
        .and_then(|v| v.checked_add(frac_val))
        .ok_or(DecimalError::Overflow)?;
    let mantissa = if negative {
        abs_mantissa.checked_neg().ok_or(DecimalError::Overflow)?
    } else {
        abs_mantissa
    };
    let raw = ExactDecimal {
        mantissa,
        scale: parsed_scale,
    };
    raw.rescale_up(currency_scale)
}
