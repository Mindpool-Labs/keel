//! Result cells and the comparison rules used by the equivalence harness.
//!
//! Floats compare with `rtol = 1e-6` and `atol = 1e-9`. Integers and decimals
//! compare exactly, with no float step, so `1000000` never equals
//! `1000000.5`. Decimals compare after trailing zeros are removed. `NULL`
//! equals `NULL`. Integers and floats compare as numbers, so a `SUM` that
//! returns `HUGEINT` in one query and `DOUBLE` in another still matches.
//!
//! Exact equality, used for `ORDER BY` ties, has no tolerance at all. It is
//! the canonical form of a cell, so two cells are exact-equal when their
//! canonical forms are equal.

use std::collections::HashMap;

use duckdb::types::Value as DuckValue;

/// Relative tolerance for float comparison.
pub const RTOL: f64 = 1e-6;
/// Absolute tolerance for float comparison.
pub const ATOL: f64 = 1e-9;

/// Work budget for one multiset comparison. Past the budget, rows are not equal.
const MATCH_STEP_CAP: usize = 25_000_000;

/// One normalized result cell.
#[derive(Debug, Clone, PartialEq)]
pub enum Cell {
    Null,
    Bool(bool),
    Int(i128),
    Float(f64),
    /// Decimal text with trailing zeros removed.
    Decimal(String),
    Text(String),
    /// Any other type, kept as its `Debug` text. Equal text means equal cells.
    Other(String),
}

/// A result set with positional columns.
#[derive(Debug, Clone, PartialEq)]
pub struct ResultSet {
    pub columns: Vec<String>,
    pub rows: Vec<Vec<Cell>>,
}

impl Cell {
    /// Normalizes one `DuckDB` value.
    #[must_use]
    pub fn from_value(value: DuckValue) -> Self {
        match value {
            DuckValue::Null => Self::Null,
            DuckValue::Boolean(v) => Self::Bool(v),
            DuckValue::TinyInt(v) => Self::Int(i128::from(v)),
            DuckValue::SmallInt(v) => Self::Int(i128::from(v)),
            DuckValue::Int(v) => Self::Int(i128::from(v)),
            DuckValue::BigInt(v) => Self::Int(i128::from(v)),
            DuckValue::HugeInt(v) => Self::Int(v),
            DuckValue::UTinyInt(v) => Self::Int(i128::from(v)),
            DuckValue::USmallInt(v) => Self::Int(i128::from(v)),
            DuckValue::UInt(v) => Self::Int(i128::from(v)),
            DuckValue::UBigInt(v) => Self::Int(i128::from(v)),
            DuckValue::UHugeInt(v) => match i128::try_from(v) {
                Ok(small) => Self::Int(small),
                Err(_) => Self::Other(v.to_string()),
            },
            DuckValue::Float(v) => Self::Float(f64::from(v)),
            DuckValue::Double(v) => Self::Float(v),
            DuckValue::Decimal(v) => Self::Decimal(normalize_decimal(&v.to_string())),
            DuckValue::Text(v) => Self::Text(v),
            other => Self::Other(format!("{other:?}")),
        }
    }

    /// Returns the numeric value of an integer, float, or decimal cell.
    fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Int(v) => Some(int_to_f64(*v)),
            Self::Float(v) => Some(*v),
            Self::Decimal(text) => text.parse::<f64>().ok(),
            Self::Null | Self::Bool(_) | Self::Text(_) | Self::Other(_) => None,
        }
    }

    /// Returns the bucket key. Numeric cells share one key, because an integer
    /// may equal a float. Other kinds keep their own key.
    fn bucket(&self) -> String {
        match self {
            Self::Null => "N".to_owned(),
            Self::Bool(v) => format!("B{v}"),
            Self::Int(_) | Self::Float(_) | Self::Decimal(_) => "#".to_owned(),
            Self::Text(v) => format!("T{v}"),
            Self::Other(v) => format!("O{v}"),
        }
    }

    /// Estimates the bytes that this cell holds, for the result cap.
    pub(crate) fn approx_bytes(&self) -> usize {
        match self {
            Self::Null | Self::Bool(_) => 1,
            Self::Int(_) | Self::Float(_) => 16,
            Self::Decimal(text) | Self::Text(text) | Self::Other(text) => text.len(),
        }
    }
}

#[allow(clippy::cast_precision_loss)] // Tolerance comparison accepts the rounding.
fn int_to_f64(value: i128) -> f64 {
    value as f64
}

/// Removes trailing zeros after a decimal point, then the point itself.
#[must_use]
pub fn normalize_decimal(text: &str) -> String {
    if !text.contains('.') {
        return text.to_owned();
    }
    let trimmed = text.trim_end_matches('0').trim_end_matches('.');
    if trimmed == "-0" || trimmed.is_empty() {
        return "0".to_owned();
    }
    trimmed.to_owned()
}

/// Splits decimal text into a signed mantissa and a scale, exactly.
///
/// `"1000000.5"` becomes `(10000005, 1)`. Returns `None` for text that is not
/// plain decimal notation, or that does not fit an `i128`.
fn decimal_parts(text: &str) -> Option<(i128, u32)> {
    let (negative, digits) = match text.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, text),
    };
    let (whole, fraction) = digits.split_once('.').unwrap_or((digits, ""));
    if whole.is_empty() && fraction.is_empty() {
        return None;
    }
    if !whole
        .bytes()
        .chain(fraction.bytes())
        .all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let scale = u32::try_from(fraction.len()).ok()?;
    let mut mantissa: i128 = format!("{whole}{fraction}").parse().ok()?;
    if negative {
        mantissa = mantissa.checked_neg()?;
    }
    Some((mantissa, scale))
}

/// Returns true when decimal text equals the integer, using exact scaling.
///
/// The integer is scaled by `10^scale` in `i128`. Overflow means the decimal
/// cannot equal the integer, so the answer is false.
fn decimal_equals_int(text: &str, value: i128) -> bool {
    let Some((mantissa, scale)) = decimal_parts(text) else {
        return false;
    };
    if mantissa == 0 {
        return value == 0;
    }
    let Some(factor) = 10i128.checked_pow(scale) else {
        return false;
    };
    value.checked_mul(factor) == Some(mantissa)
}

/// Converts a float to an integer when it is whole and fits an `i128`.
fn float_as_int(value: f64) -> Option<i128> {
    if !value.is_finite() || value.fract() != 0.0 || value.abs() >= 1.7e38 {
        return None;
    }
    #[allow(clippy::cast_possible_truncation)] // Whole and within range, so exact.
    Some(value as i128)
}

/// Compares two floats with the harness tolerances.
#[must_use]
pub fn floats_equal(x: f64, y: f64) -> bool {
    if x.is_nan() || y.is_nan() {
        return x.is_nan() && y.is_nan();
    }
    if x.is_infinite() || y.is_infinite() {
        return x.total_cmp(&y).is_eq();
    }
    (x - y).abs() <= ATOL + RTOL * y.abs()
}

/// The canonical form of one cell, used for exact equality and hashing.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Canon {
    Null,
    Bool(bool),
    Int(i128),
    /// Decimal mantissa and scale, with a non-integral value.
    Fraction(i128, u32),
    /// Bit pattern of a finite non-integral float, or of an infinity or NaN.
    FloatBits(u64),
    Text(String),
    Other(String),
}

fn canon(cell: &Cell) -> Canon {
    match cell {
        Cell::Null => Canon::Null,
        Cell::Bool(v) => Canon::Bool(*v),
        Cell::Int(v) => Canon::Int(*v),
        Cell::Float(v) => {
            let v = if v.is_nan() { f64::NAN } else { *v };
            match float_as_int(v) {
                Some(whole) => Canon::Int(whole),
                None => Canon::FloatBits(v.to_bits()),
            }
        }
        Cell::Decimal(text) => match decimal_parts(text) {
            Some((mantissa, scale)) => decimal_canon(mantissa, scale),
            None => Canon::Other(text.clone()),
        },
        Cell::Text(v) => Canon::Text(v.clone()),
        Cell::Other(v) => Canon::Other(v.clone()),
    }
}

/// Removes trailing zeros from a decimal, then drops an integral scale.
fn decimal_canon(mut mantissa: i128, mut scale: u32) -> Canon {
    while scale > 0 && mantissa % 10 == 0 {
        mantissa /= 10;
        scale -= 1;
    }
    if scale == 0 {
        Canon::Int(mantissa)
    } else {
        Canon::Fraction(mantissa, scale)
    }
}

/// Compares two cells exactly. No tolerance applies.
#[must_use]
pub fn cells_exact_equal(a: &Cell, b: &Cell) -> bool {
    canon(a) == canon(b)
}

/// Compares two rows exactly, cell by cell.
#[must_use]
pub fn rows_exact_equal(a: &[Cell], b: &[Cell]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| cells_exact_equal(x, y))
}

/// Compares two cells. `NULL` equals `NULL`.
#[must_use]
pub fn cells_equal(a: &Cell, b: &Cell) -> bool {
    match (a, b) {
        (Cell::Null, Cell::Null) => true,
        (Cell::Bool(x), Cell::Bool(y)) => x == y,
        (Cell::Int(x), Cell::Int(y)) => x == y,
        (Cell::Int(x), Cell::Decimal(d)) | (Cell::Decimal(d), Cell::Int(x)) => {
            decimal_equals_int(d, *x)
        }
        (Cell::Decimal(x), Cell::Decimal(y))
        | (Cell::Text(x), Cell::Text(y))
        | (Cell::Other(x), Cell::Other(y)) => x == y,
        _ => match (a.as_f64(), b.as_f64()) {
            (Some(x), Some(y)) => floats_equal(x, y),
            _ => false,
        },
    }
}

/// Compares two rows positionally.
#[must_use]
pub fn rows_equal(a: &[Cell], b: &[Cell]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| cells_equal(x, y))
}

fn row_bucket(row: &[Cell]) -> String {
    row.iter()
        .map(Cell::bucket)
        .collect::<Vec<_>>()
        .join("\u{1f}")
}

fn row_canon(row: &[Cell]) -> Vec<Canon> {
    row.iter().map(canon).collect()
}

/// Compares two row lists as multisets, ignoring order.
///
/// Rows that are exactly equal pair first, in linear time. The remaining rows
/// form a bipartite graph. An edge joins two rows that compare equal under
/// the tolerances. Augmenting paths find a perfect matching when one exists,
/// so row order cannot change the verdict. The search stops at a fixed step
/// budget, and a search that runs out of budget is not equal.
#[must_use]
pub fn multiset_equal(a: &[Vec<Cell>], b: &[Vec<Cell>]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let n = a.len();
    let mut exact: HashMap<Vec<Canon>, Vec<usize>> = HashMap::new();
    for (index, row) in b.iter().enumerate() {
        exact.entry(row_canon(row)).or_default().push(index);
    }
    let mut match_left: Vec<Option<usize>> = vec![None; n];
    let mut match_right: Vec<Option<usize>> = vec![None; n];
    for (index, row) in a.iter().enumerate() {
        let partner = exact.get_mut(&row_canon(row)).and_then(Vec::pop);
        if let Some(right) = partner {
            match_left[index] = Some(right);
            match_right[right] = Some(index);
        }
    }

    let mut buckets: HashMap<String, Vec<usize>> = HashMap::new();
    for (index, row) in b.iter().enumerate() {
        buckets.entry(row_bucket(row)).or_default().push(index);
    }
    let mut matcher = Matcher {
        a,
        b,
        buckets,
        adjacency: vec![None; n],
        steps: 0,
    };
    let mut visited = vec![0usize; n];
    for index in 0..n {
        if match_left[index].is_some() {
            continue;
        }
        let stamp = index + 1;
        match matcher.augment(
            index,
            &mut match_left,
            &mut match_right,
            &mut visited,
            stamp,
        ) {
            Some(true) => {}
            Some(false) | None => return false,
        }
    }
    true
}

/// Holds the two row lists and the lazily built adjacency for one match.
struct Matcher<'a> {
    a: &'a [Vec<Cell>],
    b: &'a [Vec<Cell>],
    buckets: HashMap<String, Vec<usize>>,
    /// Right rows that compare equal to each left row. Built on first use.
    adjacency: Vec<Option<Vec<usize>>>,
    steps: usize,
}

impl Matcher<'_> {
    /// Builds the edges of one left row. Returns false when the budget runs out.
    fn ensure(&mut self, left: usize) -> bool {
        if self.adjacency[left].is_some() {
            return true;
        }
        let mut edges = Vec::new();
        let key = row_bucket(&self.a[left]);
        if let Some(candidates) = self.buckets.get(&key) {
            for &right in candidates {
                self.steps += 1;
                if self.steps > MATCH_STEP_CAP {
                    return false;
                }
                if rows_equal(&self.a[left], &self.b[right]) {
                    edges.push(right);
                }
            }
        }
        self.adjacency[left] = Some(edges);
        true
    }

    /// Searches for an augmenting path from one unmatched left row.
    ///
    /// The search is iterative, so a long path cannot exhaust the stack.
    /// Returns `None` when the step budget runs out.
    fn augment(
        &mut self,
        start: usize,
        match_left: &mut [Option<usize>],
        match_right: &mut [Option<usize>],
        visited: &mut [usize],
        stamp: usize,
    ) -> Option<bool> {
        if !self.ensure(start) {
            return None;
        }
        // Each frame is (left row, next edge). `via[k]` is the right row that
        // frame `k` takes to reach frame `k + 1`.
        let mut stack: Vec<(usize, usize)> = vec![(start, 0)];
        let mut via: Vec<usize> = Vec::new();
        while let Some(&(left, edge)) = stack.last() {
            let top = stack.len() - 1;
            let degree = self.adjacency[left].as_ref().map_or(0, Vec::len);
            if edge >= degree {
                stack.pop();
                via.pop();
                continue;
            }
            stack[top].1 += 1;
            self.steps += 1;
            if self.steps > MATCH_STEP_CAP {
                return None;
            }
            let right = *self.adjacency[left].as_ref()?.get(edge)?;
            if visited[right] == stamp {
                continue;
            }
            visited[right] = stamp;
            match match_right[right] {
                None => {
                    via.push(right);
                    for (frame, &(row, _)) in stack.iter().enumerate() {
                        let partner = via[frame];
                        match_left[row] = Some(partner);
                        match_right[partner] = Some(row);
                    }
                    return Some(true);
                }
                Some(next) => {
                    if !self.ensure(next) {
                        return None;
                    }
                    via.push(right);
                    stack.push((next, 0));
                }
            }
        }
        Some(false)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

    use super::{cells_equal, cells_exact_equal, multiset_equal, Cell};

    fn float_rows(values: &[f64]) -> Vec<Vec<Cell>> {
        values.iter().map(|v| vec![Cell::Float(*v)]).collect()
    }

    #[test]
    fn integer_and_decimal_with_a_half_are_not_equal() {
        let whole = Cell::Int(1_000_000);
        let half = Cell::Decimal("1000000.5".to_owned());
        assert!(!cells_equal(&whole, &half));
        assert!(!cells_equal(&half, &whole));
        assert!(!cells_exact_equal(&whole, &half));
    }

    #[test]
    fn integer_equals_a_decimal_with_the_same_value() {
        assert!(cells_equal(&Cell::Int(42), &Cell::Decimal("42".to_owned())));
        assert!(cells_equal(&Cell::Int(-7), &Cell::Decimal("-7".to_owned())));
        assert!(cells_equal(&Cell::Int(0), &Cell::Decimal("0".to_owned())));
    }

    #[test]
    fn decimal_scaling_is_exact_past_float_precision() {
        let big = 9_007_199_254_740_993_i128;
        let text = format!("{big}.0000001");
        assert!(!cells_equal(&Cell::Int(big), &Cell::Decimal(text)));
        assert!(!cells_equal(
            &Cell::Int(big),
            &Cell::Decimal("9007199254740992".to_owned())
        ));
    }

    #[test]
    fn exact_equality_has_no_float_tolerance() {
        let base = Cell::Float(1.0);
        let near = Cell::Float(1.0 + 1e-12);
        assert!(
            cells_equal(&base, &near),
            "tolerant compare keeps the tolerance"
        );
        assert!(!cells_exact_equal(&base, &near));
        assert!(cells_exact_equal(&Cell::Float(2.0), &Cell::Int(2)));
    }

    #[test]
    fn a_tolerant_match_is_rerouted_when_no_row_is_exact() {
        // 1000.0009 matches both right rows. 1000.0019 matches only 1000.0018.
        // No pair is exact, so only an augmenting path finds the perfect match.
        let a = float_rows(&[1000.0009, 1000.0019]);
        let b = float_rows(&[1000.0018, 1000.0]);
        assert!(multiset_equal(&a, &b));
        assert!(multiset_equal(&b, &a));
    }

    #[test]
    fn matching_is_independent_of_row_order() {
        // 1000.0009 matches both 1000.0 and 1000.0018. 1000.0018 matches only itself.
        // A greedy pass that pairs the first row with 1000.0018 strands the second.
        let a = float_rows(&[1000.0009, 1000.0018]);
        let b = float_rows(&[1000.0018, 1000.0]);
        assert!(multiset_equal(&a, &b));
        assert!(multiset_equal(&b, &a));
    }

    #[test]
    fn a_real_mismatch_stays_unequal() {
        let a = float_rows(&[1.0, 2.0]);
        let b = float_rows(&[1.0, 3.0]);
        assert!(!multiset_equal(&a, &b));
    }

    #[test]
    fn large_exact_multisets_match_in_linear_time() {
        let a: Vec<Vec<Cell>> = (0..20_000).map(|i| vec![Cell::Int(i)]).collect();
        let mut b = a.clone();
        b.reverse();
        assert!(multiset_equal(&a, &b));
    }
}
