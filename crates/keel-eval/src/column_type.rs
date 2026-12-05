//! Closed set of column types that the sandbox can create.
//!
//! A column type from the wire is parsed into [`ColumnType`] before any DDL
//! is built. The DDL text comes only from the enum, so caller text never
//! reaches a `CREATE TABLE` statement.

use crate::error::EvalError;

/// One supported `DuckDB` scalar type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ColumnType {
    BigInt,
    Integer,
    SmallInt,
    TinyInt,
    HugeInt,
    Double,
    Real,
    Boolean,
    Varchar,
    Date,
    Timestamp,
    TimestampTz,
    Decimal { precision: u8, scale: u8 },
}

impl ColumnType {
    /// Parses one caller-supplied type name.
    ///
    /// Matching ignores ASCII case and extra whitespace. Any other text fails,
    /// including a trailing token such as `bigint, evil text`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError::InvalidColumnType`] for an unknown type, a
    /// malformed `DECIMAL` or `NUMERIC`, or trailing text.
    pub(crate) fn parse(raw: &str) -> Result<Self, EvalError> {
        let invalid = || EvalError::InvalidColumnType(raw.to_owned());
        let normalized = raw
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .to_ascii_uppercase();
        let simple = match normalized.as_str() {
            "BIGINT" => Some(Self::BigInt),
            "INTEGER" | "INT" => Some(Self::Integer),
            "SMALLINT" => Some(Self::SmallInt),
            "TINYINT" => Some(Self::TinyInt),
            "HUGEINT" => Some(Self::HugeInt),
            "DOUBLE" => Some(Self::Double),
            "REAL" | "FLOAT" => Some(Self::Real),
            "BOOLEAN" | "BOOL" => Some(Self::Boolean),
            "VARCHAR" | "TEXT" => Some(Self::Varchar),
            "DATE" => Some(Self::Date),
            "TIMESTAMP" => Some(Self::Timestamp),
            "TIMESTAMPTZ" | "TIMESTAMP WITH TIME ZONE" => Some(Self::TimestampTz),
            _ => None,
        };
        if let Some(column_type) = simple {
            return Ok(column_type);
        }
        let rest = normalized
            .strip_prefix("DECIMAL")
            .or_else(|| normalized.strip_prefix("NUMERIC"))
            .ok_or_else(invalid)?;
        let inner = rest
            .trim_start()
            .strip_prefix('(')
            .and_then(|text| text.strip_suffix(')'))
            .ok_or_else(invalid)?;
        let (precision, scale) = inner.split_once(',').ok_or_else(invalid)?;
        let precision = parse_digits(precision.trim()).ok_or_else(invalid)?;
        let scale = parse_digits(scale.trim()).ok_or_else(invalid)?;
        if !(1..=38).contains(&precision) || scale > precision {
            return Err(invalid());
        }
        Ok(Self::Decimal { precision, scale })
    }

    /// Returns the `DuckDB` spelling of this type.
    pub(crate) fn ddl(self) -> String {
        match self {
            Self::BigInt => "BIGINT".to_owned(),
            Self::Integer => "INTEGER".to_owned(),
            Self::SmallInt => "SMALLINT".to_owned(),
            Self::TinyInt => "TINYINT".to_owned(),
            Self::HugeInt => "HUGEINT".to_owned(),
            Self::Double => "DOUBLE".to_owned(),
            Self::Real => "REAL".to_owned(),
            Self::Boolean => "BOOLEAN".to_owned(),
            Self::Varchar => "VARCHAR".to_owned(),
            Self::Date => "DATE".to_owned(),
            Self::Timestamp => "TIMESTAMP".to_owned(),
            Self::TimestampTz => "TIMESTAMPTZ".to_owned(),
            Self::Decimal { precision, scale } => format!("DECIMAL({precision}, {scale})"),
        }
    }
}

/// Parses one to three ASCII digits into a `u8`.
fn parse_digits(text: &str) -> Option<u8> {
    if text.is_empty() || text.len() > 3 || !text.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    text.parse().ok()
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

    use super::ColumnType;

    #[test]
    fn simple_names_map_to_their_variants() {
        assert_eq!(ColumnType::parse("bigint").unwrap(), ColumnType::BigInt);
        assert_eq!(ColumnType::parse("INT").unwrap(), ColumnType::Integer);
        assert_eq!(ColumnType::parse("Text").unwrap(), ColumnType::Varchar);
        assert_eq!(ColumnType::parse("bool").unwrap(), ColumnType::Boolean);
        assert_eq!(ColumnType::parse("float").unwrap(), ColumnType::Real);
        assert_eq!(
            ColumnType::parse("timestamp  with time zone").unwrap(),
            ColumnType::TimestampTz
        );
    }

    #[test]
    fn decimal_takes_a_validated_precision_and_scale() {
        assert_eq!(
            ColumnType::parse("decimal(10, 2)").unwrap(),
            ColumnType::Decimal {
                precision: 10,
                scale: 2
            }
        );
        assert_eq!(
            ColumnType::parse("NUMERIC(38,38)").unwrap(),
            ColumnType::Decimal {
                precision: 38,
                scale: 38
            }
        );
    }

    #[test]
    fn decimal_bounds_are_enforced() {
        for raw in [
            "decimal(0, 0)",
            "decimal(39, 2)",
            "decimal(5, 6)",
            "decimal(-1, 0)",
            "decimal(+5, 2)",
            "decimal(5)",
            "decimal",
            "decimal(5, 2",
        ] {
            assert!(ColumnType::parse(raw).is_err(), "accepted {raw}");
        }
    }

    #[test]
    fn injection_shapes_are_rejected() {
        for raw in [
            "bigint, evil text",
            "bigint); DROP TABLE analytics.orders; --",
            "bigint trailing",
            "varchar; drop",
            "int) ; drop",
            "",
            "   ",
            "vårchar",
        ] {
            assert!(ColumnType::parse(raw).is_err(), "accepted {raw:?}");
        }
    }

    #[test]
    fn ddl_text_comes_only_from_the_enum() {
        assert_eq!(ColumnType::BigInt.ddl(), "BIGINT");
        assert_eq!(
            ColumnType::Decimal {
                precision: 10,
                scale: 2
            }
            .ddl(),
            "DECIMAL(10, 2)"
        );
    }
}
