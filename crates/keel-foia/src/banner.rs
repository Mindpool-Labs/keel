//! Keel strict NARA CUI banner profile (Spec 04 §4.2).
//!
//! `banner_marking` is `CUI//<CATS>` or `CUI//<CATS>//<LDCS>`:
//! - segment 0 is literally `CUI`;
//! - `<CATS>` is `1..=4` `/`-separated tokens `SP-<CAT>` or `<CAT>` from the
//!   24-entry NARA CUI Registry, no `<CAT>` twice (even across Basic and
//!   Specified), ALL `SP-` tokens before ALL Basic tokens (NARA CUI Marking
//!   Handbook v1.1), each group strictly ascending ASCII by `<CAT>`, and
//!   `SP-<CAT>` needs `specified_allowed` while `<CAT>` needs `basic_allowed`;
//! - `<LDCS>` is `1..=4` strictly ascending tokens from the 5 NARA LDCs with
//!   the mutual exclusions in [`ldc_set_is_exclusive`].
//!
//! Any failure is `invalid_cui_banner`.

use keel_core::foia::FoiaRefuseReasonCode;

use crate::catalog_data::{is_valid_nara_ldc, lookup_cui_category, CuiCategoryEntry, NARA_LDCS};

type Code = FoiaRefuseReasonCode;

/// Maximum tokens in banner segment 1 (categories) and segment 2 (LDCs).
pub const MAX_BANNER_TOKENS: usize = 4;

/// One banner category token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BannerCategory {
    pub entry: &'static CuiCategoryEntry,
    /// `true` for `SP-<CAT>`, `false` for bare Basic `<CAT>`.
    pub specified: bool,
}

/// A banner that passed the full Keel strict NARA CUI banner grammar.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedBanner {
    pub categories: Vec<BannerCategory>,
    /// Segment 2 LDCs in banner (ascending) order; empty when omitted.
    pub ldcs: Vec<&'static str>,
}

/// Returns the pinned `&'static` LDC literal equal to `token`.
fn static_ldc(token: &str) -> Option<&'static str> {
    NARA_LDCS.iter().copied().find(|l| *l == token)
}

/// Returns `true` when an LDC set satisfies the v1 mutual exclusions:
/// `DL ONLY` stands alone; `FED ONLY` never with `FEDCON`; `FEDCON` never with
/// `NOCON`.
#[must_use]
pub fn ldc_set_is_exclusive(ldcs: &[&str]) -> bool {
    let has = |l: &str| ldcs.contains(&l);
    let dl_only_alone = !has("DL ONLY") || ldcs.iter().all(|l| *l == "DL ONLY");
    dl_only_alone && !(has("FED ONLY") && has("FEDCON")) && !(has("FEDCON") && has("NOCON"))
}

fn split_tokens(segment: &str) -> Result<Vec<&str>, Code> {
    let tokens: Vec<&str> = segment.split('/').collect();
    if tokens.is_empty() || tokens.len() > MAX_BANNER_TOKENS || tokens.iter().any(|t| t.is_empty())
    {
        return Err(Code::InvalidCuiBanner);
    }
    Ok(tokens)
}

fn parse_categories(segment: &str) -> Result<Vec<BannerCategory>, Code> {
    let mut out: Vec<BannerCategory> = Vec::new();
    for token in split_tokens(segment)? {
        let (code, specified) = match token.strip_prefix("SP-") {
            Some(code) => (code, true),
            None => (token, false),
        };
        let entry = lookup_cui_category(code).ok_or(Code::InvalidCuiBanner)?;
        let allowed = if specified {
            entry.specified_allowed
        } else {
            entry.basic_allowed
        };
        if !allowed {
            return Err(Code::InvalidCuiBanner);
        }
        if let Some(prev) = out.last() {
            // SP- before Basic; strictly ascending by <CAT> inside each group.
            let ordered = match (prev.specified, specified) {
                (true, false) => true,
                (false, true) => false,
                _ => prev.entry.code < entry.code,
            };
            if !ordered {
                return Err(Code::InvalidCuiBanner);
            }
        }
        if out.iter().any(|c| c.entry.code == entry.code) {
            return Err(Code::InvalidCuiBanner);
        }
        out.push(BannerCategory { entry, specified });
    }
    Ok(out)
}

fn parse_ldcs(segment: &str) -> Result<Vec<&'static str>, Code> {
    let mut out: Vec<&'static str> = Vec::new();
    for token in split_tokens(segment)? {
        if !is_valid_nara_ldc(token) {
            return Err(Code::InvalidCuiBanner);
        }
        let ldc = static_ldc(token).ok_or(Code::InvalidCuiBanner)?;
        if out.last().is_some_and(|prev| *prev >= ldc) {
            return Err(Code::InvalidCuiBanner);
        }
        out.push(ldc);
    }
    if !ldc_set_is_exclusive(&out) {
        return Err(Code::InvalidCuiBanner);
    }
    Ok(out)
}

/// Parses `banner_marking` under the Keel strict NARA CUI banner profile.
///
/// # Errors
///
/// Returns `invalid_cui_banner` on any syntax, registry, order, or LDC fault.
pub fn parse_banner(banner: &str) -> Result<ParsedBanner, Code> {
    let segments: Vec<&str> = banner.split("//").collect();
    let (cats, ldcs) = match segments.as_slice() {
        ["CUI", cats] => (*cats, None),
        ["CUI", cats, ldcs] => (*cats, Some(*ldcs)),
        _ => return Err(Code::InvalidCuiBanner),
    };
    if cats.is_empty() || ldcs.is_some_and(str::is_empty) {
        return Err(Code::InvalidCuiBanner);
    }
    Ok(ParsedBanner {
        categories: parse_categories(cats)?,
        ldcs: match ldcs {
            Some(segment) => parse_ldcs(segment)?,
            None => Vec::new(),
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handbook_sort_order_and_authority() {
        assert!(parse_banner("CUI//SP-TAX/AG").is_ok());
        assert!(parse_banner("CUI//SP-BUDG/SP-TAX/AG/LEI").is_ok());
        assert!(parse_banner("CUI//PRVCY").is_ok());
        assert!(parse_banner("CUI//SP-PRVCY").is_ok());
        assert!(parse_banner("CUI//SP-TAX//NOFORN").is_ok());
        assert!(parse_banner("CUI//AG//FED ONLY/NOCON/NOFORN").is_ok());
        assert!(parse_banner("CUI//AG//DL ONLY").is_ok());
        for bad in [
            "CUI//AG/SP-TAX",
            "CUI//SP-TAX/SP-BUDG",
            "CUI//LEI/AG",
            "CUI//TAX",
            "CUI//SP-AG",
            "CUI//SP-PRVCY/PRVCY",
            "CUI//AG/AG",
            "CUI//NONE",
            "CUI//SP-TAX/AG/LEI/OPSEC/CRIT",
            "CUI",
            "CUI//",
            "CUI//AG//",
            "CUI//AG//NOFORN//X",
            "cui//AG",
            "CONTROLLED//AG",
            "CUI/AG",
            "CUI///AG",
            "CUI//AG/",
            "CUI// AG",
            "CUI//AG//NONE",
            "CUI//AG//NOFORN/DL ONLY",
            "CUI//AG//DL ONLY/NOFORN",
            "CUI//AG//FED ONLY/FEDCON",
            "CUI//AG//FEDCON/NOCON",
            "CUI//AG//NOFORN/NOFORN",
            "CUI//AG//NOFORN/NOCON",
            "CUI//AG//NF",
        ] {
            assert_eq!(parse_banner(bad), Err(Code::InvalidCuiBanner), "{bad}");
        }
    }

    #[test]
    fn ldc_exclusions() {
        assert!(ldc_set_is_exclusive(&[]));
        assert!(ldc_set_is_exclusive(&["DL ONLY"]));
        assert!(ldc_set_is_exclusive(&["FED ONLY", "NOCON", "NOFORN"]));
        assert!(!ldc_set_is_exclusive(&["DL ONLY", "NOFORN"]));
        assert!(!ldc_set_is_exclusive(&["FED ONLY", "FEDCON"]));
        assert!(!ldc_set_is_exclusive(&["FEDCON", "NOCON"]));
    }
}
