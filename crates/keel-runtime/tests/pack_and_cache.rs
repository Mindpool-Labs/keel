//! Pack loader rules and the public-prefix cache contract.

mod common;

use common::pack_dir;
use keel_core::hash::sha256_hex;
use keel_runtime::{
    load_pack, load_pack_json, PublicPrefixCache, PublicPrefixCacheLimits, PublicPrefixKey,
    RuntimeError,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn pack_value() -> Result<serde_json::Value, Box<dyn std::error::Error>> {
    let text = std::fs::read_to_string(pack_dir().join("pack.json"))?;
    Ok(serde_json::from_str(&text)?)
}

/// Applies one mutation to the frozen pack and loads the result.
fn load_mutated(
    mutate: impl FnOnce(&mut serde_json::Value),
) -> Result<keel_runtime::PackManifestV1, RuntimeError> {
    let mut value = pack_value().map_err(|_| RuntimeError::InvalidPack("fixture_unreadable"))?;
    mutate(&mut value);
    let bytes = serde_json::to_vec(&value).map_err(|_| RuntimeError::InvalidPack("fixture"))?;
    load_pack_json(&bytes)
}

#[test]
fn frozen_pack_loads_and_hash_matches_system_prompt() -> TestResult {
    let pack = load_pack(&pack_dir().join("pack.json"))?;
    assert_eq!(pack.pack_id(), "sql-warehouse-v1");
    assert_eq!(pack.max_input_tokens(), 4096);
    assert_eq!(pack.max_output_tokens(), 512);
    assert_eq!(
        sha256_hex(pack.system_prompt().as_bytes()),
        pack.system_prompt_sha256()
    );
    assert_eq!(pack.allowed_functions().len(), 31);
    Ok(())
}

#[test]
fn unknown_manifest_field_fails_to_load() {
    let result = load_mutated(|v| {
        v["extra"] = serde_json::json!(true);
    });
    assert!(matches!(result, Err(RuntimeError::PackJson(_))));
}

#[test]
fn edited_system_prompt_fails_the_hash_check() {
    let result = load_mutated(|v| {
        v["system_prompt"] = serde_json::json!("You are a helpful assistant.");
    });
    assert!(matches!(
        result,
        Err(RuntimeError::InvalidPack("system_prompt_sha256_mismatch"))
    ));
}

#[test]
fn nonzero_temperature_is_rejected() {
    let result = load_mutated(|v| v["temperature"] = serde_json::json!(0.7));
    assert!(matches!(
        result,
        Err(RuntimeError::InvalidPack("temperature_must_be_zero"))
    ));
}

#[test]
fn output_bound_outside_limits_is_rejected() {
    for bad in [0, 5000] {
        let result = load_mutated(|v| v["max_output_tokens"] = serde_json::json!(bad));
        assert!(matches!(
            result,
            Err(RuntimeError::InvalidPack("max_output_tokens_out_of_range"))
        ));
    }
}

#[test]
fn input_bound_of_zero_is_rejected() {
    let result = load_mutated(|v| v["max_input_tokens"] = serde_json::json!(0));
    assert!(matches!(
        result,
        Err(RuntimeError::InvalidPack("max_input_tokens_out_of_range"))
    ));
}

#[test]
fn function_outside_grammar_allowlist_is_rejected() {
    let result = load_mutated(|v| {
        if let Some(list) = v["allowed_functions"].as_array_mut() {
            list.push(serde_json::json!("read_csv"));
        }
    });
    assert!(matches!(
        result,
        Err(RuntimeError::InvalidPack(
            "allowed_functions_outside_grammar_allowlist"
        ))
    ));
}

#[test]
fn dialect_outside_the_accepted_set_is_rejected() {
    let result = load_mutated(|v| v["accepted_dialects"] = serde_json::json!(["postgres"]));
    assert!(matches!(
        result,
        Err(RuntimeError::InvalidPack("accepted_dialects_not_supported"))
    ));
}

#[test]
fn other_pack_identity_and_prompt_format_are_rejected() {
    let wrong_id = load_mutated(|v| v["pack_id"] = serde_json::json!("finance-v1"));
    assert!(matches!(
        wrong_id,
        Err(RuntimeError::InvalidPack("unsupported_pack_id"))
    ));
    let wrong_format = load_mutated(|v| v["prompt_format"] = serde_json::json!("other"));
    assert!(matches!(
        wrong_format,
        Err(RuntimeError::InvalidPack("unsupported_prompt_format"))
    ));
}

fn key(name: &str) -> PublicPrefixKey {
    PublicPrefixKey {
        pack_id: "sql-warehouse-v1".into(),
        weights_sha256: "w".repeat(64),
        prefix_token_sha256: name.repeat(64),
    }
}

#[test]
fn cache_limits_enforce_documented_bounds() {
    let defaults = PublicPrefixCacheLimits::default();
    assert_eq!((defaults.max_entries, defaults.max_bytes), (4, 512 << 20));
    let invalid = [
        PublicPrefixCacheLimits {
            max_entries: 17,
            max_bytes: 1,
        },
        PublicPrefixCacheLimits {
            max_entries: 1,
            max_bytes: 0,
        },
        PublicPrefixCacheLimits {
            max_entries: 1,
            max_bytes: (4 << 30) + 1,
        },
    ];
    for limits in invalid {
        assert!(matches!(
            PublicPrefixCache::<u8>::new(limits),
            Err(RuntimeError::InvalidCacheLimits)
        ));
    }
    assert!(PublicPrefixCache::<u8>::new(PublicPrefixCacheLimits {
        max_entries: 0,
        max_bytes: 0,
    })
    .is_ok());
}

#[test]
fn lru_eviction_is_deterministic_and_counted() -> TestResult {
    let run = || -> Result<_, RuntimeError> {
        let mut cache = PublicPrefixCache::new(PublicPrefixCacheLimits {
            max_entries: 3,
            max_bytes: 1000,
        })?;
        for name in ["a", "b", "c"] {
            assert!(cache.insert(key(name), name.to_owned(), 10));
        }
        assert!(cache.get(&key("a")).is_some());
        assert!(cache.insert(key("d"), "d".to_owned(), 10));
        let present: Vec<_> = ["a", "b", "c", "d"]
            .into_iter()
            .filter(|name| cache.get(&key(name)).is_some())
            .collect();
        Ok((present, cache.stats()))
    };
    let (present, _) = run()?;
    assert_eq!(present, ["a", "c", "d"]);
    let (_, stats) = run()?;
    assert_eq!(stats.evictions, 1);
    assert_eq!(stats.insertions, 4);
    Ok(())
}

#[test]
fn byte_cap_evicts_until_fit_and_rejects_oversized_snapshots() -> TestResult {
    let mut cache = PublicPrefixCache::new(PublicPrefixCacheLimits {
        max_entries: 8,
        max_bytes: 100,
    })?;
    assert!(cache.insert(key("a"), 'a', 40));
    assert!(cache.insert(key("b"), 'b', 40));
    assert!(cache.insert(key("c"), 'c', 50));
    assert_eq!(cache.stats().bytes, 90);
    assert_eq!(cache.stats().entries, 2);
    assert!(!cache.insert(key("big"), 'x', 101));
    assert_eq!(cache.stats().rejected, 1);
    Ok(())
}

#[test]
fn disabled_cache_rejects_every_snapshot_and_always_misses() -> TestResult {
    let mut cache = PublicPrefixCache::new(PublicPrefixCacheLimits {
        max_entries: 0,
        max_bytes: 0,
    })?;
    assert!(!cache.insert(key("a"), 1u8, 1));
    assert!(cache.get(&key("a")).is_none());
    let stats = cache.stats();
    assert_eq!((stats.rejected, stats.hits, stats.misses), (1, 0, 1));
    Ok(())
}

#[test]
fn keys_separate_pack_weights_and_prefix() -> TestResult {
    let mut cache = PublicPrefixCache::new(PublicPrefixCacheLimits::default())?;
    let base = key("a");
    assert!(cache.insert(base.clone(), 1u8, 1));
    let other_pack = PublicPrefixKey {
        pack_id: "finance-v1".into(),
        ..base.clone()
    };
    let other_weights = PublicPrefixKey {
        weights_sha256: "x".repeat(64),
        ..base.clone()
    };
    assert!(cache.get(&other_pack).is_none());
    assert!(cache.get(&other_weights).is_none());
    assert!(cache.get(&key("b")).is_none());
    assert_eq!(cache.get(&base), Some(&1));
    assert_eq!(cache.stats().hits, 1);
    Ok(())
}

fn scratch_dir(tag: &str) -> Result<std::path::PathBuf, Box<dyn std::error::Error>> {
    let dir = std::env::temp_dir().join(format!("keel-pack-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir)?;
    Ok(dir.canonicalize()?)
}

#[test]
fn oversized_pack_file_is_rejected_before_parsing() -> TestResult {
    let dir = scratch_dir("oversized")?;
    std::fs::write(dir.join("pack.json"), vec![b' '; 2 * 1024 * 1024])?;
    assert!(matches!(
        keel_runtime::load_pack(&dir.join("pack.json")),
        Err(RuntimeError::PackIo(_))
    ));
    Ok(())
}

#[cfg(unix)]
#[test]
fn symlinked_pack_file_is_rejected() -> TestResult {
    let dir = scratch_dir("symlink")?;
    let real = dir.join("real.json");
    std::fs::write(&real, std::fs::read(pack_dir().join("pack.json"))?)?;
    std::os::unix::fs::symlink(&real, dir.join("pack.json"))?;
    assert!(matches!(
        keel_runtime::load_pack(&dir.join("pack.json")),
        Err(RuntimeError::PackIo(_))
    ));
    Ok(())
}

#[test]
fn deserializing_a_pack_runs_the_frozen_rules() -> TestResult {
    let mut value = pack_value()?;
    value["temperature"] = serde_json::json!(0.7);
    let bytes = serde_json::to_vec(&value)?;
    assert!(serde_json::from_slice::<keel_runtime::PackManifestV1>(&bytes).is_err());
    let valid = pack_value()?;
    let bytes = serde_json::to_vec(&valid)?;
    let pack: keel_runtime::PackManifestV1 = serde_json::from_slice(&bytes)?;
    assert_eq!(pack.pack_id(), "sql-warehouse-v1");
    Ok(())
}
