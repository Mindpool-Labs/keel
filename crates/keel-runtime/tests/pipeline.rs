//! Pipeline ordering, refusal paths, and key construction.

mod common;

use common::{config, pack_dir, policy, request, sql_output, FailingBackend, FixedBackend};
use keel_core::wire::{AbstainReasonCode, Dialect, KeelSqlResponseV1, RefuseReasonCode};
use keel_runtime::{
    generate, generate_prepared, load_pack, prepare_request, GenerateConfig, GenerationBounds,
    ModelRawOutput, PackManifestV1, PreparedOrRefused, RuntimeError,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn pack() -> Result<PackManifestV1, RuntimeError> {
    load_pack(&pack_dir().join("pack.json"))
}

fn good_sql() -> &'static str {
    "SELECT region, SUM(net_amount_cents) AS total_cents FROM analytics.orders GROUP BY region"
}

#[test]
fn unsupported_dialect_refuses_before_any_backend_call() -> TestResult {
    let pack = pack()?;
    let mut req = request();
    req.dialect = Dialect::Postgres;
    let mut backend = FixedBackend::new(sql_output(good_sql(), vec![-0.01]));
    let response = generate(&mut backend, &pack, &policy(), &req, &config(9000))?;
    assert_eq!(
        response,
        KeelSqlResponseV1::Refuse {
            schema_version: 1,
            dialect: Dialect::Postgres,
            reason_code: RefuseReasonCode::DialectUnsupported,
            provenance: common::provenance(),
        }
    );
    assert_eq!(
        backend.calls, 0,
        "backend must not run for an unsupported dialect"
    );
    Ok(())
}

#[test]
fn pack_mismatch_is_an_error_and_never_calls_backend() -> TestResult {
    let pack = pack()?;
    let mut req = request();
    req.pack_id = "other-pack".into();
    let mut backend = FixedBackend::new(sql_output(good_sql(), vec![-0.01]));
    let result = generate(&mut backend, &pack, &policy(), &req, &config(9000));
    assert!(matches!(result, Err(RuntimeError::PackMismatch)));
    assert_eq!(backend.calls, 0);
    Ok(())
}

#[test]
fn unsupported_request_schema_version_is_an_error() -> TestResult {
    let pack = pack()?;
    let mut req = request();
    req.schema_version = 2;
    let mut backend = FixedBackend::new(sql_output(good_sql(), vec![-0.01]));
    let result = generate(&mut backend, &pack, &policy(), &req, &config(9000));
    assert!(matches!(result, Err(RuntimeError::InvalidRequest(_))));
    assert_eq!(backend.calls, 0);
    Ok(())
}

#[test]
fn missing_weights_digest_is_a_config_error() -> TestResult {
    let pack = pack()?;
    let mut bad: GenerateConfig = config(9000);
    bad.provenance.weights_sha256 = None;
    let mut backend = FixedBackend::new(sql_output(good_sql(), vec![-0.01]));
    let result = generate(&mut backend, &pack, &policy(), &request(), &bad);
    assert!(matches!(
        result,
        Err(RuntimeError::InvalidConfig("weights_sha256_required"))
    ));
    assert_eq!(backend.calls, 0);
    Ok(())
}

#[test]
fn threshold_above_basis_point_scale_is_a_config_error() -> TestResult {
    let pack = pack()?;
    let mut backend = FixedBackend::new(sql_output(good_sql(), vec![-0.01]));
    let result = generate(&mut backend, &pack, &policy(), &request(), &config(10_001));
    assert!(matches!(
        result,
        Err(RuntimeError::InvalidConfig("min_score_bp_out_of_range"))
    ));
    Ok(())
}

#[test]
fn backend_failure_propagates_as_an_error() -> TestResult {
    let pack = pack()?;
    let result = generate(
        &mut FailingBackend,
        &pack,
        &policy(),
        &request(),
        &config(9000),
    );
    assert!(matches!(result, Err(RuntimeError::Backend(_))));
    Ok(())
}

#[test]
fn backend_receives_the_pack_input_and_output_bounds() -> TestResult {
    let pack = pack()?;
    let mut backend = FixedBackend::new(sql_output(good_sql(), vec![-0.01]));
    let response = generate(&mut backend, &pack, &policy(), &request(), &config(9000))?;
    assert!(matches!(response, KeelSqlResponseV1::Sql { .. }));
    assert_eq!(
        backend.last_bounds,
        Some(GenerationBounds {
            max_input_tokens: 4096,
            max_output_tokens: 512,
        })
    );
    Ok(())
}

#[test]
fn invalid_confidence_evidence_never_passes_at_zero_threshold() -> TestResult {
    let pack = pack()?;
    for logprobs in [
        vec![],
        vec![0.1],
        vec![f64::NAN],
        vec![-0.01, f64::INFINITY],
    ] {
        let mut backend = FixedBackend::new(sql_output(good_sql(), logprobs.clone()));
        let response = generate(&mut backend, &pack, &policy(), &request(), &config(0))?;
        assert!(
            matches!(
                response,
                KeelSqlResponseV1::Abstain {
                    reason_code: AbstainReasonCode::ModelOutputMalformed,
                    score_bp: 0,
                    ..
                }
            ),
            "passed with logprobs {logprobs:?}"
        );
    }
    Ok(())
}

#[test]
fn underflow_to_a_valid_zero_passes_only_at_a_zero_threshold() -> TestResult {
    let pack = pack()?;
    let mut backend = FixedBackend::new(sql_output(good_sql(), vec![-1000.0]));
    let response = generate(&mut backend, &pack, &policy(), &request(), &config(0))?;
    assert!(matches!(
        response,
        KeelSqlResponseV1::Sql { score_bp: 0, .. }
    ));
    let mut backend = FixedBackend::new(sql_output(good_sql(), vec![-1000.0]));
    let response = generate(&mut backend, &pack, &policy(), &request(), &config(1))?;
    assert!(matches!(
        response,
        KeelSqlResponseV1::Abstain {
            reason_code: AbstainReasonCode::LowConfidence,
            score_bp: 0,
            ..
        }
    ));
    Ok(())
}

#[test]
fn malformed_output_abstains_with_zero_score_even_with_logprobs() -> TestResult {
    let pack = pack()?;
    let raw = ModelRawOutput {
        text: "not json".into(),
        token_ids: Vec::new(),
        token_logprobs: vec![-0.01],
        truncated: false,
    };
    let mut backend = FixedBackend::new(raw);
    let response = generate(&mut backend, &pack, &policy(), &request(), &config(9000))?;
    assert!(matches!(
        response,
        KeelSqlResponseV1::Abstain {
            reason_code: AbstainReasonCode::ModelOutputMalformed,
            score_bp: 0,
            ..
        }
    ));
    Ok(())
}

#[test]
fn empty_policy_refuses_valid_looking_sql() -> TestResult {
    let pack = pack()?;
    let empty = keel_core::wire::KeelPolicyV1 {
        schema_version: 1,
        allowed_columns: vec![],
    };
    let mut backend = FixedBackend::new(sql_output(good_sql(), vec![-0.01]));
    let response = generate(&mut backend, &pack, &empty, &request(), &config(9000))?;
    assert!(matches!(response, KeelSqlResponseV1::Refuse { .. }));
    Ok(())
}

#[test]
fn prepare_refuses_an_unsupported_dialect_before_any_backend_call() -> TestResult {
    let pack = pack()?;
    let mut req = request();
    req.dialect = Dialect::Postgres;
    let prepared = prepare_request(&pack, &policy(), &req, &config(9000))?;
    assert!(matches!(
        prepared,
        PreparedOrRefused::Refused(KeelSqlResponseV1::Refuse {
            reason_code: RefuseReasonCode::DialectUnsupported,
            ..
        })
    ));
    Ok(())
}

#[test]
fn prepare_rejects_a_foreign_pack_before_any_backend_call() -> TestResult {
    let pack = pack()?;
    let mut req = request();
    req.pack_id = "other-pack".to_owned();
    let result = prepare_request(&pack, &policy(), &req, &config(9000));
    assert!(matches!(result, Err(RuntimeError::PackMismatch)));
    Ok(())
}

#[test]
fn prepared_then_generate_prepared_matches_generate() -> TestResult {
    let pack = pack()?;
    let req = request();
    let cfg = config(9000);
    let mut direct = FixedBackend::new(sql_output(good_sql(), vec![-0.01]));
    let expected = generate(&mut direct, &pack, &policy(), &req, &cfg)?;

    let mut backend = FixedBackend::new(sql_output(good_sql(), vec![-0.01]));
    let PreparedOrRefused::Prepared(prepared) = prepare_request(&pack, &policy(), &req, &cfg)?
    else {
        return Err("a valid request must prepare".into());
    };
    assert_eq!(backend.calls, 0);
    let actual = generate_prepared(&mut backend, *prepared)?;
    assert_eq!(actual, expected);
    assert_eq!(backend.calls, 1);
    Ok(())
}
