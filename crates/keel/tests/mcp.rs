#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;

use std::io::Cursor;
use std::process::{Command, Output};
use std::sync::atomic::Ordering;

use common::{
    fixture, policy_file, service, validate_request_value, Fixture, MockBackend, MODEL_SQL,
};
use keel::mcp::{dispatch, serve, MAX_LINE_BYTES, PROTOCOL_VERSION};
use keel::service::Service;
use keel_core::wire::KeelSqlResponseV1;
use serde_json::{json, Value};

/// Runs one message through the dispatcher.
fn call(service: &mut Service<MockBackend>, message: &Value) -> Option<Value> {
    dispatch(service, message.to_string().as_bytes())
}

/// Runs raw input through the stdio loop and parses each output line.
fn run_stdio(service: &mut Service<MockBackend>, input: &[u8]) -> Vec<Value> {
    let mut output = Vec::new();
    serve(service, Cursor::new(input), &mut output).expect("serve");
    String::from_utf8(output)
        .expect("utf-8 output")
        .lines()
        .map(|line| {
            let value: Value = serde_json::from_str(line).expect("each stdout line is JSON");
            assert_eq!(value["jsonrpc"], json!("2.0"));
            value
        })
        .collect()
}

fn tool_call(name: &str, arguments: &Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": name, "arguments": arguments},
    })
}

fn tool_text(reply: &Value) -> Value {
    let text = reply["result"]["content"][0]["text"]
        .as_str()
        .expect("text content");
    serde_json::from_str(text).expect("tool text is JSON")
}

fn setup(backend: MockBackend) -> (Fixture, Service<MockBackend>) {
    let fixture = fixture();
    let service = service(&fixture, backend);
    (fixture, service)
}

// ---------------------------------------------------------------- protocol

#[test]
fn initialize_reports_the_protocol_and_the_tools_capability() {
    let (_fixture, mut service) = setup(MockBackend::answering(MODEL_SQL));
    let reply = call(
        &mut service,
        &json!({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {}}),
    )
    .expect("reply");
    assert_eq!(reply["id"], json!(0));
    assert_eq!(reply["result"]["protocolVersion"], json!(PROTOCOL_VERSION));
    assert_eq!(reply["result"]["protocolVersion"], json!("2024-11-05"));
    assert_eq!(reply["result"]["capabilities"], json!({"tools": {}}));
    assert_eq!(reply["result"]["serverInfo"]["name"], json!("keel"));
    assert_eq!(
        reply["result"]["serverInfo"]["version"],
        json!(env!("CARGO_PKG_VERSION"))
    );
}

#[test]
fn the_initialized_notification_gets_no_reply() {
    let (_fixture, mut service) = setup(MockBackend::answering(MODEL_SQL));
    let reply = call(
        &mut service,
        &json!({"jsonrpc": "2.0", "method": "notifications/initialized"}),
    );
    assert!(reply.is_none());
}

#[test]
fn an_unknown_notification_gets_no_reply() {
    let (_fixture, mut service) = setup(MockBackend::answering(MODEL_SQL));
    let reply = call(&mut service, &json!({"jsonrpc": "2.0", "method": "nope"}));
    assert!(reply.is_none());
}

#[test]
fn ping_returns_an_empty_result_and_echoes_a_string_id() {
    let (_fixture, mut service) = setup(MockBackend::answering(MODEL_SQL));
    let reply = call(
        &mut service,
        &json!({"jsonrpc": "2.0", "id": "abc", "method": "ping"}),
    )
    .expect("reply");
    assert_eq!(reply, json!({"jsonrpc": "2.0", "id": "abc", "result": {}}));
}

#[test]
fn tools_list_names_both_tools_with_object_schemas() {
    let (_fixture, mut service) = setup(MockBackend::answering(MODEL_SQL));
    let reply = call(
        &mut service,
        &json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
    )
    .expect("reply");
    let tools = reply["result"]["tools"].as_array().expect("tools");
    let names: Vec<&str> = tools
        .iter()
        .map(|tool| tool["name"].as_str().expect("name"))
        .collect();
    assert_eq!(names, ["keel_generate_sql", "keel_validate_sql"]);
    for tool in tools {
        assert!(tool["description"].is_string());
        assert_eq!(tool["inputSchema"]["type"], json!("object"));
        assert!(tool["inputSchema"]["properties"].is_object());
    }
}

#[test]
fn an_unknown_method_with_an_id_gets_method_not_found() {
    let (_fixture, mut service) = setup(MockBackend::answering(MODEL_SQL));
    let reply = call(
        &mut service,
        &json!({"jsonrpc": "2.0", "id": 9, "method": "resources/list"}),
    )
    .expect("reply");
    assert_eq!(reply["error"]["code"], json!(-32601));
    assert_eq!(reply["id"], json!(9));
}

#[test]
fn invalid_json_gets_a_parse_error_with_a_null_id() {
    let (_fixture, mut service) = setup(MockBackend::answering(MODEL_SQL));
    let reply = dispatch(&mut service, b"{not json").expect("reply");
    assert_eq!(reply["error"]["code"], json!(-32700));
    assert_eq!(reply["id"], Value::Null);
}

#[test]
fn a_missing_version_or_method_gets_invalid_request() {
    let (_fixture, mut service) = setup(MockBackend::answering(MODEL_SQL));
    let no_version = call(&mut service, &json!({"id": 1, "method": "ping"})).expect("reply");
    assert_eq!(no_version["error"]["code"], json!(-32600));
    let no_method = call(&mut service, &json!({"jsonrpc": "2.0", "id": 1})).expect("reply");
    assert_eq!(no_method["error"]["code"], json!(-32600));
}

#[test]
fn a_batch_array_gets_invalid_request() {
    let (_fixture, mut service) = setup(MockBackend::answering(MODEL_SQL));
    let reply = dispatch(
        &mut service,
        br#"[{"jsonrpc":"2.0","id":1,"method":"ping"}]"#,
    )
    .expect("reply");
    assert_eq!(reply["error"]["code"], json!(-32600));
}

#[test]
fn an_object_id_is_refused_as_invalid_request() {
    let (_fixture, mut service) = setup(MockBackend::answering(MODEL_SQL));
    let reply = call(
        &mut service,
        &json!({"jsonrpc": "2.0", "id": {"x": 1}, "method": "ping"}),
    )
    .expect("reply");
    assert_eq!(reply["error"]["code"], json!(-32600));
}

#[test]
fn scalar_or_array_params_on_a_parameterless_method_get_invalid_params() {
    let (_fixture, mut service) = setup(MockBackend::answering(MODEL_SQL));
    for (method, params) in [
        ("ping", json!(5)),
        ("ping", json!([])),
        ("initialize", json!("x")),
        ("tools/list", json!(true)),
    ] {
        let reply = call(
            &mut service,
            &json!({"jsonrpc": "2.0", "id": 4, "method": method, "params": params}),
        )
        .expect("reply");
        assert_eq!(reply["error"]["code"], json!(-32602), "{method} {params}");
        assert!(reply.get("result").is_none());
    }
}

#[test]
fn omitted_null_or_object_params_are_accepted_on_parameterless_methods() {
    let (_fixture, mut service) = setup(MockBackend::answering(MODEL_SQL));
    for params in [None, Some(Value::Null), Some(json!({}))] {
        let mut message = json!({"jsonrpc": "2.0", "id": 5, "method": "ping"});
        if let Some(params) = params {
            message["params"] = params;
        }
        let reply = call(&mut service, &message).expect("reply");
        assert_eq!(reply["result"], json!({}));
    }
}

#[test]
fn duplicate_envelope_keys_are_refused_fail_closed() {
    let (_fixture, mut service) = setup(MockBackend::answering(MODEL_SQL));
    let cases = [
        r#"{"jsonrpc":"2.0","id":1,"method":"ping","method":"tools/list"}"#,
        r#"{"jsonrpc":"2.0","id":1,"id":2,"method":"ping"}"#,
        r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"keel_validate_sql"},"params":{"name":"x"}}"#,
        r#"{"jsonrpc":"2.0","jsonrpc":"2.0","id":1,"method":"ping"}"#,
    ];
    for raw in cases {
        let reply = dispatch(&mut service, raw.as_bytes()).expect("reply");
        assert_eq!(reply["error"]["code"], json!(-32600), "{raw}");
        assert_eq!(reply["id"], Value::Null);
    }
}

#[test]
fn a_null_id_is_still_answered_and_an_absent_id_is_a_notification() {
    let (_fixture, mut service) = setup(MockBackend::answering(MODEL_SQL));
    let reply = call(
        &mut service,
        &json!({"jsonrpc": "2.0", "id": null, "method": "ping"}),
    )
    .expect("reply");
    assert_eq!(reply, json!({"jsonrpc": "2.0", "id": null, "result": {}}));
    assert!(call(&mut service, &json!({"jsonrpc": "2.0", "method": "ping"})).is_none());
}

// ---------------------------------------------------------------- tools

#[test]
fn validate_tool_returns_a_sql_response_as_text_content() {
    let (_fixture, mut service) = setup(MockBackend::answering(MODEL_SQL));
    let arguments = validate_request_value("SELECT region FROM analytics.orders");
    let reply = call(&mut service, &tool_call("keel_validate_sql", &arguments)).expect("reply");
    assert_eq!(reply["result"]["isError"], json!(false));
    let response: KeelSqlResponseV1 =
        serde_json::from_value(tool_text(&reply)).expect("sql response");
    assert_eq!(response.status_str(), "sql");
}

#[test]
fn generate_tool_runs_the_model_and_returns_the_sql_response() {
    let backend = MockBackend::answering(MODEL_SQL);
    let calls = backend.calls.clone();
    let (_fixture, mut service) = setup(backend);
    let arguments = common::sql_request_value();
    let reply = call(&mut service, &tool_call("keel_generate_sql", &arguments)).expect("reply");
    assert_eq!(reply["result"]["isError"], json!(false));
    assert_eq!(tool_text(&reply)["status"], json!("sql"));
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[test]
fn an_unknown_tool_gets_invalid_params() {
    let (_fixture, mut service) = setup(MockBackend::answering(MODEL_SQL));
    let reply = call(&mut service, &tool_call("drop_everything", &json!({}))).expect("reply");
    assert_eq!(reply["error"]["code"], json!(-32602));
}

#[test]
fn a_tool_call_without_a_name_gets_invalid_params() {
    let (_fixture, mut service) = setup(MockBackend::answering(MODEL_SQL));
    let reply = call(
        &mut service,
        &json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {}}),
    )
    .expect("reply");
    assert_eq!(reply["error"]["code"], json!(-32602));
}

#[test]
fn unknown_argument_fields_are_refused_without_echoing_them() {
    let backend = MockBackend::answering(MODEL_SQL);
    let calls = backend.calls.clone();
    let (_fixture, mut service) = setup(backend);
    let mut arguments = common::sql_request_value();
    arguments["SENTINEL_FIELD_51c7"] = json!(1);
    let reply = call(&mut service, &tool_call("keel_generate_sql", &arguments)).expect("reply");
    assert_eq!(reply["error"]["code"], json!(-32602));
    assert_eq!(reply["error"]["message"], json!("invalid arguments"));
    assert!(!reply.to_string().contains("SENTINEL"));
    assert_eq!(calls.load(Ordering::SeqCst), 0);
}

#[test]
fn a_pack_mismatch_gets_invalid_params_without_a_model_call() {
    let backend = MockBackend::answering(MODEL_SQL);
    let calls = backend.calls.clone();
    let (_fixture, mut service) = setup(backend);
    let mut arguments = common::sql_request_value();
    arguments["pack_id"] = json!("other-pack");
    let reply = call(&mut service, &tool_call("keel_generate_sql", &arguments)).expect("reply");
    assert_eq!(reply["error"]["code"], json!(-32602));
    assert_eq!(reply["error"]["message"], json!("invalid_request"));
    assert_eq!(calls.load(Ordering::SeqCst), 0);
}

#[test]
fn a_backend_failure_gets_a_fixed_internal_error() {
    let mut backend = MockBackend::answering(MODEL_SQL);
    backend.fail = true;
    let (_fixture, mut service) = setup(backend);
    let arguments = common::sql_request_value();
    let reply = call(&mut service, &tool_call("keel_generate_sql", &arguments)).expect("reply");
    assert_eq!(reply["error"]["code"], json!(-32603));
    assert_eq!(reply["error"]["message"], json!("backend_fault"));
    assert!(!reply.to_string().contains("mock failure"));
}

// ---------------------------------------------------------------- stdio

#[test]
fn stdio_answers_each_request_and_skips_notifications_and_blank_lines() {
    let (_fixture, mut service) = setup(MockBackend::answering(MODEL_SQL));
    let input = concat!(
        "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\"}\n",
        "\n",
        "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n",
        "   \n",
        "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"ping\"}\n",
    );
    let replies = run_stdio(&mut service, input.as_bytes());
    assert_eq!(replies.len(), 2);
    assert_eq!(replies[0]["id"], json!(1));
    assert_eq!(replies[1]["id"], json!(2));
}

#[test]
fn stdio_accepts_crlf_and_a_final_line_without_a_newline() {
    let (_fixture, mut service) = setup(MockBackend::answering(MODEL_SQL));
    let replies = run_stdio(
        &mut service,
        b"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"ping\"}\r\n{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"ping\"}",
    );
    assert_eq!(replies.len(), 2);
    assert_eq!(replies[1]["id"], json!(2));
}

/// A `ping` whose total line length, without the newline, is exactly `length`.
fn padded_ping(length: usize) -> String {
    let prefix = r#"{"jsonrpc":"2.0","id":7,"method":"ping","params":{"pad":""#;
    let suffix = r#""}}"#;
    let pad = length - prefix.len() - suffix.len();
    format!("{prefix}{}{suffix}", "p".repeat(pad))
}

#[test]
fn a_line_of_exactly_the_cap_is_served() {
    let (_fixture, mut service) = setup(MockBackend::answering(MODEL_SQL));
    let line = padded_ping(MAX_LINE_BYTES);
    assert_eq!(line.len(), MAX_LINE_BYTES);
    let replies = run_stdio(&mut service, format!("{line}\n").as_bytes());
    assert_eq!(
        replies,
        vec![json!({"jsonrpc": "2.0", "id": 7, "result": {}})]
    );
}

#[test]
fn a_line_one_byte_over_the_cap_gets_invalid_request_and_ends_the_session() {
    let (_fixture, mut service) = setup(MockBackend::answering(MODEL_SQL));
    let over = padded_ping(MAX_LINE_BYTES + 1);
    let input = format!("{over}\n{{\"jsonrpc\":\"2.0\",\"id\":8,\"method\":\"ping\"}}\n");
    let replies = run_stdio(&mut service, input.as_bytes());
    assert_eq!(replies.len(), 1);
    assert_eq!(replies[0]["error"]["code"], json!(-32600));
    assert_eq!(replies[0]["id"], Value::Null);
}

#[test]
fn a_huge_line_ends_the_session_and_the_reader_is_left_unread() {
    let (_fixture, mut service) = setup(MockBackend::answering(MODEL_SQL));
    let mut input = vec![b'x'; 4 * 1024 * 1024];
    input.push(b'\n');
    input.extend_from_slice(b"{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"ping\"}\n");
    let total = input.len() as u64;
    let mut cursor = Cursor::new(input);
    let mut output = Vec::new();
    serve(&mut service, &mut cursor, &mut output).expect("serve");
    assert!(cursor.position() < total, "the rest of the input was read");
    let text = String::from_utf8(output).expect("utf-8 output");
    let replies: Vec<Value> = text
        .lines()
        .map(|line| serde_json::from_str(line).expect("json reply"))
        .collect();
    assert_eq!(replies.len(), 1);
    assert_eq!(replies[0]["error"]["code"], json!(-32600));
}

#[test]
fn a_huge_line_at_end_of_input_gets_one_error_and_stops() {
    let (_fixture, mut service) = setup(MockBackend::answering(MODEL_SQL));
    let input = vec![b'y'; MAX_LINE_BYTES * 2];
    let replies = run_stdio(&mut service, &input);
    assert_eq!(replies.len(), 1);
    assert_eq!(replies[0]["error"]["code"], json!(-32600));
}

// ---------------------------------------------------------------- startup

fn mcp_args(fixture: &Fixture, policy: &std::path::Path, pin: &str) -> Vec<String> {
    vec![
        "mcp".into(),
        "--release-dir".into(),
        fixture.release_dir.display().to_string(),
        "--acceptance".into(),
        fixture.acceptance.display().to_string(),
        "--fit".into(),
        fixture.fit.display().to_string(),
        "--pinned-acceptance-sha256".into(),
        pin.into(),
        "--policy".into(),
        policy.display().to_string(),
    ]
}

fn run_keel(args: &[String]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_keel"))
        .args(args)
        .stdin(std::process::Stdio::null())
        .output()
        .expect("run keel")
}

#[test]
fn mcp_exits_two_on_a_bad_pin_with_empty_stdout() {
    let fixture = fixture();
    let policy = policy_file(&fixture.root.0);
    let output = run_keel(&mcp_args(&fixture, &policy, &"0".repeat(64)));
    assert_eq!(output.status.code(), Some(2));
    assert!(output.stdout.is_empty());
    assert_eq!(
        String::from_utf8_lossy(&output.stderr),
        "keel: error: acceptance_pin_mismatch\n"
    );
}

#[cfg(not(feature = "checkpoint"))]
#[test]
fn mcp_reports_the_disabled_checkpoint_feature_with_empty_stdout() {
    let fixture = fixture();
    let policy = policy_file(&fixture.root.0);
    let output = run_keel(&mcp_args(&fixture, &policy, &fixture.pin));
    assert_eq!(output.status.code(), Some(2));
    assert!(output.stdout.is_empty());
    assert_eq!(
        String::from_utf8_lossy(&output.stderr),
        "keel: error: checkpoint_feature_disabled\n"
    );
}

#[cfg(feature = "checkpoint")]
#[test]
fn mcp_fails_closed_when_the_checkpoint_cannot_load() {
    let fixture = fixture();
    let policy = policy_file(&fixture.root.0);
    let output = run_keel(&mcp_args(&fixture, &policy, &fixture.pin));
    assert_eq!(output.status.code(), Some(2));
    assert!(output.stdout.is_empty());
    assert_eq!(
        String::from_utf8_lossy(&output.stderr),
        "keel: error: runtime_error\n"
    );
}
