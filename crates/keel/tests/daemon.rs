#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;

use std::fs::{set_permissions, Permissions};
use std::io::{self, Cursor, Read, Write};
use std::net::Shutdown;
use std::os::unix::fs::{symlink, FileTypeExt, PermissionsExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::Path;
use std::process::{Command, Output};
use std::time::{Duration, Instant};

use common::{
    fixture as shared_fixture, policy_file, service, sql_request_value, validate_request_value,
    write_json, Fixture, MockBackend, MODEL_SQL, WEIGHTS,
};
use keel::daemon::{
    bind_socket, handle_connection, handle_connection_with_deadlines, serve_next, TimedStream,
};
use keel::service::Service;
use keel_core::hash::sha256_hex;
use keel_core::wire::KeelSqlResponseV1;
use serde_json::{json, Value};

/// A scratch directory with mode `0700`. The daemon requires a private parent.
fn fixture() -> Fixture {
    let fixture = shared_fixture();
    set_permissions(&fixture.root.0, Permissions::from_mode(0o700)).expect("chmod scratch");
    fixture
}

/// One parsed HTTP response.
#[derive(Debug)]
struct Reply {
    status: u16,
    headers: Vec<(String, String)>,
    body: String,
}

impl Reply {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(key, _)| key.eq_ignore_ascii_case(name))
            .map(|(_, value)| value.as_str())
    }

    fn json(&self) -> Value {
        serde_json::from_str(&self.body).expect("json body")
    }
}

fn parse_reply(bytes: &[u8]) -> Reply {
    let text = String::from_utf8(bytes.to_vec()).expect("utf-8 reply");
    let (head, body) = text.split_once("\r\n\r\n").expect("head and body");
    let mut lines = head.split("\r\n");
    let status_line = lines.next().expect("status line");
    assert!(status_line.starts_with("HTTP/1.1 "), "{status_line}");
    let status = status_line
        .split(' ')
        .nth(1)
        .expect("status code")
        .parse()
        .expect("numeric status");
    let headers: Vec<(String, String)> = lines
        .map(|line| {
            let (name, value) = line.split_once(": ").expect("header");
            (name.to_owned(), value.to_owned())
        })
        .collect();
    let reply = Reply {
        status,
        headers,
        body: body.to_owned(),
    };
    assert_eq!(reply.header("Connection"), Some("close"));
    assert_eq!(reply.header("Content-Type"), Some("application/json"));
    let length: usize = reply
        .header("Content-Length")
        .expect("length")
        .parse()
        .expect("numeric length");
    assert_eq!(length, reply.body.len(), "exact Content-Length");
    reply
}

/// Binds the socket in this thread, then serves `requests` connections on a worker.
fn start(service: Service<MockBackend>, socket: &Path, requests: usize) {
    let listener = bind_socket(socket).expect("bind socket");
    let mut service = service;
    std::thread::spawn(move || {
        for _ in 0..requests {
            if serve_next(&listener, &mut service).is_err() {
                return;
            }
        }
    });
}

/// An in-memory byte stream. The reads return the request, and the writes collect the reply.
struct Duplex {
    input: Cursor<Vec<u8>>,
    output: Vec<u8>,
}

impl Read for Duplex {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        self.input.read(buffer)
    }
}

impl Write for Duplex {
    fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
        self.output.write(buffer)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl TimedStream for Duplex {
    fn set_read_deadline(&mut self, _timeout: Option<Duration>) -> io::Result<()> {
        Ok(())
    }

    fn set_write_deadline(&mut self, _timeout: Option<Duration>) -> io::Result<()> {
        Ok(())
    }
}

/// A stream that waits `read_delay` before each read and `write_delay` before each
/// write, one byte at a time. Each call succeeds, so only a total deadline can stop it.
struct Slow {
    input: Vec<u8>,
    next: usize,
    output: Vec<u8>,
    read_delay: Duration,
    write_delay: Duration,
}

impl Read for Slow {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        std::thread::sleep(self.read_delay);
        if self.next >= self.input.len() {
            return Ok(0);
        }
        buffer[0] = self.input[self.next];
        self.next += 1;
        Ok(1)
    }
}

impl Write for Slow {
    fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
        std::thread::sleep(self.write_delay);
        self.output.push(buffer[0]);
        Ok(1)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl TimedStream for Slow {
    fn set_read_deadline(&mut self, _timeout: Option<Duration>) -> io::Result<()> {
        Ok(())
    }

    fn set_write_deadline(&mut self, _timeout: Option<Duration>) -> io::Result<()> {
        Ok(())
    }
}

/// Runs one request through the full connection handler over memory. A half-close
/// is the end of the input.
fn exchange(service: &mut Service<MockBackend>, raw: &[u8]) -> Reply {
    let mut duplex = Duplex {
        input: Cursor::new(raw.to_vec()),
        output: Vec::new(),
    };
    handle_connection(&mut duplex, service).expect("write reply");
    parse_reply(&duplex.output)
}

/// Sends raw bytes, half-closes, and reads the whole reply.
fn send(socket: &Path, raw: &[u8]) -> Reply {
    let mut stream = UnixStream::connect(socket).expect("connect");
    stream.write_all(raw).expect("write request");
    stream.shutdown(Shutdown::Write).expect("half close");
    let mut bytes = Vec::new();
    stream.read_to_end(&mut bytes).expect("read reply");
    parse_reply(&bytes)
}

fn request(method: &str, path: &str, body: &str) -> Vec<u8> {
    format!(
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .into_bytes()
}

fn get(path: &str) -> Vec<u8> {
    format!("GET {path} HTTP/1.1\r\nHost: localhost\r\n\r\n").into_bytes()
}

fn sql_body() -> String {
    sql_request_value().to_string()
}

// ---------------------------------------------------------------- socket binding

#[test]
fn socket_file_is_a_socket_with_mode_0600() {
    let fixture = fixture();
    let socket = fixture.root.0.join("d.sock");
    let _listener = bind_socket(&socket).expect("bind");
    let metadata = std::fs::symlink_metadata(&socket).expect("metadata");
    assert!(metadata.file_type().is_socket());
    assert_eq!(metadata.permissions().mode() & 0o777, 0o600);
}

#[test]
fn an_existing_socket_file_is_rejected() {
    let fixture = fixture();
    let socket = fixture.root.0.join("d.sock");
    let live = UnixListener::bind(&socket).expect("first bind");
    assert_eq!(bind_socket(&socket).err(), Some("socket_already_exists"));
    assert!(std::fs::symlink_metadata(&socket)
        .expect("socket still there")
        .file_type()
        .is_socket());
    drop(live);
}

#[test]
fn a_parent_directory_open_to_group_or_other_users_is_refused() {
    let fixture = fixture();
    for mode in [0o755, 0o750, 0o705] {
        let dir = fixture.root.0.join(format!("open-{mode:o}"));
        std::fs::create_dir(&dir).expect("dir");
        set_permissions(&dir, Permissions::from_mode(mode)).expect("chmod");
        let socket = dir.join("d.sock");
        assert_eq!(
            bind_socket(&socket).err(),
            Some("socket_parent_insecure"),
            "mode {mode:o}"
        );
        assert!(std::fs::symlink_metadata(&socket).is_err(), "mode {mode:o}");
    }
}

#[test]
fn a_regular_file_at_the_socket_path_is_never_removed() {
    let fixture = fixture();
    let socket = fixture.root.0.join("d.sock");
    std::fs::write(&socket, b"keep me").expect("file");
    assert_eq!(bind_socket(&socket).err(), Some("socket_already_exists"));
    assert_eq!(std::fs::read(&socket).expect("still there"), b"keep me");
}

#[test]
fn a_symlink_at_the_socket_path_is_never_removed() {
    let fixture = fixture();
    let target = fixture.root.0.join("target.txt");
    let socket = fixture.root.0.join("d.sock");
    std::fs::write(&target, b"target").expect("target");
    symlink(&target, &socket).expect("symlink");
    assert_eq!(bind_socket(&socket).err(), Some("socket_already_exists"));
    assert!(std::fs::symlink_metadata(&socket)
        .expect("link still there")
        .file_type()
        .is_symlink());
    assert_eq!(std::fs::read(&target).expect("target"), b"target");
}

#[test]
fn a_dot_dot_in_the_socket_path_is_refused() {
    let fixture = fixture();
    std::fs::create_dir_all(fixture.root.0.join("sub")).expect("sub");
    let socket = fixture.root.0.join("sub").join("..").join("d.sock");
    assert_eq!(bind_socket(&socket).err(), Some("socket_path_unsafe"));
}

#[test]
fn a_symlinked_parent_directory_is_refused() {
    let fixture = fixture();
    let real = fixture.root.0.join("real");
    std::fs::create_dir_all(&real).expect("real");
    let link = fixture.root.0.join("link");
    symlink(&real, &link).expect("link");
    assert_eq!(
        bind_socket(&link.join("d.sock")).err(),
        Some("socket_path_unsafe")
    );
}

#[test]
fn a_missing_parent_directory_is_refused() {
    let fixture = fixture();
    let socket = fixture.root.0.join("missing").join("d.sock");
    assert_eq!(bind_socket(&socket).err(), Some("socket_parent_missing"));
}

// ---------------------------------------------------------------- endpoints

#[test]
fn healthz_returns_ok() {
    let fixture = fixture();
    let mut svc = service(&fixture, MockBackend::answering(MODEL_SQL));
    let reply = exchange(&mut svc, &get("/healthz"));
    assert_eq!(reply.status, 200);
    assert_eq!(reply.json(), json!({"status": "ok"}));
}

#[test]
fn metadata_is_content_free_and_pinned() {
    let fixture = fixture();
    let mut svc = service(&fixture, MockBackend::answering(MODEL_SQL));
    let reply = exchange(&mut svc, &get("/v1/keel/metadata"));
    assert_eq!(reply.status, 200);
    assert_eq!(
        reply.json(),
        json!({
            "tier": "owned",
            "origin": "example/base-model",
            "license": "Apache-2.0",
            "pack_id": "sql-warehouse-v1",
            "weights_sha256": sha256_hex(WEIGHTS),
            "acceptance_sha256": fixture.pin,
            "accepted_dialects": ["duckdb"],
        })
    );
}

#[test]
fn validate_returns_sql_with_pinned_provenance_and_no_model_call() {
    let fixture = fixture();
    let backend = MockBackend::answering(MODEL_SQL);
    let calls = backend.calls.clone();
    let mut svc = service(&fixture, backend);
    let body = validate_request_value("SELECT region FROM analytics.orders").to_string();
    let reply = exchange(&mut svc, &request("POST", "/v1/keel/validate", &body));
    assert_eq!(reply.status, 200, "{}", reply.body);
    assert_eq!(reply.header("x-keel-status"), Some("sql"));
    let response: KeelSqlResponseV1 = serde_json::from_str(&reply.body).expect("response");
    let KeelSqlResponseV1::Sql {
        score_bp,
        provenance,
        ..
    } = response
    else {
        panic!("expected sql");
    };
    assert_eq!(score_bp, 10_000);
    assert_eq!(provenance.weights_sha256, Some(sha256_hex(WEIGHTS)));
    assert_eq!(provenance.acceptance_sha256, Some(fixture.pin.clone()));
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 0);
}

#[test]
fn validate_refuses_an_unauthorized_table_with_the_refuse_status() {
    let fixture = fixture();
    let mut svc = service(&fixture, MockBackend::answering(MODEL_SQL));
    let body = validate_request_value("SELECT x FROM finance.ledger").to_string();
    let reply = exchange(&mut svc, &request("POST", "/v1/keel/validate", &body));
    assert_eq!(reply.status, 200);
    assert_eq!(reply.header("x-keel-status"), Some("refuse"));
    assert_eq!(reply.json()["status"], json!("refuse"));
}

#[test]
fn validate_rejects_an_unknown_field_without_echoing_it() {
    let fixture = fixture();
    let mut svc = service(&fixture, MockBackend::answering(MODEL_SQL));
    let mut body = validate_request_value("SELECT 1");
    body["SENTINEL_FIELD_9d2c"] = json!(true);
    let reply = exchange(
        &mut svc,
        &request("POST", "/v1/keel/validate", &body.to_string()),
    );
    assert_eq!(reply.status, 400);
    assert_eq!(reply.json(), json!({"error": "invalid_json"}));
    assert!(!reply.body.contains("SENTINEL"));
}

#[test]
fn sql_returns_the_generated_query_with_the_sql_status() {
    let fixture = fixture();
    let backend = MockBackend::answering(MODEL_SQL);
    let calls = backend.calls.clone();
    let mut svc = service(&fixture, backend);
    let reply = exchange(&mut svc, &request("POST", "/v1/keel/sql", &sql_body()));
    assert_eq!(reply.status, 200, "{}", reply.body);
    assert_eq!(reply.header("x-keel-status"), Some("sql"));
    assert_eq!(reply.json()["status"], json!("sql"));
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
}

#[test]
fn sql_refuses_an_unsupported_dialect_before_the_model_runs() {
    let fixture = fixture();
    let backend = MockBackend::answering(MODEL_SQL);
    let calls = backend.calls.clone();
    let mut svc = service(&fixture, backend);
    let mut request_value = sql_request_value();
    request_value["dialect"] = json!("postgres");
    let reply = exchange(
        &mut svc,
        &request("POST", "/v1/keel/sql", &request_value.to_string()),
    );
    assert_eq!(reply.status, 200);
    assert_eq!(reply.header("x-keel-status"), Some("refuse"));
    assert_eq!(reply.json()["reason_code"], json!("dialect_unsupported"));
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 0);
}

#[test]
fn sql_abstains_on_low_confidence() {
    let fixture = fixture();
    let mut backend = MockBackend::answering(MODEL_SQL);
    backend.logprobs = vec![-3.0];
    let mut svc = service(&fixture, backend);
    let reply = exchange(&mut svc, &request("POST", "/v1/keel/sql", &sql_body()));
    assert_eq!(reply.status, 200);
    assert_eq!(reply.header("x-keel-status"), Some("abstain"));
    assert_eq!(reply.json()["reason_code"], json!("low_confidence"));
}

#[test]
fn sql_returns_a_fixed_500_when_the_backend_fails() {
    let fixture = fixture();
    let mut backend = MockBackend::answering(MODEL_SQL);
    backend.fail = true;
    let mut svc = service(&fixture, backend);
    let reply = exchange(&mut svc, &request("POST", "/v1/keel/sql", &sql_body()));
    assert_eq!(reply.status, 500);
    assert_eq!(reply.json(), json!({"error": "backend_fault"}));
    assert!(!reply.body.contains("mock failure"));
}

#[test]
fn sql_rejects_an_unknown_field_and_never_echoes_the_question() {
    let fixture = fixture();
    let mut svc = service(&fixture, MockBackend::answering(MODEL_SQL));
    let mut request_value = sql_request_value();
    request_value["extra"] = json!("x");
    let reply = exchange(
        &mut svc,
        &request("POST", "/v1/keel/sql", &request_value.to_string()),
    );
    assert_eq!(reply.status, 400);
    assert!(!reply.body.contains("SENTINEL"));
}

fn chat_body(messages: &Value) -> String {
    json!({"model": "keel-sql", "messages": messages}).to_string()
}

fn user_message() -> Value {
    json!([{"role": "user", "content": sql_request_value().to_string()}])
}

#[test]
fn chat_returns_an_openai_completion_wrapping_the_sql_response() {
    let fixture = fixture();
    let mut svc = service(&fixture, MockBackend::answering(MODEL_SQL));
    let body = json!({
        "model": "keel-sql",
        "messages": user_message(),
        "temperature": 0.9,
        "max_tokens": 4,
    })
    .to_string();
    let reply = exchange(&mut svc, &request("POST", "/v1/chat/completions", &body));
    assert_eq!(reply.status, 200, "{}", reply.body);
    assert_eq!(reply.header("x-keel-status"), Some("sql"));
    let value = reply.json();
    assert_eq!(value["id"], json!("keel-chatcmpl-1"));
    assert_eq!(value["object"], json!("chat.completion"));
    assert_eq!(value["model"], json!("keel-sql"));
    assert_eq!(value["choices"][0]["message"]["role"], json!("assistant"));
    assert_eq!(value["choices"][0]["finish_reason"], json!("stop"));
    let content = value["choices"][0]["message"]["content"]
        .as_str()
        .expect("content");
    let inner: KeelSqlResponseV1 = serde_json::from_str(content).expect("inner response");
    assert_eq!(inner.status_str(), "sql");
}

#[test]
fn chat_accepts_stream_false() {
    let fixture = fixture();
    let mut svc = service(&fixture, MockBackend::answering(MODEL_SQL));
    let body = json!({"model": "m", "messages": user_message(), "stream": false}).to_string();
    let reply = exchange(&mut svc, &request("POST", "/v1/chat/completions", &body));
    assert_eq!(reply.status, 200);
}

#[test]
fn chat_refuses_stream_true_without_calling_the_model() {
    let fixture = fixture();
    let backend = MockBackend::answering(MODEL_SQL);
    let calls = backend.calls.clone();
    let mut svc = service(&fixture, backend);
    let body = json!({"model": "m", "messages": user_message(), "stream": true}).to_string();
    let reply = exchange(&mut svc, &request("POST", "/v1/chat/completions", &body));
    assert_eq!(reply.status, 400);
    assert_eq!(reply.json(), json!({"error": "stream_unsupported"}));
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 0);
}

#[test]
fn chat_requires_exactly_one_user_message() {
    let fixture = fixture();
    let mut svc = service(&fixture, MockBackend::answering(MODEL_SQL));
    let two = json!([user_message()[0].clone(), user_message()[0].clone()]);
    let reply = exchange(
        &mut svc,
        &request("POST", "/v1/chat/completions", &chat_body(&two)),
    );
    assert_eq!(reply.status, 400);
    assert_eq!(reply.json(), json!({"error": "invalid_messages"}));

    let system = json!([{"role": "system", "content": "x"}]);
    let reply = exchange(
        &mut svc,
        &request("POST", "/v1/chat/completions", &chat_body(&system)),
    );
    assert_eq!(reply.status, 400);
    assert_eq!(reply.json(), json!({"error": "invalid_messages"}));
}

#[test]
fn chat_rejects_content_that_is_not_a_request() {
    let fixture = fixture();
    let mut svc = service(&fixture, MockBackend::answering(MODEL_SQL));
    let messages = json!([{"role": "user", "content": "SENTINEL_CONTENT_41ab not json"}]);
    let reply = exchange(
        &mut svc,
        &request("POST", "/v1/chat/completions", &chat_body(&messages)),
    );
    assert_eq!(reply.status, 400);
    assert_eq!(reply.json(), json!({"error": "invalid_request"}));
    assert!(!reply.body.contains("SENTINEL"));
}

#[test]
fn chat_rejects_unknown_top_level_and_message_fields() {
    let fixture = fixture();
    let mut svc = service(&fixture, MockBackend::answering(MODEL_SQL));
    let top = json!({"model": "m", "messages": user_message(), "user": "tenant-1"}).to_string();
    let reply = exchange(&mut svc, &request("POST", "/v1/chat/completions", &top));
    assert_eq!(reply.status, 400);
    assert_eq!(reply.json(), json!({"error": "invalid_json"}));

    let mut message = user_message();
    message[0]["name"] = json!("x");
    let nested = json!({"model": "m", "messages": message}).to_string();
    let reply = exchange(&mut svc, &request("POST", "/v1/chat/completions", &nested));
    assert_eq!(reply.status, 400);
    assert_eq!(reply.json(), json!({"error": "invalid_json"}));
}

#[test]
fn unknown_paths_return_404_and_wrong_methods_return_405_with_allow() {
    let fixture = fixture();
    let mut svc = service(&fixture, MockBackend::answering(MODEL_SQL));
    let missing = exchange(&mut svc, &get("/v1/nope"));
    assert_eq!(missing.status, 404);
    assert_eq!(missing.json(), json!({"error": "not_found"}));

    let wrong = exchange(&mut svc, &get("/v1/keel/sql"));
    assert_eq!(wrong.status, 405);
    assert_eq!(wrong.header("Allow"), Some("POST"));

    let wrong_get = exchange(&mut svc, &request("POST", "/healthz", "{}"));
    assert_eq!(wrong_get.status, 405);
    assert_eq!(wrong_get.header("Allow"), Some("GET"));
}

// ---------------------------------------------------------------- HTTP limits

fn raw_post(path: &str, length_header: &str, body: &str) -> Vec<u8> {
    format!("POST {path} HTTP/1.1\r\nHost: localhost\r\n{length_header}\r\n\r\n{body}").into_bytes()
}

#[test]
fn a_get_with_a_non_zero_body_is_refused() {
    let fixture = fixture();
    let mut svc = service(&fixture, MockBackend::answering(MODEL_SQL));
    let raw = b"GET /healthz HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\nhi";
    let reply = exchange(&mut svc, raw);
    assert_eq!(reply.status, 400);
    assert_eq!(reply.json(), json!({"error": "unexpected_body"}));
}

#[test]
fn a_post_without_content_length_is_refused() {
    let fixture = fixture();
    let mut svc = service(&fixture, MockBackend::answering(MODEL_SQL));
    let reply = exchange(
        &mut svc,
        b"POST /v1/keel/sql HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    assert_eq!(reply.status, 400);
    assert_eq!(reply.json(), json!({"error": "length_required"}));
}

#[test]
fn an_oversize_body_is_refused_before_it_is_read() {
    let fixture = fixture();
    let mut svc = service(&fixture, MockBackend::answering(MODEL_SQL));
    let reply = exchange(
        &mut svc,
        b"POST /v1/keel/sql HTTP/1.1\r\nHost: localhost\r\nContent-Length: 65537\r\n\r\n",
    );
    assert_eq!(reply.status, 413);
    assert_eq!(reply.json(), json!({"error": "payload_too_large"}));
}

#[test]
fn a_non_numeric_or_signed_content_length_is_refused() {
    let fixture = fixture();
    let mut svc = service(&fixture, MockBackend::answering(MODEL_SQL));
    let signed = raw_post("/v1/keel/sql", "Content-Length: +2", "{}");
    assert_eq!(exchange(&mut svc, &signed).status, 400);
    let words = raw_post("/v1/keel/sql", "Content-Length: two", "{}");
    assert_eq!(exchange(&mut svc, &words).status, 400);
}

#[test]
fn a_duplicate_content_length_is_refused() {
    let fixture = fixture();
    let mut svc = service(&fixture, MockBackend::answering(MODEL_SQL));
    let raw = raw_post(
        "/v1/keel/sql",
        "Content-Length: 2\r\nContent-Length: 2",
        "{}",
    );
    let reply = exchange(&mut svc, &raw);
    assert_eq!(reply.status, 400);
    assert_eq!(reply.json(), json!({"error": "invalid_content_length"}));
}

#[test]
fn transfer_encoding_is_refused_even_on_a_known_route() {
    let fixture = fixture();
    let mut svc = service(&fixture, MockBackend::answering(MODEL_SQL));
    let raw =
        b"POST /v1/keel/sql HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n";
    let reply = exchange(&mut svc, raw);
    assert_eq!(reply.status, 400);
    assert_eq!(
        reply.json(),
        json!({"error": "transfer_encoding_unsupported"})
    );
}

#[test]
fn a_truncated_body_is_refused() {
    let fixture = fixture();
    let mut svc = service(&fixture, MockBackend::answering(MODEL_SQL));
    let raw = raw_post(
        "/v1/keel/sql",
        "Content-Length: 500",
        "{\"schema_version\":1",
    );
    let reply = exchange(&mut svc, &raw);
    assert_eq!(reply.status, 400);
    assert_eq!(reply.json(), json!({"error": "malformed_request"}));
}

#[test]
fn a_malformed_request_line_is_refused() {
    let fixture = fixture();
    let mut svc = service(&fixture, MockBackend::answering(MODEL_SQL));
    assert_eq!(exchange(&mut svc, b"GARBAGE\r\n\r\n").status, 400);
    assert_eq!(
        exchange(&mut svc, b"GET /healthz HTTP/2.0\r\n\r\n").status,
        400
    );
    assert_eq!(
        exchange(&mut svc, b"GET healthz HTTP/1.1\r\n\r\n").status,
        400
    );
}

#[test]
fn a_bare_line_feed_in_the_head_is_refused() {
    let fixture = fixture();
    let mut svc = service(&fixture, MockBackend::answering(MODEL_SQL));
    let reply = exchange(&mut svc, b"GET /healthz HTTP/1.1\nHost: localhost\n\n");
    assert_eq!(reply.status, 400);
}

#[test]
fn a_head_over_eight_kib_is_refused_with_431() {
    let fixture = fixture();
    let mut svc = service(&fixture, MockBackend::answering(MODEL_SQL));
    let mut raw = b"GET /healthz HTTP/1.1\r\nX-Pad: ".to_vec();
    raw.resize(8 * 1024, b'a');
    let reply = exchange(&mut svc, &raw);
    assert_eq!(reply.status, 431);
    assert_eq!(reply.json(), json!({"error": "header_too_large"}));
}

#[test]
fn http_1_0_requests_are_served() {
    let fixture = fixture();
    let mut svc = service(&fixture, MockBackend::answering(MODEL_SQL));
    let reply = exchange(&mut svc, b"GET /healthz HTTP/1.0\r\n\r\n");
    assert_eq!(reply.status, 200);
}

#[test]
fn an_http_11_request_without_host_is_refused() {
    let fixture = fixture();
    let mut svc = service(&fixture, MockBackend::answering(MODEL_SQL));
    let reply = exchange(&mut svc, b"GET /healthz HTTP/1.1\r\n\r\n");
    assert_eq!(reply.status, 400);
    assert_eq!(reply.json(), json!({"error": "invalid_host"}));
}

#[test]
fn an_http_11_request_with_a_duplicate_host_is_refused() {
    let fixture = fixture();
    let mut svc = service(&fixture, MockBackend::answering(MODEL_SQL));
    let reply = exchange(
        &mut svc,
        b"GET /healthz HTTP/1.1\r\nHost: localhost\r\nhost: evil\r\n\r\n",
    );
    assert_eq!(reply.status, 400);
    assert_eq!(reply.json(), json!({"error": "invalid_host"}));
}

#[test]
fn an_http_11_request_with_an_empty_host_is_refused() {
    let fixture = fixture();
    let mut svc = service(&fixture, MockBackend::answering(MODEL_SQL));
    let reply = exchange(&mut svc, b"GET /healthz HTTP/1.1\r\nHost:  \r\n\r\n");
    assert_eq!(reply.status, 400);
    assert_eq!(reply.json(), json!({"error": "invalid_host"}));
}

#[test]
fn a_control_byte_in_a_header_value_is_refused() {
    let fixture = fixture();
    let mut svc = service(&fixture, MockBackend::answering(MODEL_SQL));
    for byte in [0x01u8, 0x0b, 0x7f] {
        let mut raw = b"GET /healthz HTTP/1.1\r\nHost: localhost\r\nX-Probe: a".to_vec();
        raw.push(byte);
        raw.extend_from_slice(b"b\r\n\r\n");
        let reply = exchange(&mut svc, &raw);
        assert_eq!(reply.status, 400, "byte {byte:#x}");
        assert_eq!(reply.json(), json!({"error": "malformed_request"}));
    }
}

#[test]
fn a_tab_in_a_header_value_is_allowed() {
    let fixture = fixture();
    let mut svc = service(&fixture, MockBackend::answering(MODEL_SQL));
    let reply = exchange(
        &mut svc,
        b"GET /healthz HTTP/1.1\r\nHost: localhost\r\nX-Probe: a\tb\r\n\r\n",
    );
    assert_eq!(reply.status, 200);
}

#[test]
fn a_slow_request_hits_the_absolute_deadline_even_though_each_read_succeeds() {
    let fixture = fixture();
    let mut svc = service(&fixture, MockBackend::answering(MODEL_SQL));
    let mut stream = Slow {
        input: get("/healthz").repeat(40),
        next: 0,
        output: Vec::new(),
        read_delay: Duration::from_millis(20),
        write_delay: Duration::ZERO,
    };
    let started = Instant::now();
    handle_connection_with_deadlines(
        &mut stream,
        &mut svc,
        Duration::from_millis(150),
        Duration::from_secs(5),
    )
    .expect("reply");
    assert!(started.elapsed() < Duration::from_secs(5));
    let reply = parse_reply(&stream.output);
    assert_eq!(reply.status, 408);
    assert_eq!(reply.json(), json!({"error": "request_timeout"}));
}

#[test]
fn a_slow_response_write_hits_the_response_deadline() {
    let fixture = fixture();
    let mut svc = service(&fixture, MockBackend::answering(MODEL_SQL));
    let mut stream = Slow {
        input: get("/healthz"),
        next: 0,
        output: Vec::new(),
        read_delay: Duration::ZERO,
        write_delay: Duration::from_millis(30),
    };
    let error = handle_connection_with_deadlines(
        &mut stream,
        &mut svc,
        Duration::from_secs(5),
        Duration::from_millis(100),
    )
    .expect_err("the write must time out");
    assert_eq!(error.kind(), io::ErrorKind::TimedOut);
}

#[test]
fn error_bodies_never_carry_request_content() {
    let fixture = fixture();
    let mut svc = service(&fixture, MockBackend::answering(MODEL_SQL));
    let bad = json!({"SENTINEL_QUERY_c0ffee": "SENTINEL_TABLE_b33f"}).to_string();
    let bodies = [
        exchange(&mut svc, &request("POST", "/v1/keel/sql", &bad)),
        exchange(&mut svc, &request("POST", "/v1/keel/validate", &bad)),
        exchange(&mut svc, &request("POST", "/v1/chat/completions", &bad)),
        exchange(&mut svc, &get("/SENTINEL_PATH_aa11")),
    ];
    for reply in bodies {
        assert!(!reply.body.contains("SENTINEL"), "{}", reply.body);
    }
}

#[test]
fn a_connection_that_sends_nothing_does_not_stop_the_daemon() {
    let fixture = fixture();
    let socket = fixture.root.0.join("d.sock");
    start(
        service(&fixture, MockBackend::answering(MODEL_SQL)),
        &socket,
        2,
    );
    let silent = UnixStream::connect(&socket).expect("connect");
    drop(silent);
    let reply = send(&socket, &get("/healthz"));
    assert_eq!(reply.status, 200);
}

// ---------------------------------------------------------------- startup

fn daemon_args(fixture: &Fixture, policy: &Path, socket: &Path, pin: &str) -> Vec<String> {
    vec![
        "daemon".into(),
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
        "--socket".into(),
        socket.display().to_string(),
    ]
}

fn run_keel(args: &[String]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_keel"))
        .args(args)
        .output()
        .expect("run keel")
}

#[test]
fn daemon_exits_two_on_a_bad_pin_and_never_binds() {
    let fixture = fixture();
    let policy = policy_file(&fixture.root.0);
    let socket = fixture.root.0.join("d.sock");
    let output = run_keel(&daemon_args(&fixture, &policy, &socket, &"0".repeat(64)));
    assert_eq!(output.status.code(), Some(2));
    assert_eq!(
        String::from_utf8_lossy(&output.stderr),
        "keel: error: acceptance_pin_mismatch\n"
    );
    assert!(!socket.exists());
}

#[test]
fn daemon_exits_two_on_malformed_policy_json_before_binding() {
    let fixture = fixture();
    let policy = fixture.root.0.join("policy.json");
    std::fs::write(&policy, b"{not json").expect("policy");
    let socket = fixture.root.0.join("d.sock");
    let output = run_keel(&daemon_args(&fixture, &policy, &socket, &fixture.pin));
    assert_eq!(output.status.code(), Some(2));
    assert_eq!(
        String::from_utf8_lossy(&output.stderr),
        "keel: error: policy_invalid_json\n"
    );
    assert!(!socket.exists());
}

#[test]
fn daemon_exits_two_on_a_policy_that_fails_normalization() {
    let fixture = fixture();
    let policy = write_json(
        &fixture.root.0.join("policy.json"),
        &json!({
            "schema_version": 1,
            "allowed_columns": [{"table": ["orders"], "column": "region"}]
        }),
    );
    let socket = fixture.root.0.join("d.sock");
    let output = run_keel(&daemon_args(&fixture, &policy, &socket, &fixture.pin));
    assert_eq!(output.status.code(), Some(2));
    assert_eq!(
        String::from_utf8_lossy(&output.stderr),
        "keel: error: policy_invalid\n"
    );
    assert!(!socket.exists());
}

#[cfg(not(feature = "checkpoint"))]
#[test]
fn daemon_reports_the_disabled_checkpoint_feature_and_never_binds() {
    let fixture = fixture();
    let policy = policy_file(&fixture.root.0);
    let socket = fixture.root.0.join("d.sock");
    let output = run_keel(&daemon_args(&fixture, &policy, &socket, &fixture.pin));
    assert_eq!(output.status.code(), Some(2));
    assert_eq!(
        String::from_utf8_lossy(&output.stderr),
        "keel: error: checkpoint_feature_disabled\n"
    );
    assert!(output.stdout.is_empty());
    assert!(!socket.exists());
}

#[cfg(feature = "checkpoint")]
#[test]
fn daemon_fails_closed_when_the_checkpoint_cannot_load() {
    let fixture = fixture();
    let policy = policy_file(&fixture.root.0);
    let socket = fixture.root.0.join("d.sock");
    let output = run_keel(&daemon_args(&fixture, &policy, &socket, &fixture.pin));
    assert_eq!(output.status.code(), Some(2));
    assert_eq!(
        String::from_utf8_lossy(&output.stderr),
        "keel: error: runtime_error\n"
    );
    assert!(output.stdout.is_empty());
    assert!(!socket.exists());
}

#[test]
fn a_unix_socket_round_trip_serves_healthz() {
    let fixture = fixture();
    let socket = fixture.root.0.join("d.sock");
    start(
        service(&fixture, MockBackend::answering(MODEL_SQL)),
        &socket,
        1,
    );
    let reply = send(&socket, &get("/healthz"));
    assert_eq!(reply.status, 200);
    assert_eq!(reply.json(), json!({"status": "ok"}));
}
