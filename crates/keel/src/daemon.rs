//! `keel daemon`: a local HTTP/1.1 server on a Unix domain socket.
//!
//! The socket file is `0600`, and its parent directory must be private (`0700`
//! or stricter, owned by the process user). Only that user can reach the socket.
//! The parser reads at most 8 KiB of request head and 64 KiB of body. It accepts
//! one request per connection and always answers with `Connection: close`. A
//! response carries a fixed error code and never a prompt, a schema, SQL, a table
//! name, or a parser message.

use std::fs;
use std::io::{self, Read, Write};
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Component, Path, PathBuf};
use std::time::{Duration, Instant};

use keel_core::fhir::KeelFhirResponseV1;
use keel_core::finance::{
    KeelFinanceExtractRequestV1, KeelFinanceResponseV1, KeelFinanceValidateRequestV1,
};
use keel_core::foia::KeelFoiaResponseV1;
use keel_core::json_guard::{check_no_duplicate_keys, JsonGuardError};
use keel_core::limits::MAX_REQUEST_BYTES;
use keel_core::oscal::{KeelOscalExtractRequestV1, KeelOscalResponseV1, OscalRefuseReasonCode};
use keel_core::wire::{KeelSqlRequestV1, KeelValidateRequestV1, PackKind};
use keel_fhir::{parse_fhir_extract_request, parse_fhir_validate_request};
use keel_foia::{parse_foia_extract_request, parse_foia_validate_request};
use keel_oscal::parse_oscal_validate_request;
use keel_runtime::GeneratorBackend;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::service::{Service, ServiceError};

/// Largest request head the parser reads, including the blank line (`8 KiB`).
pub const MAX_HEAD_BYTES: usize = 8 * 1024;
/// Time allowed to read one complete request, head and body, from accept.
pub const REQUEST_DEADLINE: Duration = Duration::from_secs(30);
/// Time allowed to read one complete `gov-foia-cui-v1` request, head and body, from accept.
pub const FOIA_REQUEST_DEADLINE: Duration = Duration::from_secs(5);
/// Time allowed to write one complete response.
pub const RESPONSE_DEADLINE: Duration = Duration::from_secs(30);
/// The mode of the socket file.
pub const SOCKET_MODE: u32 = 0o600;

/// A byte stream whose blocking reads and writes take a timeout for each call.
pub trait TimedStream: Read + Write {
    /// Sets the timeout for the next read. `None` waits without a limit.
    ///
    /// # Errors
    ///
    /// Returns an I/O error when the timeout cannot be set.
    fn set_read_deadline(&mut self, timeout: Option<Duration>) -> io::Result<()>;

    /// Sets the timeout for the next write. `None` waits without a limit.
    ///
    /// # Errors
    ///
    /// Returns an I/O error when the timeout cannot be set.
    fn set_write_deadline(&mut self, timeout: Option<Duration>) -> io::Result<()>;
}

impl TimedStream for UnixStream {
    fn set_read_deadline(&mut self, timeout: Option<Duration>) -> io::Result<()> {
        self.set_read_timeout(timeout)
    }

    fn set_write_deadline(&mut self, timeout: Option<Duration>) -> io::Result<()> {
        self.set_write_timeout(timeout)
    }
}

/// Applies one absolute deadline to every read or write made through it. Each
/// call gets only the time that remains, so a slow peer cannot extend the total.
struct Within<'a, S> {
    stream: &'a mut S,
    deadline: Instant,
}

impl<S> Within<'_, S> {
    fn remaining(&self) -> io::Result<Duration> {
        let remaining = self.deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            Err(io::ErrorKind::TimedOut.into())
        } else {
            Ok(remaining)
        }
    }
}

impl<S: TimedStream> Read for Within<'_, S> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let remaining = self.remaining()?;
        self.stream.set_read_deadline(Some(remaining))?;
        self.stream.read(buffer)
    }
}

impl<S: TimedStream> Write for Within<'_, S> {
    fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
        let remaining = self.remaining()?;
        self.stream.set_write_deadline(Some(remaining))?;
        self.stream.write(buffer)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.stream.flush()
    }
}

/// One HTTP response. The body is always JSON.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Response {
    /// The status code.
    pub status: u16,
    /// The `x-keel-status` header, when the body is a Keel response.
    pub keel_status: Option<&'static str>,
    /// The `Allow` header, on a `405`.
    pub allow: Option<&'static str>,
    /// When true, emits `Cache-Control: no-store`.
    pub no_store: bool,
    /// The JSON body.
    pub body: String,
}

impl Response {
    fn json(status: u16, body: &Value) -> Self {
        Self {
            status,
            keel_status: None,
            allow: None,
            no_store: false,
            body: body.to_string(),
        }
    }

    fn error(status: u16, code: &'static str) -> Self {
        Self::json(status, &json!({ "error": code }))
    }

    fn error_no_store(status: u16, code: &'static str) -> Self {
        Self {
            no_store: true,
            ..Self::error(status, code)
        }
    }

    fn keel(status: u16, response: &keel_core::wire::KeelSqlResponseV1) -> Self {
        let Ok(body) = serde_json::to_value(response) else {
            return Self::error(500, "backend_fault");
        };
        Self {
            status,
            keel_status: Some(response.status_str()),
            allow: None,
            no_store: false,
            body: body.to_string(),
        }
    }

    fn keel_finance(status: u16, response: &KeelFinanceResponseV1) -> Self {
        let Ok(body) = serde_json::to_value(response) else {
            return Self::error(500, "backend_fault");
        };
        Self {
            status,
            keel_status: Some(response.status_str()),
            allow: None,
            no_store: false,
            body: body.to_string(),
        }
    }

    fn keel_oscal(status: u16, response: &KeelOscalResponseV1) -> Self {
        let Ok(body) = serde_json::to_string(response) else {
            return Self::error(500, "backend_fault");
        };
        Self {
            status,
            keel_status: Some(response.status_str()),
            allow: None,
            no_store: false,
            body,
        }
    }

    fn keel_fhir(status: u16, response: &KeelFhirResponseV1) -> Self {
        let Ok(body) = serde_json::to_string(response) else {
            return Self::error_no_store(500, "backend_fault");
        };
        Self {
            status,
            keel_status: Some(response.status_str()),
            allow: None,
            no_store: true,
            body,
        }
    }

    /// Serializes `KeelFoiaResponseV1` directly to compact UTF-8 JSON bytes.
    fn keel_foia(status: u16, response: &KeelFoiaResponseV1) -> Self {
        let Ok(body) = serde_json::to_string(response) else {
            return Self::error_no_store(500, "backend_fault");
        };
        Self {
            status,
            keel_status: Some(foia_status_str(response)),
            allow: None,
            no_store: true,
            body,
        }
    }
}

/// The fixed `x-keel-status` value of a `gov-foia-cui-v1` response.
const fn foia_status_str(response: &KeelFoiaResponseV1) -> &'static str {
    match response {
        KeelFoiaResponseV1::Extract { .. } => "extract",
        KeelFoiaResponseV1::Abstain { .. } => "abstain",
        KeelFoiaResponseV1::Refuse { .. } => "refuse",
    }
}

/// The expected method of a known path for `sql-warehouse-v1`. `None` for an unknown path.
#[must_use]
pub fn route_method(path: &str) -> Option<&'static str> {
    route_method_for_kind(PackKind::SqlWarehouse, path)
}

/// The expected method of a known path for a given vertical pack kind.
#[must_use]
pub fn route_method_for_kind(kind: PackKind, path: &str) -> Option<&'static str> {
    match (kind, path) {
        (_, "/healthz" | "/v1/keel/metadata") => Some("GET"),
        (PackKind::SqlWarehouse, "/v1/keel/validate" | "/v1/keel/sql" | "/v1/chat/completions")
        | (PackKind::FinanceExtract, "/v1/keel/finance/extract" | "/v1/keel/finance/validate")
        | (PackKind::GovOscal, "/v1/keel/oscal/extract" | "/v1/keel/oscal/validate")
        | (PackKind::HealthcareFhir, "/v1/keel/fhir/extract" | "/v1/keel/fhir/validate")
        | (PackKind::GovFoiaCui, "/v1/keel/foia/extract" | "/v1/keel/foia/validate") => {
            Some("POST")
        }
        _ => None,
    }
}

/// Routes one request to its handler. It takes the full body and returns the response.
pub fn route<B: GeneratorBackend>(
    service: &mut Service<B>,
    method: &str,
    path: &str,
    body: &[u8],
) -> Response {
    let kind = service.pack_kind();
    let mut response = route_for_kind(service, kind, method, path, body);
    if kind == PackKind::GovFoiaCui {
        response.no_store = true;
    }
    response
}

fn route_for_kind<B: GeneratorBackend>(
    service: &mut Service<B>,
    kind: PackKind,
    method: &str,
    path: &str,
    body: &[u8],
) -> Response {
    match (kind, method, path) {
        (_, "GET", "/healthz") => Response::json(200, &json!({ "status": "ok" })),
        (_, "GET", "/v1/keel/metadata") => Response::json(200, &service.metadata()),
        (PackKind::SqlWarehouse, "POST", "/v1/keel/validate") => validate_route(service, body),
        (PackKind::SqlWarehouse, "POST", "/v1/keel/sql") => sql_route(service, body),
        (PackKind::SqlWarehouse, "POST", "/v1/chat/completions") => chat_route(service, body),
        (PackKind::FinanceExtract, "POST", "/v1/keel/finance/extract") => {
            finance_extract_route(service, body)
        }
        (PackKind::FinanceExtract, "POST", "/v1/keel/finance/validate") => {
            finance_validate_route(service, body)
        }
        (PackKind::GovOscal, "POST", "/v1/keel/oscal/extract") => {
            oscal_extract_route(service, body)
        }
        (PackKind::GovOscal, "POST", "/v1/keel/oscal/validate") => {
            oscal_validate_route(service, body)
        }
        (PackKind::HealthcareFhir, "POST", "/v1/keel/fhir/extract") => {
            fhir_extract_route(service, body)
        }
        (PackKind::HealthcareFhir, "POST", "/v1/keel/fhir/validate") => {
            fhir_validate_route(service, body)
        }
        (PackKind::GovFoiaCui, "POST", "/v1/keel/foia/extract") => {
            foia_extract_route(service, body)
        }
        (PackKind::GovFoiaCui, "POST", "/v1/keel/foia/validate") => {
            foia_validate_route(service, body)
        }
        _ => match route_method_for_kind(kind, path) {
            Some(allowed) => Response {
                allow: Some(allowed),
                ..Response::error(405, "method_not_allowed")
            },
            None => Response::error(404, "not_found"),
        },
    }
}

fn finance_extract_route<B: GeneratorBackend>(service: &mut Service<B>, body: &[u8]) -> Response {
    let request: KeelFinanceExtractRequestV1 = match serde_json::from_slice(body) {
        Ok(request) => request,
        Err(_) => return Response::error(400, "invalid_json"),
    };
    match service.extract_finance(&request) {
        Ok(response) => Response::keel_finance(200, &response),
        Err(error) => service_error(error),
    }
}

fn oscal_extract_route<B: GeneratorBackend>(service: &mut Service<B>, body: &[u8]) -> Response {
    match check_no_duplicate_keys(body) {
        Ok(()) => {}
        Err(JsonGuardError::DuplicateKey) => return Response::error(400, "duplicate_json_key"),
        Err(JsonGuardError::MalformedJson) => return Response::error(400, "invalid_json"),
    }
    let Ok(val) = serde_json::from_slice::<Value>(body) else {
        return Response::error(400, "invalid_json");
    };
    if !val.is_object() {
        return Response::error(400, "schema_violation");
    }
    let Ok(request) = serde_json::from_value::<KeelOscalExtractRequestV1>(val) else {
        return Response::error(400, "schema_violation");
    };
    match service.extract_oscal(&request) {
        Ok(response) => Response::keel_oscal(200, &response),
        Err(error) => service_error(error),
    }
}

fn oscal_validate_route<B: GeneratorBackend>(service: &Service<B>, body: &[u8]) -> Response {
    let request = match parse_oscal_validate_request(body) {
        Ok(request) => request,
        Err(OscalRefuseReasonCode::DuplicateJsonKey) => {
            return Response::error(400, "duplicate_json_key");
        }
        Err(OscalRefuseReasonCode::ParseError) => return Response::error(400, "invalid_json"),
        Err(_) => return Response::error(400, "schema_violation"),
    };
    match service.validate_oscal(&request) {
        Ok(response) => Response::keel_oscal(200, &response),
        Err(error) => service_error(error),
    }
}

fn fhir_extract_route<B: GeneratorBackend>(service: &mut Service<B>, body: &[u8]) -> Response {
    let request = match parse_fhir_extract_request(body) {
        Ok(request) => request,
        Err(err) => return Response::error_no_store(err.http_status(), err.code()),
    };
    match service.extract_fhir(&request) {
        Ok(response) => Response::keel_fhir(200, &response),
        Err(error) => Response {
            no_store: true,
            ..service_error(error)
        },
    }
}

fn fhir_validate_route<B: GeneratorBackend>(service: &Service<B>, body: &[u8]) -> Response {
    let request = match parse_fhir_validate_request(body) {
        Ok(request) => request,
        Err(err) => return Response::error_no_store(err.http_status(), err.code()),
    };
    match service.validate_fhir(&request) {
        Ok(response) => Response::keel_fhir(200, &response),
        Err(error) => Response {
            no_store: true,
            ..service_error(error)
        },
    }
}

/// Stage 0 owns the first decode of the raw body bytes. Any Stage 0 failure is a
/// content-free `400`/`413` with zero tokenizer or runtime calls.
fn foia_extract_route<B: GeneratorBackend>(service: &mut Service<B>, body: &[u8]) -> Response {
    let request = match parse_foia_extract_request(body) {
        Ok(request) => request,
        Err(err) => return Response::error_no_store(err.http_status(), err.code()),
    };
    match service.extract_foia(&request) {
        Ok(response) => Response::keel_foia(200, &response),
        Err(error) => Response {
            no_store: true,
            ..service_error(error)
        },
    }
}

fn foia_validate_route<B: GeneratorBackend>(service: &Service<B>, body: &[u8]) -> Response {
    let request = match parse_foia_validate_request(body) {
        Ok(request) => request,
        Err(err) => return Response::error_no_store(err.http_status(), err.code()),
    };
    match service.validate_foia(&request) {
        Ok(response) => Response::keel_foia(200, &response),
        Err(error) => Response {
            no_store: true,
            ..service_error(error)
        },
    }
}

fn finance_validate_route<B: GeneratorBackend>(service: &Service<B>, body: &[u8]) -> Response {
    let request: KeelFinanceValidateRequestV1 = match serde_json::from_slice(body) {
        Ok(request) => request,
        Err(_) => return Response::error(400, "invalid_json"),
    };
    match service.validate_finance(&request) {
        Ok(response) => Response::keel_finance(200, &response),
        Err(error) => service_error(error),
    }
}

fn validate_route<B: GeneratorBackend>(service: &Service<B>, body: &[u8]) -> Response {
    let request: KeelValidateRequestV1 = match serde_json::from_slice(body) {
        Ok(request) => request,
        Err(_) => return Response::error(400, "invalid_json"),
    };
    match service.validate_sql(&request) {
        Ok(response) => Response::keel(200, &response),
        Err(error) => service_error(error),
    }
}

fn sql_route<B: GeneratorBackend>(service: &mut Service<B>, body: &[u8]) -> Response {
    let request: KeelSqlRequestV1 = match serde_json::from_slice(body) {
        Ok(request) => request,
        Err(_) => return Response::error(400, "invalid_json"),
    };
    match service.generate_sql(&request) {
        Ok(response) => Response::keel(200, &response),
        Err(error) => service_error(error),
    }
}

fn service_error(error: ServiceError) -> Response {
    match error {
        ServiceError::Invalid(code) => Response::error(400, code),
        ServiceError::Backend => Response::error(500, "backend_fault"),
    }
}

/// The strict OpenAI-compatible chat request. Unknown fields fail to parse.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpenAiChatRequest {
    /// Echoed into the response.
    pub model: String,
    /// Exactly one `user` message is accepted.
    pub messages: Vec<ChatMessage>,
    /// Omitted or `false` is accepted. `true` is refused.
    pub stream: Option<bool>,
    /// Accepted and ignored. The pack settings decide.
    pub temperature: Option<f64>,
    /// Accepted and ignored. The pack settings decide.
    pub max_tokens: Option<u64>,
}

/// One chat message.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatMessage {
    /// The role. Only `user` is accepted.
    pub role: String,
    /// A serialized `KeelSqlRequestV1`.
    pub content: String,
}

fn chat_route<B: GeneratorBackend>(service: &mut Service<B>, body: &[u8]) -> Response {
    let request: OpenAiChatRequest = match serde_json::from_slice(body) {
        Ok(request) => request,
        Err(_) => return Response::error(400, "invalid_json"),
    };
    if request.stream == Some(true) {
        return Response::error(400, "stream_unsupported");
    }
    let [message] = request.messages.as_slice() else {
        return Response::error(400, "invalid_messages");
    };
    if message.role != "user" {
        return Response::error(400, "invalid_messages");
    }
    let inner: KeelSqlRequestV1 = match serde_json::from_str(&message.content) {
        Ok(inner) => inner,
        Err(_) => return Response::error(400, "invalid_request"),
    };
    let response = match service.generate_sql(&inner) {
        Ok(response) => response,
        Err(error) => return service_error(error),
    };
    let Ok(content) = serde_json::to_string(&response) else {
        return Response::error(500, "backend_fault");
    };
    let body = json!({
        "id": "keel-chatcmpl-1",
        "object": "chat.completion",
        "model": request.model,
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": content },
            "finish_reason": "stop",
        }],
    });
    Response {
        keel_status: Some(response.status_str()),
        ..Response::json(200, &body)
    }
}

/// One parsed request head.
#[derive(Debug, PartialEq, Eq)]
struct Head {
    method: String,
    path: String,
    content_length: Option<u64>,
}

/// One request read from the socket. The body is exactly `Content-Length` bytes.
#[derive(Debug, PartialEq, Eq)]
struct Request {
    method: String,
    path: String,
    body: Vec<u8>,
}

fn bad_request() -> Response {
    Response::error(400, "malformed_request")
}

/// Parses the request head. `head` ends with the blank line.
fn parse_head(head: &[u8]) -> Result<Head, Response> {
    let text = std::str::from_utf8(head).map_err(|_| bad_request())?;
    let text = text.strip_suffix("\r\n\r\n").ok_or_else(bad_request)?;
    let mut lines = text.split("\r\n");

    let request_line = lines.next().ok_or_else(bad_request)?;
    let mut parts = request_line.split(' ');
    let (Some(method), Some(path), Some(version), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return Err(bad_request());
    };
    if method.is_empty() || !method.bytes().all(|byte| byte.is_ascii_uppercase()) {
        return Err(bad_request());
    }
    if !path.starts_with('/') || !path.bytes().all(|byte| byte.is_ascii_graphic()) {
        return Err(bad_request());
    }
    if version != "HTTP/1.1" && version != "HTTP/1.0" {
        return Err(bad_request());
    }

    let http_11 = version == "HTTP/1.1";
    let mut content_length: Option<u64> = None;
    let mut host_headers = 0usize;
    let mut host_empty = false;
    for line in lines {
        if line.contains(['\r', '\n']) {
            return Err(bad_request());
        }
        let (name, raw_value) = line.split_once(':').ok_or_else(bad_request)?;
        if name.is_empty()
            || !name
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
        {
            return Err(bad_request());
        }
        if raw_value.bytes().any(is_prohibited_control) {
            return Err(bad_request());
        }
        let value = raw_value.trim_matches([' ', '\t']);
        if name.eq_ignore_ascii_case("transfer-encoding") {
            return Err(Response::error(400, "transfer_encoding_unsupported"));
        }
        if name.eq_ignore_ascii_case("content-encoding") {
            return Err(Response::error(400, "content_encoding_unsupported"));
        }
        if name.eq_ignore_ascii_case("host") {
            host_headers += 1;
            host_empty = value.is_empty();
        }
        if name.eq_ignore_ascii_case("content-length") {
            if content_length.is_some() {
                return Err(Response::error(400, "invalid_content_length"));
            }
            content_length = Some(parse_content_length(value)?);
        }
    }
    if http_11 && (host_headers != 1 || host_empty) {
        return Err(Response::error(400, "invalid_host"));
    }
    Ok(Head {
        method: method.to_owned(),
        path: path.to_owned(),
        content_length,
    })
}

/// A control byte other than horizontal tab, or DEL. No header value may hold one.
fn is_prohibited_control(byte: u8) -> bool {
    (byte < 0x20 && byte != b'\t') || byte == 0x7f
}

fn parse_content_length(value: &str) -> Result<u64, Response> {
    if value.is_empty() || !value.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(Response::error(400, "invalid_content_length"));
    }
    value
        .parse::<u64>()
        .map_err(|_| Response::error(400, "invalid_content_length"))
}

/// Reads bytes until the blank line. Returns the head and any body bytes that
/// arrived with it.
fn read_head<R: Read>(reader: &mut R) -> Result<(Vec<u8>, Vec<u8>), Response> {
    let mut buffer = Vec::with_capacity(1024);
    let mut chunk = [0u8; 1024];
    loop {
        if let Some(position) = buffer.windows(4).position(|window| window == b"\r\n\r\n") {
            if position + 4 > MAX_HEAD_BYTES {
                return Err(Response::error(431, "header_too_large"));
            }
            let body = buffer.split_off(position + 4);
            return Ok((buffer, body));
        }
        if buffer.len() >= MAX_HEAD_BYTES {
            return Err(Response::error(431, "header_too_large"));
        }
        let read = reader
            .read(&mut chunk)
            .map_err(|error| read_fault(error.kind()))?;
        if read == 0 {
            return Err(bad_request());
        }
        buffer.extend_from_slice(&chunk[..read]);
    }
}

fn read_fault(kind: io::ErrorKind) -> Response {
    match kind {
        io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock => {
            Response::error(408, "request_timeout")
        }
        _ => bad_request(),
    }
}

/// Reads one request for a given vertical pack kind. Every check that needs no route runs first.
fn read_request_for_kind<R: Read>(reader: &mut R, kind: PackKind) -> Result<Request, Response> {
    let (head_bytes, leftover) = read_head(reader)?;
    let head = parse_head(&head_bytes)?;

    let no_body = Request {
        method: head.method.clone(),
        path: head.path.clone(),
        body: Vec::new(),
    };
    // An unknown path or a wrong method gets its `404` or `405` from `route`.
    if route_method_for_kind(kind, &head.path) != Some(head.method.as_str()) {
        return Ok(no_body);
    }
    if head.method == "GET" {
        if head.content_length.unwrap_or(0) != 0 {
            return Err(Response::error(400, "unexpected_body"));
        }
        return Ok(no_body);
    }

    let length = head
        .content_length
        .ok_or_else(|| Response::error(400, "length_required"))?;
    let max = u64::try_from(MAX_REQUEST_BYTES).unwrap_or(u64::MAX);
    if length > max {
        return Err(Response::error(413, "payload_too_large"));
    }
    let length = usize::try_from(length).map_err(|_| Response::error(413, "payload_too_large"))?;
    let body = read_body(reader, leftover, length)?;
    Ok(Request {
        method: head.method,
        path: head.path,
        body,
    })
}

/// Fills the body to exactly `length` bytes. `leftover` holds the bytes read
/// with the head. `length` is already capped.
fn read_body<R: Read>(
    reader: &mut R,
    mut leftover: Vec<u8>,
    length: usize,
) -> Result<Vec<u8>, Response> {
    if leftover.len() >= length {
        leftover.truncate(length);
        return Ok(leftover);
    }
    let start = leftover.len();
    leftover.resize(length, 0);
    reader
        .read_exact(&mut leftover[start..])
        .map_err(|error| read_fault(error.kind()))?;
    Ok(leftover)
}

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        413 => "Payload Too Large",
        431 => "Request Header Fields Too Large",
        _ => "Internal Server Error",
    }
}

/// Writes one response and its headers.
fn write_response<W: Write>(writer: &mut W, response: &Response) -> io::Result<()> {
    let keel_header = response
        .keel_status
        .map_or_else(String::new, |status| format!("x-keel-status: {status}\r\n"));
    let allow_header = response
        .allow
        .map_or_else(String::new, |allow| format!("Allow: {allow}\r\n"));
    let cache_header = if response.no_store {
        "Cache-Control: no-store\r\n"
    } else {
        ""
    };
    let head = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n{cache_header}{keel_header}{allow_header}\r\n",
        response.status,
        reason(response.status),
        response.body.len(),
    );
    writer.write_all(head.as_bytes())?;
    writer.write_all(response.body.as_bytes())?;
    writer.flush()
}

/// Handles one connection: read, route, write. A parse fault becomes a `4xx`.
///
/// The server calls this for each accepted socket. Any byte stream works, so the
/// tests run the whole path over memory.
///
/// # Errors
///
/// Returns an I/O error when the reply cannot be written.
pub fn handle_connection<S, B>(stream: &mut S, service: &mut Service<B>) -> io::Result<()>
where
    S: TimedStream,
    B: GeneratorBackend,
{
    let request_limit = if service.pack_kind() == PackKind::GovFoiaCui {
        FOIA_REQUEST_DEADLINE
    } else {
        REQUEST_DEADLINE
    };
    handle_connection_with_deadlines(stream, service, request_limit, RESPONSE_DEADLINE)
}

/// Handles one connection with explicit deadlines. The request read and the
/// response write each get one absolute deadline, counted from the start of
/// that phase. The model call between them has no deadline of its own here.
///
/// # Errors
///
/// Returns an I/O error when the reply cannot be written before its deadline.
pub fn handle_connection_with_deadlines<S, B>(
    stream: &mut S,
    service: &mut Service<B>,
    request_limit: Duration,
    response_limit: Duration,
) -> io::Result<()>
where
    S: TimedStream,
    B: GeneratorBackend,
{
    let read = {
        let mut reader = Within {
            stream: &mut *stream,
            deadline: Instant::now() + request_limit,
        };
        read_request_for_kind(&mut reader, service.pack_kind())
    };
    let mut response = match read {
        Ok(request) => route(service, &request.method, &request.path, &request.body),
        Err(response) => response,
    };
    // Every `gov-foia-cui-v1` response, including transport faults, is `no-store`.
    if service.pack_kind() == PackKind::GovFoiaCui {
        response.no_store = true;
    }
    let mut writer = Within {
        stream,
        deadline: Instant::now() + response_limit,
    };
    write_response(&mut writer, &response)
}

/// Accepts and handles one connection. A failed connection does not stop the server.
///
/// # Errors
///
/// Returns an I/O error only when `accept` fails.
pub fn serve_next<B: GeneratorBackend>(
    listener: &UnixListener,
    service: &mut Service<B>,
) -> io::Result<()> {
    let (mut stream, _) = listener.accept()?;
    // One bad connection never stops the daemon. Its outcome is not logged.
    let _ = handle_connection::<UnixStream, B>(&mut stream, service);
    Ok(())
}

/// Serves connections until `accept` fails.
///
/// # Errors
///
/// Returns the I/O error from `accept`.
pub fn serve<B: GeneratorBackend>(
    listener: &UnixListener,
    service: &mut Service<B>,
) -> io::Result<()> {
    loop {
        serve_next(listener, service)?;
    }
}

/// Checks the socket path. It rejects `..`, a symlink in any component, a missing
/// parent directory, and a parent that is not private (any group or other bit).
fn check_socket_path(path: &Path) -> Result<PathBuf, &'static str> {
    if path
        .components()
        .any(|component| component == Component::ParentDir)
    {
        return Err("socket_path_unsafe");
    }
    let parent = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    };
    let mut current = PathBuf::new();
    for component in parent.components() {
        current.push(component);
        let metadata = fs::symlink_metadata(&current).map_err(|_| "socket_parent_missing")?;
        if metadata.file_type().is_symlink() {
            return Err("socket_path_unsafe");
        }
    }
    let metadata = fs::metadata(parent).map_err(|_| "socket_parent_missing")?;
    if !metadata.is_dir() {
        return Err("socket_parent_missing");
    }
    if metadata.mode() & 0o077 != 0 {
        return Err("socket_parent_insecure");
    }
    Ok(parent.to_path_buf())
}

/// Binds the socket, sets it to `0600`, and checks its owner.
///
/// The path must not exist. A socket file or any other file at the path, and a
/// symlink, is refused and never removed, so a live socket is never unlinked.
/// The parent directory must be `0700` or stricter with no symlink in its path.
/// The socket file takes the effective user as owner. The parent must have that
/// owner too, so a socket created by this process never sits in another user's
/// directory.
///
/// # Errors
///
/// Returns a fixed code when the path is unsafe or already exists, when the
/// parent is not private or not owned by this user, or when bind or chmod fails.
pub fn bind_socket(path: &Path) -> Result<UnixListener, &'static str> {
    let parent = check_socket_path(path)?;
    match fs::symlink_metadata(path) {
        Ok(_) => return Err("socket_already_exists"),
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(_) => return Err("socket_path_unusable"),
    }
    let listener = UnixListener::bind(path).map_err(|_| "socket_bind_failed")?;
    if fs::set_permissions(path, fs::Permissions::from_mode(SOCKET_MODE)).is_err() {
        let _ = fs::remove_file(path);
        return Err("socket_permissions_failed");
    }
    if let Err(code) = check_socket_owner(path, &parent) {
        let _ = fs::remove_file(path);
        return Err(code);
    }
    Ok(listener)
}

/// Compares the socket owner, which is the effective user, with the parent owner.
fn check_socket_owner(path: &Path, parent: &Path) -> Result<(), &'static str> {
    let socket_owner = fs::symlink_metadata(path)
        .map_err(|_| "socket_path_unusable")?
        .uid();
    let parent_owner = fs::metadata(parent)
        .map_err(|_| "socket_parent_missing")?
        .uid();
    if socket_owner == parent_owner {
        Ok(())
    } else {
        Err("socket_parent_insecure")
    }
}

/// Binds the socket, then serves until the process stops.
///
/// # Errors
///
/// Returns a fixed code when binding fails or `accept` fails.
pub fn run<B: GeneratorBackend>(
    service: &mut Service<B>,
    socket: &Path,
) -> Result<(), &'static str> {
    let listener = bind_socket(socket)?;
    serve(&listener, service).map_err(|_| "socket_accept_failed")
}
