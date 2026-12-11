//! `keel mcp`: a stdio JSON-RPC 2.0 server for the Model Context Protocol.
//!
//! Each input line holds one JSON-RPC message. The server reads at most
//! 128 KiB of each line. A longer line gets one `-32600` reply, and the session
//! ends at once, so the server never reads the rest of the input. Only JSON-RPC
//! replies go to stdout. Nothing is logged.

use std::io::{self, BufRead, Write};

use keel_core::finance::{KeelFinanceExtractRequestV1, KeelFinanceValidateRequestV1};
use keel_core::json_guard::{check_no_duplicate_keys, JsonGuardError};
use keel_core::limits::MAX_REQUEST_BYTES;
use keel_core::oscal::KeelOscalExtractRequestV1;
use keel_core::wire::{KeelSqlRequestV1, KeelValidateRequestV1, PackKind};
use keel_fhir::{parse_fhir_extract_request, parse_fhir_validate_request};
use keel_oscal::parse_oscal_validate_request;
use keel_runtime::GeneratorBackend;
use serde::de::IgnoredAny;
use serde::{Deserialize, Deserializer};
use serde_json::{json, Value};

use crate::service::{Service, ServiceError};

/// Largest input line the server reads (`64 KiB`, matching HTTP request body cap).
pub const MAX_LINE_BYTES: usize = MAX_REQUEST_BYTES;
/// The protocol version the server reports.
pub const PROTOCOL_VERSION: &str = "2024-11-05";

const PARSE_ERROR: i64 = -32700;
const INVALID_REQUEST: i64 = -32600;
const METHOD_NOT_FOUND: i64 = -32601;
const INVALID_PARAMS: i64 = -32602;
const INTERNAL_ERROR: i64 = -32603;

const SQL_REQUEST_SCHEMA: &str = include_str!("../../../schemas/keel-sql-request-v1.schema.json");
const VALIDATE_REQUEST_SCHEMA: &str =
    include_str!("../../../schemas/keel-validate-request-v1.schema.json");
const FINANCE_EXTRACT_SCHEMA: &str =
    include_str!("../../../schemas/keel-finance-extract-request-v1.schema.json");
const FINANCE_VALIDATE_SCHEMA: &str =
    include_str!("../../../schemas/keel-finance-validate-request-v1.schema.json");
const OSCAL_EXTRACT_SCHEMA: &str =
    include_str!("../../../schemas/keel-oscal-extract-request-v1.schema.json");
const OSCAL_VALIDATE_SCHEMA: &str =
    include_str!("../../../schemas/keel-oscal-validate-request-v1.schema.json");
const FHIR_EXTRACT_SCHEMA: &str =
    include_str!("../../../schemas/keel-fhir-extract-request-v1.schema.json");
const FHIR_VALIDATE_SCHEMA: &str =
    include_str!("../../../schemas/keel-fhir-validate-request-v1.schema.json");

/// A JSON-RPC error. The message is always a fixed code.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RpcError {
    code: i64,
    message: &'static str,
}

impl RpcError {
    const fn invalid_params(message: &'static str) -> Self {
        Self {
            code: INVALID_PARAMS,
            message,
        }
    }
}

/// Serves requests until stdin ends or a line is too long. Each reply is one line
/// on `output`. A too-long line ends the session after its `-32600` reply.
///
/// # Errors
///
/// Returns an I/O error when reading the input or writing the output fails.
pub fn serve<B, R, W>(service: &mut Service<B>, mut input: R, mut output: W) -> io::Result<()>
where
    B: GeneratorBackend,
    R: BufRead,
    W: Write,
{
    let mut line = Vec::new();
    loop {
        let (reply, ends_session) = match read_bounded_line(&mut input, &mut line)? {
            Line::End => return Ok(()),
            Line::TooLong => (
                Some(error_reply(
                    &Value::Null,
                    INVALID_REQUEST,
                    "invalid request: line too long",
                )),
                true,
            ),
            Line::Complete if line.iter().all(u8::is_ascii_whitespace) => (None, false),
            Line::Complete => (dispatch(service, &line), false),
        };
        if let Some(reply) = reply {
            writeln!(output, "{reply}")?;
            output.flush()?;
        }
        if ends_session {
            return Ok(());
        }
    }
}

/// The JSON-RPC envelope. A duplicate key fails the derived deserializer, so a
/// message with two `method` or two `params` keys is refused.
#[derive(Deserialize)]
struct Envelope {
    #[serde(default, deserialize_with = "present")]
    jsonrpc: Option<Value>,
    #[serde(default, deserialize_with = "present")]
    id: Option<Value>,
    #[serde(default, deserialize_with = "present")]
    method: Option<Value>,
    #[serde(default, deserialize_with = "present")]
    params: Option<Value>,
}

/// Keeps a present key, including a JSON `null`, as `Some`. An absent key stays `None`.
fn present<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Option<Value>, D::Error> {
    Value::deserialize(deserializer).map(Some)
}

/// Handles one message. Returns `None` for a notification.
pub fn dispatch<B: GeneratorBackend>(service: &mut Service<B>, message: &[u8]) -> Option<Value> {
    match check_no_duplicate_keys(message) {
        Ok(()) => {}
        Err(JsonGuardError::DuplicateKey) => {
            return Some(error_reply(
                &Value::Null,
                INVALID_REQUEST,
                "duplicate_json_key",
            ));
        }
        Err(JsonGuardError::MalformedJson) => {
            return Some(error_reply(&Value::Null, PARSE_ERROR, "parse error"));
        }
    }
    if serde_json::from_slice::<IgnoredAny>(message).is_err() {
        return Some(error_reply(&Value::Null, PARSE_ERROR, "parse error"));
    }
    let Ok(envelope) = serde_json::from_slice::<Envelope>(message) else {
        return Some(error_reply(
            &Value::Null,
            INVALID_REQUEST,
            "invalid request",
        ));
    };
    let envelope_ok = envelope.jsonrpc == Some(json!("2.0"))
        && envelope.method.as_ref().is_some_and(Value::is_string);
    let id_ok = envelope
        .id
        .as_ref()
        .is_none_or(|id| matches!(id, Value::String(_) | Value::Number(_) | Value::Null));
    if !envelope_ok || !id_ok {
        return Some(error_reply(
            &Value::Null,
            INVALID_REQUEST,
            "invalid request",
        ));
    }

    // A message without an `id` is a notification. It never gets a reply.
    let id = envelope.id?;
    let method = envelope
        .method
        .as_ref()
        .and_then(Value::as_str)
        .unwrap_or_default();
    let params = envelope.params;
    let result = match method {
        "initialize" | "ping" | "tools/list" if !is_omitted_or_object(params.as_ref()) => {
            Err(RpcError::invalid_params("params must be an object"))
        }
        "initialize" => Ok(initialize_result()),
        "ping" => Ok(json!({})),
        "tools/list" => Ok(tools_list(service.pack_kind())),
        "tools/call" => call_tool(service, params.as_ref().unwrap_or(&Value::Null)),
        _ => Err(RpcError {
            code: METHOD_NOT_FOUND,
            message: "method not found",
        }),
    };
    Some(match result {
        Ok(result) => json!({ "jsonrpc": "2.0", "id": id, "result": result }),
        Err(error) => error_reply(&id, error.code, error.message),
    })
}

/// `params` may be omitted, `null`, or an object. A scalar or an array is refused.
fn is_omitted_or_object(params: Option<&Value>) -> bool {
    matches!(params, None | Some(Value::Null | Value::Object(_)))
}

fn error_reply(id: &Value, code: i64, message: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": { "code": code, "message": message },
    })
}

fn initialize_result() -> Value {
    json!({
        "protocolVersion": PROTOCOL_VERSION,
        "capabilities": { "tools": {} },
        "serverInfo": { "name": "keel", "version": env!("CARGO_PKG_VERSION") },
    })
}

fn tools_list(kind: PackKind) -> Value {
    match kind {
        PackKind::SqlWarehouse => json!({
            "tools": [
                {
                    "name": "keel_generate_sql",
                    "description": "Generate one read-only SQL query for a question, under the deployment policy. The local model proposes the SQL, and the deterministic validator checks it before the answer returns.",
                    "inputSchema": schema_or_object(SQL_REQUEST_SCHEMA),
                },
                {
                    "name": "keel_validate_sql",
                    "description": "Check one candidate SQL query with the deterministic validator only. No model runs.",
                    "inputSchema": schema_or_object(VALIDATE_REQUEST_SCHEMA),
                },
            ]
        }),
        PackKind::FinanceExtract => json!({
            "tools": [
                {
                    "name": "keel_extract_finance",
                    "description": "Extract structured fields from a single-period tabular financial document (invoice, balance_sheet, income_statement) under the deployment policy, gated by deterministic exact-decimal and accounting-identity validation.",
                    "inputSchema": schema_or_object(FINANCE_EXTRACT_SCHEMA),
                },
                {
                    "name": "keel_validate_finance",
                    "description": "Deterministically validate a candidate finance extraction (spans, row/section binding, exact fixed-point identities) without running any model.",
                    "inputSchema": schema_or_object(FINANCE_VALIDATE_SCHEMA),
                },
            ]
        }),
        PackKind::GovOscal => json!({
            "tools": [
                {
                    "name": "keel_extract_oscal",
                    "description": "Extract and synthesize a deterministic NIST OSCAL 1.1.2 fragment from a single-artifact structured compliance record (ssp_control_implementation, poam_item, assessment_finding) under the deployment policy.",
                    "inputSchema": schema_or_object(OSCAL_EXTRACT_SCHEMA),
                },
                {
                    "name": "keel_validate_oscal",
                    "description": "Deterministically validate a candidate compliance extraction against NIST SP 800-53 Rev. 5.1.1+u4 and synthesize its OSCAL 1.1.2 fragment without running any model.",
                    "inputSchema": schema_or_object(OSCAL_VALIDATE_SCHEMA),
                },
            ]
        }),
        PackKind::HealthcareFhir => json!({
            "tools": [
                {
                    "name": "keel_extract_fhir",
                    "description": "Extract and synthesize a deterministic HL7 FHIR R4 (4.0.1) Bundle from a single-artifact structured clinical record (lab_result_panel, medication_order, problem_list) under the deployment policy.",
                    "inputSchema": schema_or_object(FHIR_EXTRACT_SCHEMA),
                },
                {
                    "name": "keel_validate_fhir",
                    "description": "Deterministically validate a candidate clinical extraction against pinned LOINC/RxNorm/ICD-10-CM/UCUM/HL7 rules and synthesize its HL7 FHIR R4 Bundle without running any model.",
                    "inputSchema": schema_or_object(FHIR_VALIDATE_SCHEMA),
                },
            ]
        }),
        PackKind::GovFoiaCui => json!({ "tools": [] }),
    }
}

fn schema_or_object(text: &str) -> Value {
    serde_json::from_str(text).unwrap_or_else(|_| json!({ "type": "object" }))
}

#[allow(clippy::too_many_lines)]
fn call_tool<B: GeneratorBackend>(
    service: &mut Service<B>,
    params: &Value,
) -> Result<Value, RpcError> {
    let params = params
        .as_object()
        .ok_or(RpcError::invalid_params("params must be an object"))?;
    let name = params
        .get("name")
        .and_then(Value::as_str)
        .ok_or(RpcError::invalid_params("tool name is required"))?;
    let arguments = params
        .get("arguments")
        .cloned()
        .unwrap_or_else(|| json!({}));

    let text = match (service.pack_kind(), name) {
        (PackKind::SqlWarehouse, "keel_generate_sql") => {
            let request: KeelSqlRequestV1 = serde_json::from_value(arguments)
                .map_err(|_| RpcError::invalid_params("invalid arguments"))?;
            let response = service.generate_sql(&request).map_err(service_rpc_error)?;
            serde_json::to_string(&response).map_err(|_| RpcError {
                code: INTERNAL_ERROR,
                message: "backend_fault",
            })?
        }
        (PackKind::SqlWarehouse, "keel_validate_sql") => {
            let request: KeelValidateRequestV1 = serde_json::from_value(arguments)
                .map_err(|_| RpcError::invalid_params("invalid arguments"))?;
            let response = service.validate_sql(&request).map_err(service_rpc_error)?;
            serde_json::to_string(&response).map_err(|_| RpcError {
                code: INTERNAL_ERROR,
                message: "backend_fault",
            })?
        }
        (PackKind::FinanceExtract, "keel_extract_finance") => {
            let request: KeelFinanceExtractRequestV1 = serde_json::from_value(arguments)
                .map_err(|_| RpcError::invalid_params("invalid arguments"))?;
            let response = service
                .extract_finance(&request)
                .map_err(service_rpc_error)?;
            serde_json::to_string(&response).map_err(|_| RpcError {
                code: INTERNAL_ERROR,
                message: "backend_fault",
            })?
        }
        (PackKind::FinanceExtract, "keel_validate_finance") => {
            let request: KeelFinanceValidateRequestV1 = serde_json::from_value(arguments)
                .map_err(|_| RpcError::invalid_params("invalid arguments"))?;
            let response = service
                .validate_finance(&request)
                .map_err(service_rpc_error)?;
            serde_json::to_string(&response).map_err(|_| RpcError {
                code: INTERNAL_ERROR,
                message: "backend_fault",
            })?
        }
        (PackKind::GovOscal, "keel_extract_oscal") => {
            if !arguments.is_object() {
                return Err(RpcError::invalid_params("invalid arguments"));
            }
            let request: KeelOscalExtractRequestV1 = serde_json::from_value(arguments)
                .map_err(|_| RpcError::invalid_params("invalid arguments"))?;
            let response = service.extract_oscal(&request).map_err(service_rpc_error)?;
            serde_json::to_string(&response).map_err(|_| RpcError {
                code: INTERNAL_ERROR,
                message: "backend_fault",
            })?
        }
        (PackKind::GovOscal, "keel_validate_oscal") => {
            let arg_bytes = serde_json::to_vec(&arguments)
                .map_err(|_| RpcError::invalid_params("invalid arguments"))?;
            let request = parse_oscal_validate_request(&arg_bytes)
                .map_err(|_| RpcError::invalid_params("invalid arguments"))?;
            let response = service
                .validate_oscal(&request)
                .map_err(service_rpc_error)?;
            serde_json::to_string(&response).map_err(|_| RpcError {
                code: INTERNAL_ERROR,
                message: "backend_fault",
            })?
        }
        (PackKind::HealthcareFhir, "keel_extract_fhir") => {
            let arg_bytes = serde_json::to_vec(&arguments)
                .map_err(|_| RpcError::invalid_params("parse_error"))?;
            let request = parse_fhir_extract_request(&arg_bytes).map_err(|err| RpcError {
                code: err.mcp_code(),
                message: err.code(),
            })?;
            let response = service.extract_fhir(&request).map_err(service_rpc_error)?;
            serde_json::to_string(&response).map_err(|_| RpcError {
                code: INTERNAL_ERROR,
                message: "backend_fault",
            })?
        }
        (PackKind::HealthcareFhir, "keel_validate_fhir") => {
            let arg_bytes = serde_json::to_vec(&arguments)
                .map_err(|_| RpcError::invalid_params("parse_error"))?;
            let request = parse_fhir_validate_request(&arg_bytes).map_err(|err| RpcError {
                code: err.mcp_code(),
                message: err.code(),
            })?;
            let response = service.validate_fhir(&request).map_err(service_rpc_error)?;
            serde_json::to_string(&response).map_err(|_| RpcError {
                code: INTERNAL_ERROR,
                message: "backend_fault",
            })?
        }
        _ => return Err(RpcError::invalid_params("unknown tool")),
    };
    Ok(json!({
        "content": [{ "type": "text", "text": text }],
        "isError": false,
    }))
}

fn service_rpc_error(error: ServiceError) -> RpcError {
    match error {
        ServiceError::Invalid(code) => RpcError::invalid_params(code),
        ServiceError::Backend => RpcError {
            code: INTERNAL_ERROR,
            message: "backend_fault",
        },
    }
}

/// The result of reading one bounded line.
enum Line {
    /// The input ended before any byte of a new line.
    End,
    /// The line passed the cap. The reader stopped there and left the rest unread.
    TooLong,
    /// A full line is in the buffer, without its line ending.
    Complete,
}

/// Reads one line into `buffer`. It never holds more than the cap plus the line
/// ending, so a long line cannot exhaust memory. Past the cap it stops at once and
/// reads nothing more.
fn read_bounded_line<R: BufRead>(input: &mut R, buffer: &mut Vec<u8>) -> io::Result<Line> {
    // The cap counts content only. The room for `\r\n` is added on top.
    let hold = MAX_LINE_BYTES + 2;
    buffer.clear();
    let mut saw_bytes = false;
    loop {
        let available = input.fill_buf()?;
        if available.is_empty() {
            return Ok(if saw_bytes { finish(buffer) } else { Line::End });
        }
        saw_bytes = true;
        let (take, ends_line) = match available.iter().position(|&byte| byte == b'\n') {
            Some(index) => (index + 1, true),
            None => (available.len(), false),
        };
        if buffer.len() + take > hold {
            buffer.clear();
            return Ok(Line::TooLong);
        }
        buffer.extend_from_slice(&available[..take]);
        input.consume(take);
        if ends_line {
            break;
        }
    }
    Ok(finish(buffer))
}

/// Strips the line ending and checks the content length.
fn finish(buffer: &mut Vec<u8>) -> Line {
    while buffer
        .last()
        .is_some_and(|byte| matches!(byte, b'\n' | b'\r'))
    {
        buffer.pop();
    }
    if buffer.len() > MAX_LINE_BYTES {
        Line::TooLong
    } else {
        Line::Complete
    }
}
