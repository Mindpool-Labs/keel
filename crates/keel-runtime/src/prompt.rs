//! Frozen prompt rendering for `keel-sql-json-v1`.
//!
//! The public prefix holds only the static pack system turn. Tenant data
//! (schema, question, `as_of`, and `timezone`) appears only in the user
//! payload. The runtime may cache the public prefix across tenants, so this
//! split is a trust boundary.
//!
//! The turn markers are the official Gemma-4 turn tokens. A backend builds
//! them as exact special token IDs and tokenizes the tenant payload as plain
//! text, so tenant text cannot open or close a turn.

use keel_core::hash::sha256_hex;
use keel_core::reduce::EffectiveSchema;
use keel_core::wire::{Dialect, KeelSqlRequestV1};
use serde::Serialize;

use crate::error::RuntimeError;
use crate::pack::PackManifestV1;

/// The only prompt format this runtime renders.
pub const PROMPT_FORMAT_V1: &str = "keel-sql-json-v1";
/// Gemma-4 beginning-of-sequence token.
pub const BOS_TOKEN: &str = "<bos>";
/// Gemma-4 turn opener token.
pub const TURN_OPEN: &str = "<|turn>";
/// Gemma-4 turn closer token.
pub const TURN_CLOSE: &str = "<turn|>";
/// Gemma-4 end-of-sequence token.
pub const EOS_TOKEN: &str = "<eos>";

/// A rendered prompt split at the public-prefix boundary.
///
/// The fields are private. Only [`render_prompt`] builds a value, so a caller
/// cannot pair a tenant payload with a public prefix of its own choice.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderedPrompt {
    pack_id: String,
    system_segment: String,
    payload_segment: String,
    public_prefix: String,
    user_payload: String,
    prefix_sha256: String,
    prompt_sha256: String,
}

impl RenderedPrompt {
    /// The pack identifier the prompt was rendered for.
    #[must_use]
    pub fn pack_id(&self) -> &str {
        &self.pack_id
    }

    /// The public prefix text. It holds the pack system turn and no tenant data.
    #[must_use]
    pub fn public_prefix(&self) -> &str {
        &self.public_prefix
    }

    /// The user turn text, the canonical JSON payload, and the model turn opener.
    #[must_use]
    pub fn user_payload(&self) -> &str {
        &self.user_payload
    }

    /// Lowercase hex SHA-256 of the public prefix text.
    #[must_use]
    pub fn prefix_sha256(&self) -> &str {
        &self.prefix_sha256
    }

    /// Lowercase hex SHA-256 of the public prefix text and the user payload text.
    #[must_use]
    pub fn prompt_sha256(&self) -> &str {
        &self.prompt_sha256
    }

    /// Builds the prompt from its two turn bodies. The markers and the hashes are
    /// computed here, so every construction uses the same text.
    pub(crate) fn from_segments(
        pack_id: &str,
        system_segment: String,
        payload_segment: String,
    ) -> Self {
        let public_prefix = format!("{BOS_TOKEN}{TURN_OPEN}{system_segment}{TURN_CLOSE}\n");
        let user_payload = format!("{TURN_OPEN}{payload_segment}{TURN_CLOSE}\n{TURN_OPEN}model\n");
        let prefix_sha256 = sha256_hex(public_prefix.as_bytes());
        let prompt_sha256 = sha256_hex(format!("{public_prefix}{user_payload}").as_bytes());
        Self {
            pack_id: pack_id.to_owned(),
            system_segment,
            payload_segment,
            public_prefix,
            user_payload,
            prefix_sha256,
            prompt_sha256,
        }
    }

    /// The text between the system opener and closer, without the markers.
    #[cfg(feature = "checkpoint")]
    pub(crate) fn system_segment(&self) -> &str {
        &self.system_segment
    }

    /// The text between the user opener and closer, without the markers.
    /// Tenant data is inside this text.
    #[cfg(feature = "checkpoint")]
    pub(crate) fn payload_segment(&self) -> &str {
        &self.payload_segment
    }
}

/// Canonical payload. Keys appear in sorted order, so output is deterministic.
#[derive(Serialize)]
struct UserPayload<'a> {
    as_of: &'a str,
    dialect: Dialect,
    effective_schema: SchemaView,
    question: &'a str,
    timezone: &'a str,
}

#[derive(Serialize)]
struct SchemaView {
    tables: Vec<TableView>,
}

#[derive(Serialize)]
struct TableView {
    columns: Vec<ColumnView>,
    parts: Vec<String>,
}

#[derive(Serialize)]
struct ColumnView {
    #[serde(skip_serializing_if = "Option::is_none")]
    enum_values: Option<Vec<String>>,
    name: String,
    #[serde(rename = "type")]
    column_type: String,
}

fn schema_view(effective: &EffectiveSchema) -> SchemaView {
    let tables = effective
        .tables()
        .filter_map(|table| {
            let columns = effective.columns(table)?;
            Some(TableView {
                columns: columns
                    .iter()
                    .map(|column| ColumnView {
                        enum_values: column.enum_values.clone(),
                        name: column.name.clone(),
                        column_type: column.column_type.clone(),
                    })
                    .collect(),
                parts: table.clone(),
            })
        })
        .collect();
    SchemaView { tables }
}

/// Renders the frozen prompt for one request.
///
/// `effective` must come from `keel_core::reduce::reduce_schema` for the same
/// request. The pipeline enforces that order.
///
/// # Errors
///
/// Returns [`RuntimeError::Prompt`] when the canonical payload cannot be
/// serialized.
pub fn render_prompt(
    pack: &PackManifestV1,
    request: &KeelSqlRequestV1,
    effective: &EffectiveSchema,
) -> Result<RenderedPrompt, RuntimeError> {
    let payload = UserPayload {
        as_of: &request.as_of,
        dialect: request.dialect,
        effective_schema: schema_view(effective),
        question: &request.question,
        timezone: &request.timezone,
    };
    let payload_json = serde_json::to_string(&payload)
        .map_err(|_| RuntimeError::Prompt("canonical_payload_failed"))?;
    let system_segment = format!("system\n{}", pack.system_prompt());
    let payload_segment = format!("user\n{payload_json}");
    Ok(RenderedPrompt::from_segments(
        pack.pack_id(),
        system_segment,
        payload_segment,
    ))
}
