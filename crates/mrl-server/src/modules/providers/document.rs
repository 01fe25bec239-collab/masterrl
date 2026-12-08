//! Translate portable provider/v1 documents into the registry's machine-specific settings.

use super::spec::{CommandTemplate, Limits, ProviderInput, LOCAL_SERVERS};
use crate::error::FieldError;
use serde::Deserialize;
use serde_json::Value;
use std::sync::LazyLock;
use utoipa::ToSchema;

static SCHEMA: LazyLock<Option<jsonschema::Validator>> = LazyLock::new(|| {
    let schema = serde_json::from_str(include_str!(
        "../../../../../schemas/provider/v1.schema.json"
    ))
    .ok()?;
    jsonschema::validator_for(&schema).ok()
});

/// A provider entry or a portable provider/v1 document with optional local setup.
#[derive(Debug, Deserialize, ToSchema)]
#[serde(untagged)]
pub enum ProviderRegistration {
    /// The existing registry request.
    Settings(ProviderInput),
    /// A document with machine-specific choices and secret bindings.
    Import(ProviderDocumentImport),
    /// A document with enough information to register on its own.
    Document(ProviderDocument),
}

/// A portable document with local settings that cannot travel with it.
#[derive(Debug, Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct ProviderDocumentImport {
    /// The provider/v1 document.
    pub provider: ProviderDocument,
    /// Local endpoints, model selection, credentials and prices.
    pub setup: ProviderDocumentSetup,
}

/// The fields of schemas/provider/v1.schema.json. The checked-in schema validates their values.
#[derive(Debug, Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct ProviderDocument {
    #[serde(rename = "schema_version")]
    #[schema(rename = "schema_version")]
    _version: String,
    id: String,
    display_name: String,
    #[serde(rename = "type")]
    kind: String,
    open_weight: bool,
    base_url: Option<String>,
    api_key_ref: Option<String>,
    model_version_id: Option<String>,
    command: Option<ProviderDocumentCommand>,
    models: Option<Vec<String>>,
    limits: Option<ProviderDocumentLimits>,
}

/// Command and timeout in a provider/v1 document.
#[derive(Debug, Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct ProviderDocumentCommand {
    argv: Vec<String>,
    timeout_s: u32,
}

/// Request and spend limits in a provider/v1 document.
#[derive(Debug, Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct ProviderDocumentLimits {
    max_requests_per_minute: Option<u32>,
    max_spend_per_run_usd: Option<f64>,
}

/// Local configuration for an imported provider. Canonical limits take precedence.
#[derive(Debug, Default, Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct ProviderDocumentSetup {
    /// Machine-specific API address, such as the address serving a MasterRL version.
    base_url: Option<String>,
    /// The local-server software when its address uses a nondefault port.
    server: Option<String>,
    /// One model to use. Defaults to the first model in the document.
    model: Option<String>,
    /// The locally stored key to bind to the document's credential reference.
    secret_id: Option<String>,
    /// Local prices and request settings.
    limits: Option<Limits>,
    /// An absolute program path if the document names a command without one.
    program: Option<String>,
}

pub(super) fn valid_document(raw: &Value) -> bool {
    SCHEMA.as_ref().is_some_and(|schema| schema.is_valid(raw))
}

pub(super) fn field(path: &str, message: &str, hint: &str) -> FieldError {
    FieldError {
        path: path.into(),
        code: super::codes::PROVIDER_INVALID.to_string(),
        message: message.into(),
        hint: hint.into(),
    }
}

impl ProviderRegistration {
    pub(super) fn into_settings(self) -> (ProviderInput, Option<String>) {
        let (document, setup) = match self {
            Self::Settings(input) => return (input, None),
            Self::Import(import) => (import.provider, import.setup),
            Self::Document(document) => (document, ProviderDocumentSetup::default()),
        };
        document.into_settings(setup)
    }
}

impl ProviderDocument {
    fn into_settings(self, setup: ProviderDocumentSetup) -> (ProviderInput, Option<String>) {
        let kind = if self.kind == "local_server" {
            "local".to_owned()
        } else {
            self.kind
        };
        let base_url = setup.base_url.or(self.base_url);
        let server = setup.server.or_else(|| {
            if kind != "local" {
                return None;
            }
            let url = url::Url::parse(base_url.as_deref()?).ok()?;
            let port = url.port_or_known_default()?;
            let mut matches = LOCAL_SERVERS.iter().filter_map(|(name, address)| {
                (url::Url::parse(address).ok()?.port_or_known_default()? == port).then_some(*name)
            });
            let name = matches.next()?;
            matches.next().is_none().then(|| name.to_owned())
        });
        let model = setup
            .model
            .or_else(|| self.models.and_then(|models| models.into_iter().next()));
        let mut limits = setup.limits.unwrap_or_default();
        if let Some(document) = self.limits {
            if let Some(rate) = document.max_requests_per_minute {
                limits.requests_per_minute = rate;
            }
            if let Some(cap) = document.max_spend_per_run_usd {
                limits.max_spend_usd_per_job = Some(cap);
            }
        }
        let command = self.command.and_then(|command| {
            let mut argv = command.argv.into_iter();
            let program = argv.next()?;
            Some(CommandTemplate {
                program: setup.program.unwrap_or(program),
                args: argv.collect(),
                network: false,
                read_paths: Vec::new(),
                timeout_seconds: command.timeout_s,
                output_limit_bytes: 1 << 20,
            })
        });
        (
            ProviderInput {
                name: self.id,
                display_name: Some(self.display_name),
                kind,
                base_url,
                server,
                model: model.unwrap_or_default(),
                model_version_id: self.model_version_id,
                secret_id: setup.secret_id,
                open_weight: Some(self.open_weight),
                terms_url: None,
                limits: Some(limits),
                command,
            },
            self.api_key_ref,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_document_uses_the_canonical_fixture() {
        let raw = include_str!(
            "../../../../../tests/contracts/examples/provider/v1/valid-local-server.json"
        );
        let request: ProviderRegistration = serde_json::from_str(raw).unwrap();
        let raw = serde_json::from_str(raw).unwrap();
        assert!(valid_document(&raw));
        let (input, key) = request.into_settings();
        let checked = super::super::spec::check(&input).unwrap();
        assert_eq!(checked.name, "local-ollama");
        assert_eq!(
            checked.display_name.as_deref(),
            Some("Ollama on this computer")
        );
        assert_eq!(checked.server.as_deref(), Some("ollama"));
        assert_eq!(checked.model, "qwen3:8b");
        assert!(key.is_none());
    }
}
