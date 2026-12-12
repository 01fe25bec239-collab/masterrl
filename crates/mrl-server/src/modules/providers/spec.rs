//! What a provider is: its kind, address, model, key reference, limits and (for custom
//! commands) the command template. [`check`] reports every problem at once, each with the
//! JSON pointer of its field and the code MRL-VAL-390.

use crate::error::FieldError;
use serde::{Deserialize, Serialize};
use utoipa::ToSchema;

/// Provider kinds.
pub const KINDS: [&str; 6] = [
    "openai_compatible",
    "anthropic",
    "gemini",
    "local",
    "masterrl_model",
    "custom_command",
];

/// Local model servers and their default address (all speak the OpenAI chat API).
pub const LOCAL_SERVERS: [(&str, &str); 5] = [
    ("ollama", "http://127.0.0.1:11434/v1"),
    ("lm_studio", "http://127.0.0.1:1234/v1"),
    ("vllm", "http://127.0.0.1:8000/v1"),
    ("llama_cpp", "http://127.0.0.1:8080/v1"),
    ("mlx", "http://127.0.0.1:8080/v1"),
];

/// The use a secret must allow to serve as a provider key.
pub const KEY_USE: &str = "ai_provider";

/// Uses whose answers become training signal or training data: these need the notices.
pub const TRAINING_USES: [&str; 4] = [
    "judge_rewards",
    "ai_labels",
    "teacher_outputs",
    "synthetic_data",
];

/// Every use a caller may name.
pub const USES: [&str; 6] = [
    "judge_rewards",
    "ai_labels",
    "teacher_outputs",
    "synthetic_data",
    "evaluation",
    "candidates",
];

const FIELD_CODE: &str = "MRL-VAL-390";

/// Request and spending limits.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, ToSchema)]
#[serde(deny_unknown_fields, default)]
#[schema(as = ProviderLimits)]
pub struct Limits {
    /// Requests per minute (1–10000).
    pub requests_per_minute: u32,
    /// Requests at once (1–64).
    pub max_concurrency: u32,
    /// Seconds one request may take (1–600).
    pub timeout_seconds: u32,
    /// Answer identical requests from a cache instead of calling again.
    pub cache: bool,
    /// Stop a job once it has spent this much, in US dollars. Needs the prices and a
    /// provider that reports token usage.
    pub max_spend_usd_per_job: Option<f64>,
    /// Price per million input tokens, US dollars.
    pub price_in_per_mtok: Option<f64>,
    /// Price per million output tokens, US dollars.
    pub price_out_per_mtok: Option<f64>,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            requests_per_minute: 60,
            max_concurrency: 4,
            timeout_seconds: 60,
            cache: true,
            max_spend_usd_per_job: None,
            price_in_per_mtok: None,
            price_out_per_mtok: None,
        }
    }
}

/// A custom command: `program` with `args` runs in the agent's `command` sandbox. It reads
/// the prompt on standard input and prints the answer on standard output. No shell runs it;
/// the only placeholder is `{model}`, which replaces a whole argument.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = ProviderCommand)]
pub struct CommandTemplate {
    /// An absolute path to the program, like `/usr/local/bin/my-ai`.
    pub program: String,
    /// Arguments, passed as they are.
    #[serde(default)]
    pub args: Vec<String>,
    /// Let the command use the network (off by default).
    #[serde(default)]
    pub network: bool,
    /// Extra folders it may read (absolute), like the tool's install folder.
    #[serde(default)]
    pub read_paths: Vec<String>,
    /// Seconds one answer may take (1–600, default 60).
    #[serde(default = "default_command_timeout")]
    pub timeout_seconds: u32,
    /// Most bytes it may print (1 KiB – 1 MiB, default 1 MiB).
    #[serde(default = "default_output_limit")]
    pub output_limit_bytes: u64,
}

fn default_command_timeout() -> u32 {
    60
}

fn default_output_limit() -> u64 {
    1 << 20
}

/// `POST /projects/{prj}/providers` and `PUT /providers/{p}`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = ProviderInput)]
pub struct ProviderInput {
    /// Unique in the project: lowercase letters, digits, `.`, `_` and `-` (1–64).
    pub name: String,
    /// The display label from a provider/v1 document.
    #[serde(default)]
    pub display_name: Option<String>,
    /// `openai_compatible`, `anthropic`, `gemini`, `local`, `masterrl_model` or
    /// `custom_command`.
    pub kind: String,
    /// Local servers: `ollama`, `lm_studio`, `vllm`, `llama_cpp` or `mlx`.
    #[serde(default)]
    pub server: Option<String>,
    /// The API address. Defaults: Anthropic, Gemini and each local server have one.
    #[serde(default)]
    pub base_url: Option<String>,
    /// The model name the provider knows, like `llama3.2:1b`.
    #[serde(default)]
    pub model: String,
    /// MasterRL model versions: the served version, `mv_…`.
    #[serde(default)]
    pub model_version_id: Option<String>,
    /// The secret holding the API key, `sec_…`. It must allow the `ai_provider` use.
    #[serde(default)]
    pub secret_id: Option<String>,
    /// The model's weights are open and it runs where you control it, so its terms notice
    /// is not needed. Defaults: true for local servers and MasterRL models, else false.
    #[serde(default)]
    pub open_weight: Option<bool>,
    /// The provider's terms page.
    #[serde(default)]
    pub terms_url: Option<String>,
    /// Limits; defaults apply to missing fields.
    #[serde(default)]
    pub limits: Option<Limits>,
    /// Custom commands only.
    #[serde(default)]
    pub command: Option<CommandTemplate>,
}

/// A checked provider, ready to store.
#[derive(Debug, Clone, PartialEq)]
pub struct Checked {
    /// Name.
    pub name: String,
    /// The optional display label.
    pub display_name: Option<String>,
    /// Kind.
    pub kind: String,
    /// Local server.
    pub server: Option<String>,
    /// Address (none for custom commands).
    pub base_url: Option<String>,
    /// Model.
    pub model: String,
    /// Open weights.
    pub open_weight: bool,
    /// Terms page.
    pub terms_url: Option<String>,
    /// Limits.
    pub limits: Limits,
    /// Command.
    pub command: Option<CommandTemplate>,
}

fn problem(path: &str, message: &str, hint: &str) -> FieldError {
    FieldError {
        path: path.into(),
        code: FIELD_CODE.into(),
        message: message.into(),
        hint: hint.into(),
    }
}

/// True for a name of 1–64 lowercase letters, digits, `.`, `_` and `-` that starts and
/// ends with a letter or digit.
pub fn name_ok(name: &str) -> bool {
    let b = name.as_bytes();
    let inner = |c: &u8| c.is_ascii_lowercase() || c.is_ascii_digit() || b"._-".contains(c);
    let edge = |c: &u8| c.is_ascii_lowercase() || c.is_ascii_digit();
    !b.is_empty()
        && b.len() <= 64
        && b.iter().all(inner)
        && b.first().is_some_and(edge)
        && b.last().is_some_and(edge)
}

/// True for the loopback host of `url` (`localhost`, `127.0.0.0/8`, `::1`).
pub fn is_loopback(url: &url::Url) -> bool {
    match url.host() {
        Some(url::Host::Domain(d)) => d.eq_ignore_ascii_case("localhost"),
        Some(url::Host::Ipv4(ip)) => ip.is_loopback(),
        Some(url::Host::Ipv6(ip)) => ip.is_loopback(),
        None => false,
    }
}

fn check_url(path: &str, raw: &str, out: &mut Vec<FieldError>) -> Option<String> {
    let hint = "Use an address like https://api.example.com/v1 or http://127.0.0.1:11434/v1.";
    let Ok(u) = url::Url::parse(raw) else {
        out.push(problem(
            path,
            "This isn't an address the app can read.",
            hint,
        ));
        return None;
    };
    if !matches!(u.scheme(), "https" | "http") || u.host().is_none() {
        out.push(problem(path, "Use an http or https address.", hint));
        return None;
    }
    if !u.username().is_empty() || u.password().is_some() {
        out.push(problem(
            path,
            "Addresses can't hold a user name or password.",
            "Store the key as a secret and pick it under the key field instead.",
        ));
        return None;
    }
    if u.query().is_some() || u.fragment().is_some() {
        out.push(problem(
            path,
            "Addresses can't have a query or fragment.",
            "Keys go in a secret, never in the address.",
        ));
        return None;
    }
    if raw.len() > 2048 {
        out.push(problem(path, "The address is too long.", hint));
        return None;
    }
    Some(raw.trim_end_matches('/').to_owned())
}

fn check_limits(l: &Limits, out: &mut Vec<FieldError>) {
    let range = |path: &str, v: u32, lo: u32, hi: u32, out: &mut Vec<FieldError>| {
        if !(lo..=hi).contains(&v) {
            out.push(problem(
                path,
                &format!("Use a whole number from {lo} to {hi}."),
                "Change the limit and save again.",
            ));
        }
    };
    range(
        "/limits/requests_per_minute",
        l.requests_per_minute,
        1,
        10_000,
        out,
    );
    range("/limits/max_concurrency", l.max_concurrency, 1, 64, out);
    range("/limits/timeout_seconds", l.timeout_seconds, 1, 600, out);
    for (path, v) in [
        ("/limits/max_spend_usd_per_job", l.max_spend_usd_per_job),
        ("/limits/price_in_per_mtok", l.price_in_per_mtok),
        ("/limits/price_out_per_mtok", l.price_out_per_mtok),
    ] {
        if v.is_some_and(|v| !v.is_finite() || v < 0.0 || v > 1_000_000.0) {
            out.push(problem(
                path,
                "Use an amount from 0 to 1000000.",
                "Leave it empty for no limit.",
            ));
        }
    }
    if l.max_spend_usd_per_job.is_some()
        && (l.price_in_per_mtok.is_none() || l.price_out_per_mtok.is_none())
    {
        out.push(problem(
            "/limits/max_spend_usd_per_job",
            "A spending cap needs both token prices.",
            "Set the price per million input and output tokens from the provider's price list.",
        ));
    }
}

/// A full Linux path (commands run only in the Linux sandbox, whatever OS checks the
/// template).
fn unix_absolute(p: &str) -> bool {
    p.starts_with('/') && !p.contains('\0')
}

fn check_command(c: &CommandTemplate, out: &mut Vec<FieldError>) {
    if !unix_absolute(&c.program) || c.program.len() > 1024 {
        out.push(problem(
            "/command/program",
            "Give the program's full path.",
            "For example /usr/local/bin/my-ai. Find it with `which my-ai`.",
        ));
    }
    if c.args.len() > 64 || c.args.iter().any(|a| a.len() > 4096 || a.contains('\0')) {
        out.push(problem(
            "/command/args",
            "Use at most 64 arguments of at most 4096 characters, without NUL characters.",
            "The prompt goes to the command's standard input, not its arguments.",
        ));
    }
    if c.read_paths.len() > 16 || c.read_paths.iter().any(|p| !unix_absolute(p)) {
        out.push(problem(
            "/command/read_paths",
            "Use at most 16 full folder paths.",
            "For example /opt/my-ai. MasterRL's own data folders are never readable.",
        ));
    }
    if !(1..=600).contains(&c.timeout_seconds) {
        out.push(problem(
            "/command/timeout_seconds",
            "Use a whole number from 1 to 600.",
            "Long answers need a longer limit.",
        ));
    }
    if !(1024..=(1 << 20)).contains(&c.output_limit_bytes) {
        out.push(problem(
            "/command/output_limit_bytes",
            "Use a number from 1024 to 1048576.",
            "This is the most the command may print per answer.",
        ));
    }
}

/// A terms URL safe to store or display, including rows saved before validation.
pub fn safe_terms_url(raw: &str) -> Option<&str> {
    let raw = raw.trim();
    let url = url::Url::parse(raw).ok()?;
    (url.scheme() == "https"
        && url.username().is_empty()
        && url.password().is_none()
        && raw.len() <= 2048)
        .then_some(raw)
}

/// Checks `input`. `has_secret` and `has_model_version` say whether the referenced items
/// were given (the caller checks that they exist and may be used).
pub fn check(input: &ProviderInput) -> Result<Checked, Vec<FieldError>> {
    let mut out = Vec::new();
    if !name_ok(&input.name) {
        out.push(problem(
            "/name",
            "Use 1 to 64 lowercase letters, digits, dots, dashes or underscores.",
            "Start and end with a letter or digit, like local-judge.",
        ));
    }
    if input
        .display_name
        .as_ref()
        .is_some_and(|name| name.trim().is_empty() || name.len() > 256)
    {
        out.push(problem(
            "/display_name",
            "Use a label of 1–256 bytes.",
            "Shorten the provider's label.",
        ));
    }
    let kind = input.kind.as_str();
    if !KINDS.contains(&kind) {
        out.push(problem(
            "/kind",
            "This kind of provider isn't known.",
            "Use openai_compatible, anthropic, gemini, local, masterrl_model or custom_command.",
        ));
        return Err(out);
    }
    if input.model.len() > 256 || input.model.contains('\0') {
        out.push(problem(
            "/model",
            "Use a model name of at most 256 characters.",
            "Copy the model name from the provider.",
        ));
    }
    let model_chars = |m: &str| {
        m.chars()
            .all(|c| c.is_ascii_alphanumeric() || "._:/@+-".contains(c))
            && !m.contains("..")
            && !(kind == "gemini" && m.contains('/'))
    };
    if !model_chars(input.model.trim()) {
        out.push(problem(
            "/model",
            "Model names use letters, digits and . _ : / @ + - only.",
            "Copy the model name from the provider's list, like gemini-2.0-flash.",
        ));
    }
    if kind != "custom_command" && input.model.trim().is_empty() {
        out.push(problem(
            "/model",
            "Name the model to use.",
            "For example llama3.2:1b on Ollama, or the model id from the provider's list.",
        ));
    }
    let server = match (kind, input.server.as_deref()) {
        ("local", Some(s)) if LOCAL_SERVERS.iter().any(|(n, _)| *n == s) => Some(s.to_owned()),
        ("local", _) => {
            out.push(problem(
                "/server",
                "Pick the local server.",
                "Use ollama, lm_studio, vllm, llama_cpp or mlx.",
            ));
            None
        }
        (_, None) => None,
        (_, Some(_)) => {
            out.push(problem(
                "/server",
                "Only local providers name a server.",
                "Leave it empty.",
            ));
            None
        }
    };
    let default_url = match kind {
        "anthropic" => Some("https://api.anthropic.com".to_owned()),
        "gemini" => Some("https://generativelanguage.googleapis.com".to_owned()),
        "local" => server.as_deref().and_then(|s| {
            LOCAL_SERVERS
                .iter()
                .find(|(n, _)| *n == s)
                .map(|(_, u)| (*u).to_owned())
        }),
        _ => None,
    };
    let base_url = if kind == "custom_command" {
        if input.base_url.is_some() {
            out.push(problem(
                "/base_url",
                "Custom commands have no address.",
                "Leave it empty.",
            ));
        }
        None
    } else {
        match input.base_url.as_deref().filter(|u| !u.trim().is_empty()) {
            Some(raw) => check_url("/base_url", raw.trim(), &mut out),
            None if default_url.is_some() => default_url,
            // A local provider without a known server already has its problem reported.
            None if kind == "local" => None,
            None => {
                out.push(problem(
                    "/base_url",
                    "Give the provider's address.",
                    "For example https://api.openai.com/v1, or the address of the machine serving the model.",
                ));
                None
            }
        }
    };
    if let Some(u) = base_url.as_deref().and_then(|u| url::Url::parse(u).ok()) {
        if u.scheme() == "http" && input.secret_id.is_some() && !is_loopback(&u) {
            out.push(problem(
                "/base_url",
                "A key is sent only over https, or to this computer.",
                "Use the provider's https address.",
            ));
        }
    }
    if matches!(kind, "anthropic" | "gemini") && input.secret_id.is_none() {
        out.push(problem(
            "/secret_id",
            "This provider needs its API key.",
            "Store the key as a secret that allows ai_provider, then pick it here.",
        ));
    }
    if kind == "masterrl_model" && input.model_version_id.is_none() {
        out.push(problem(
            "/model_version_id",
            "Pick the model version that is served.",
            "Choose a ready model version of this project.",
        ));
    }
    if kind != "masterrl_model" && input.model_version_id.is_some() {
        out.push(problem(
            "/model_version_id",
            "Only MasterRL model providers name a model version.",
            "Leave it empty.",
        ));
    }
    let command = match (kind, &input.command) {
        ("custom_command", Some(c)) => {
            check_command(c, &mut out);
            Some(c.clone())
        }
        ("custom_command", None) => {
            out.push(problem(
                "/command",
                "A custom command provider needs its command.",
                "Give the program's full path and its arguments.",
            ));
            None
        }
        (_, Some(_)) => {
            out.push(problem(
                "/command",
                "Only custom command providers have a command.",
                "Leave it empty.",
            ));
            None
        }
        (_, None) => None,
    };
    let terms_url = match input.terms_url.as_deref().filter(|u| !u.trim().is_empty()) {
        Some(raw) => match safe_terms_url(raw) {
            Some(url) => Some(url.to_owned()),
            None => {
                out.push(problem(
                    "/terms_url",
                    "Use the https address of the terms page without credentials.",
                    "Copy it from the provider's website.",
                ));
                None
            }
        },
        None => default_terms(kind, base_url.as_deref()),
    };
    let limits = input.limits.clone().unwrap_or_default();
    check_limits(&limits, &mut out);
    if !out.is_empty() {
        return Err(out);
    }
    Ok(Checked {
        name: input.name.clone(),
        display_name: input.display_name.clone(),
        kind: kind.to_owned(),
        server,
        base_url,
        model: input.model.trim().to_owned(),
        open_weight: input
            .open_weight
            .unwrap_or(matches!(kind, "local" | "masterrl_model")),
        terms_url,
        limits,
        command,
    })
}

/// The terms page of well-known providers.
fn default_terms(kind: &str, base_url: Option<&str>) -> Option<String> {
    let host = base_url
        .and_then(|u| url::Url::parse(u).ok())
        .and_then(|u| u.host_str().map(str::to_owned))
        .unwrap_or_default();
    let known = match kind {
        "anthropic" => "https://www.anthropic.com/legal/commercial-terms",
        "gemini" => "https://ai.google.dev/gemini-api/terms",
        _ if host == "api.openai.com" => "https://openai.com/policies/terms-of-use",
        _ => return None,
    };
    Some(known.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input(kind: &str) -> ProviderInput {
        ProviderInput {
            name: "judge".into(),
            kind: kind.into(),
            model: "m".into(),
            ..ProviderInput::default()
        }
    }

    fn paths(r: Result<Checked, Vec<FieldError>>) -> Vec<String> {
        r.err()
            .unwrap_or_default()
            .into_iter()
            .map(|e| e.path)
            .collect()
    }

    #[test]
    fn terms_links_cannot_contain_credentials() {
        let input = ProviderInput {
            name: "local".into(),
            kind: "local".into(),
            server: Some("ollama".into()),
            model: "tiny".into(),
            terms_url: Some("https://reader:example@provider.test/terms".into()),
            ..Default::default()
        };
        let errors = check(&input).unwrap_err();
        assert!(errors.iter().any(|field| field.path == "/terms_url"));
    }

    #[test]
    fn local_servers_get_their_default_address_and_are_open_weight() {
        let mut i = input("local");
        i.server = Some("ollama".into());
        let c = check(&i).unwrap();
        assert_eq!(c.base_url.as_deref(), Some("http://127.0.0.1:11434/v1"));
        assert!(c.open_weight);
        assert!(c.terms_url.is_none());
        assert_eq!(paths(check(&input("local"))), vec!["/server"]);
    }

    #[test]
    fn closed_providers_need_a_key_and_default_to_closed() {
        assert_eq!(paths(check(&input("anthropic"))), vec!["/secret_id"]);
        let mut i = input("anthropic");
        i.secret_id = Some("sec_x".into());
        let c = check(&i).unwrap();
        assert!(!c.open_weight);
        assert_eq!(c.base_url.as_deref(), Some("https://api.anthropic.com"));
        assert!(c
            .terms_url
            .unwrap()
            .starts_with("https://www.anthropic.com"));
    }

    #[test]
    fn keys_never_travel_in_plain_http_to_another_machine() {
        let mut i = input("openai_compatible");
        i.base_url = Some("http://api.example.com/v1".into());
        i.secret_id = Some("sec_x".into());
        assert_eq!(paths(check(&i)), vec!["/base_url"]);
        i.base_url = Some("http://127.0.0.1:8000/v1".into());
        assert!(check(&i).is_ok());
        i.base_url = Some("https://user:pw@api.example.com/v1".into());
        assert_eq!(paths(check(&i)), vec!["/base_url"]);
        i.base_url = Some("https://api.example.com/v1?key=sk-1".into());
        assert_eq!(paths(check(&i)), vec!["/base_url"]);
    }

    #[test]
    fn every_problem_is_reported_at_once() {
        let i = ProviderInput {
            name: "Bad Name".into(),
            kind: "custom_command".into(),
            base_url: Some("https://x".into()),
            limits: Some(Limits {
                requests_per_minute: 0,
                max_spend_usd_per_job: Some(5.0),
                ..Limits::default()
            }),
            ..ProviderInput::default()
        };
        let got = paths(check(&i));
        for p in [
            "/name",
            "/base_url",
            "/command",
            "/limits/requests_per_minute",
            "/limits/max_spend_usd_per_job",
        ] {
            assert!(got.iter().any(|g| g == p), "{p} missing in {got:?}");
        }
    }

    #[test]
    fn command_templates_need_a_full_path_and_sane_limits() {
        let mut i = input("custom_command");
        i.command = Some(CommandTemplate {
            program: "my-ai".into(),
            args: vec!["--model".into(), "{model}".into()],
            network: false,
            read_paths: vec!["relative".into()],
            timeout_seconds: 0,
            output_limit_bytes: 10,
        });
        let got = paths(check(&i));
        assert_eq!(
            got,
            vec![
                "/command/program",
                "/command/read_paths",
                "/command/timeout_seconds",
                "/command/output_limit_bytes"
            ]
        );
        let mut ok = input("custom_command");
        ok.model = String::new();
        ok.command = Some(CommandTemplate {
            program: "/bin/cat".into(),
            args: vec![],
            network: false,
            read_paths: vec![],
            timeout_seconds: 5,
            output_limit_bytes: 4096,
        });
        let c = check(&ok).unwrap();
        assert!(!c.open_weight);
        assert!(c.base_url.is_none());
        // The same answer on every OS: a Windows path is never a Linux program.
        if let Some(cmd) = ok.command.as_mut() {
            cmd.program = r"C:\tools\ai.exe".into();
        }
        assert_eq!(paths(check(&ok)), vec!["/command/program"]);
    }

    #[test]
    fn model_names_cant_reach_another_address() {
        let mut i = input("gemini");
        i.secret_id = Some("sec_x".into());
        for bad in ["../files", "m?key=1", "a/b", "m#x", "m n"] {
            i.model = bad.into();
            assert_eq!(paths(check(&i)), vec!["/model"], "{bad}");
        }
        i.model = "gemini-2.0-flash".into();
        assert!(check(&i).is_ok());
        let mut o = input("local");
        o.server = Some("ollama".into());
        o.model = "hf.co/org/model:Q4_K_M".into();
        assert!(check(&o).is_ok());
    }

    #[test]
    fn names_follow_the_rule() {
        for ok in ["a", "local-judge", "gpt4.1", "a_b"] {
            assert!(name_ok(ok), "{ok}");
        }
        for bad in ["", "-a", "a-", "A", "a b", &"x".repeat(65)] {
            assert!(!name_ok(bad), "{bad}");
        }
    }
}
