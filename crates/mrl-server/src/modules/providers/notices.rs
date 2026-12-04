//! Terms notices (Doc 26 §A3). The text and its version come from the guidance catalog
//! (`guidance/fragments/notices/p39.yaml`). An acknowledgement counts only for the person who
//! gave it, the provider, the use, the notice version and the exact text (its SHA-256): a new
//! version or any text change shows the notice again.

use crate::db::Tx;
use serde::Serialize;
use sha2::{Digest, Sha256};
use utoipa::ToSchema;
use uuid::Uuid;

// The generated catalog is plain static data with no dependencies. It is generated, so rustfmt
// skips it.
#[allow(clippy::all, dead_code)]
#[rustfmt::skip]
#[path = "../../../../../guidance/build/catalog.rs"]
mod catalog;

/// The notice for closed models used to make training signal or data.
pub const DISTILLATION: &str = "distillation";
/// The extra notice for custom commands (subscriptions used through a command-line tool).
pub const SUBSCRIPTION_CLI: &str = "subscription_cli";

/// One notice as the catalog has it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, ToSchema)]
#[schema(as = ProviderNoticeText)]
pub struct NoticeText {
    /// `distillation` or `subscription_cli`.
    pub id: String,
    /// Raised whenever the text changes.
    pub version: u32,
    /// The heading.
    pub title: String,
    /// Paragraphs.
    pub body: Vec<String>,
    /// Button and link labels: `accept`, `read_terms`, `use_local`.
    pub accept: String,
    /// The terms link label.
    pub read_terms: Option<String>,
    /// The local-model shortcut label.
    pub use_local: Option<String>,
    /// SHA-256 of the title and body, hex.
    pub text_sha256: String,
}

/// The notice `id` from the catalog.
pub fn text(id: &str) -> Option<NoticeText> {
    let n = catalog::notice(id)?;
    let title = n.str("title")?.to_owned();
    let body: Vec<String> = n
        .get("body")?
        .as_list()
        .iter()
        .filter_map(|v| v.as_str().map(str::to_owned))
        .collect();
    let actions = n.get("actions")?;
    let version = n.get("version")?.as_f64()?;
    let mut h = Sha256::new();
    h.update(title.as_bytes());
    for p in &body {
        h.update(b"\n");
        h.update(p.as_bytes());
    }
    Some(NoticeText {
        id: id.to_owned(),
        version: version as u32,
        title,
        body,
        accept: actions.str("accept")?.to_owned(),
        read_terms: actions.str("read_terms").map(str::to_owned),
        use_local: actions.str("use_local").map(str::to_owned),
        text_sha256: crate::modules::datasets::store::hex(&h.finalize()),
    })
}

/// The notices a provider of `kind` (open-weight or not) needs before `use_`.
pub fn required(kind: &str, open_weight: bool, use_: &str) -> Vec<&'static str> {
    if open_weight || !super::spec::TRAINING_USES.contains(&use_) {
        return Vec::new();
    }
    if kind == "custom_command" {
        vec![DISTILLATION, SUBSCRIPTION_CLI]
    } else {
        vec![DISTILLATION]
    }
}

/// A notice with whether this person has accepted its current text.
#[derive(Debug, Clone, Serialize, ToSchema)]
#[schema(as = ProviderNoticeStatus)]
pub struct Status {
    /// The notice.
    pub notice: NoticeText,
    /// Accepted for this provider and use, in this version and text.
    pub acknowledged: bool,
    /// When.
    #[serde(with = "time::serde::rfc3339::option")]
    #[schema(value_type = Option<String>, format = DateTime)]
    pub acknowledged_at: Option<time::OffsetDateTime>,
}

/// Each required notice's status for `who`.
pub async fn statuses(
    conn: &mut sqlx::PgConnection,
    provider: (Uuid, &str, bool),
    use_: &str,
    who: &str,
) -> Result<Vec<Status>, sqlx::Error> {
    let mut out = Vec::new();
    for id in required(provider.1, provider.2, use_) {
        let Some(n) = text(id) else {
            // A required notice missing from the catalog never counts as accepted.
            return Err(sqlx::Error::Protocol(format!(
                "the guidance catalog has no notice {id}"
            )));
        };
        let at: Option<time::OffsetDateTime> = sqlx::query_scalar(
            "SELECT acknowledged_at FROM provider_notice_acks
              WHERE provider_id = $1 AND use_kind = $2 AND notice = $3 AND version = $4
                AND text_sha256 = $5 AND acknowledged_by = $6",
        )
        .bind(provider.0)
        .bind(use_)
        .bind(id)
        .bind(n.version as i32)
        .bind(&n.text_sha256)
        .bind(who)
        .fetch_optional(&mut *conn)
        .await?;
        out.push(Status {
            acknowledged: at.is_some(),
            acknowledged_at: at,
            notice: n,
        });
    }
    Ok(out)
}

/// Records `who` accepted `notice` (its current text) for `provider` and `use_`. Accepting
/// again changes nothing. True when this call recorded it.
pub async fn acknowledge(
    tx: &mut Tx,
    owner: (Uuid, Uuid),
    provider: Uuid,
    use_: &str,
    n: &NoticeText,
    who: &str,
) -> Result<bool, sqlx::Error> {
    let done = sqlx::query(
        "INSERT INTO provider_notice_acks (id, org_id, project_id, provider_id, use_kind, notice,
            version, text_sha256, acknowledged_by)
         VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9) ON CONFLICT DO NOTHING",
    )
    .bind(Uuid::now_v7())
    .bind(owner.0)
    .bind(owner.1)
    .bind(provider)
    .bind(use_)
    .bind(&n.id)
    .bind(n.version as i32)
    .bind(&n.text_sha256)
    .bind(who)
    .execute(&mut **tx)
    .await?;
    Ok(done.rows_affected() == 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_catalog_has_both_notices_with_a_text_hash() {
        for id in [DISTILLATION, SUBSCRIPTION_CLI] {
            let n = text(id).unwrap();
            assert!(n.version >= 1);
            assert_eq!(n.text_sha256.len(), 64);
            assert!(!n.body.is_empty());
            assert!(n.use_local.is_some());
        }
        assert!(text("nope").is_none());
    }

    #[test]
    fn only_closed_providers_used_for_training_need_notices() {
        assert_eq!(
            required("anthropic", false, "ai_labels"),
            vec![DISTILLATION]
        );
        assert_eq!(
            required("custom_command", false, "synthetic_data"),
            vec![DISTILLATION, SUBSCRIPTION_CLI]
        );
        assert!(required("local", true, "ai_labels").is_empty());
        assert!(required("anthropic", false, "evaluation").is_empty());
        assert!(required("custom_command", true, "judge_rewards").is_empty());
    }
}
