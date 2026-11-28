//! `PUT /desktop/setup-preferences`: saves the app's preferences (theme, Beginner/Advanced)
//! into the setup profile that sync saves.
//!
//! Only the given keys change, in one statement on the profile row, so machines, teams and
//! other preferences written meanwhile (another window, a team join, a restore) are kept.

use super::{api, Desktop};
use crate::app::AppState;
use crate::error::{ApiError, ErrorCode, FieldError};
use crate::modules::jobs::JobsError;
use crate::seams::RequestContext;
use axum::extract::State;
use axum::{Extension, Json};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::sync::Arc;

/// Themes the app knows.
pub const THEMES: [&str; 3] = ["system", "light", "dark"];
/// Experience levels the app knows.
pub const MODES: [&str; 2] = ["beginner", "advanced"];

/// The preferences to change; a missing one keeps its saved value.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize, Serialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub struct DesktopSetupPreferences {
    /// `system`, `light` or `dark`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub theme: Option<String>,
    /// `beginner` or `advanced`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
}

fn check(p: &DesktopSetupPreferences) -> Result<Map<String, Value>, ApiError> {
    let mut errors = Vec::new();
    let mut patch = Map::new();
    for (name, value, allowed) in [
        ("theme", &p.theme, &THEMES[..]),
        ("mode", &p.mode, &MODES[..]),
    ] {
        let Some(v) = value else { continue };
        if allowed.contains(&v.as_str()) {
            patch.insert(name.to_owned(), Value::String(v.clone()));
        } else {
            errors.push(FieldError::new(
                format!("/{name}"),
                ErrorCode::FieldValue,
                format!("{name} must be one of: {}", allowed.join(", ")),
                format!("Send one of: {}.", allowed.join(", ")),
            ));
        }
    }
    if errors.is_empty() {
        Ok(patch)
    } else {
        Err(ApiError::validation(errors))
    }
}

#[utoipa::path(put, path = "/desktop/setup-preferences", tag = "desktop", operation_id = "desktop_put_setup_preferences",
    request_body = DesktopSetupPreferences,
    responses((status = 200, body = DesktopSetupPreferences, description = "The saved theme and mode"),
        (status = 409, description = "A team core (MRL-STATE-300)"),
        (status = 422, description = "An unknown theme or mode")))]
/// Saves the theme and mode into the setup profile, keeping everything else in it.
pub async fn put_setup_preferences(
    State(state): State<AppState>,
    Extension(desktop): Extension<Arc<Desktop>>,
    ctx: RequestContext,
    Json(body): Json<DesktopSetupPreferences>,
) -> Result<Json<DesktopSetupPreferences>, JobsError> {
    api::guard(&state, &ctx).await?;
    let patch = check(&body)?;
    let user = crate::modules::tenancy::acting_user(&desktop.db, &ctx.principal)
        .await?
        .ok_or_else(|| {
            ApiError::new(
                ErrorCode::Unauthenticated,
                "This sign-in has no account behind it.",
            )
        })?;
    let fresh = crate::modules::sync::SetupProfile {
        preferences: patch.clone(),
        ..Default::default()
    };
    let fresh = serde_json::to_value(&fresh)
        .map_err(|e| ApiError::new(ErrorCode::Internal, e.to_string()))?;
    let mut tx = desktop.db.begin().await?;
    let saved: Value = sqlx::query_scalar(
        "INSERT INTO setup_profiles (user_id, profile) VALUES ($1, $2)
         ON CONFLICT (user_id) DO UPDATE SET
           profile = jsonb_set(
             setup_profiles.profile, '{preferences}',
             CASE WHEN jsonb_typeof(setup_profiles.profile->'preferences') = 'object'
                  THEN setup_profiles.profile->'preferences' ELSE '{}'::jsonb END || $3),
           updated_at = now()
         RETURNING profile->'preferences'",
    )
    .bind(user.as_uuid())
    .bind(fresh)
    .bind(Value::Object(patch))
    .fetch_one(&mut *tx)
    .await
    .map_err(crate::db::DbError::from)?;
    api::audit(
        &mut tx,
        &state,
        &ctx,
        "desktop.preferences",
        &user.to_string(),
    )
    .await?;
    tx.commit().await.map_err(crate::db::DbError::from)?;
    let text = |k: &str| saved.get(k).and_then(Value::as_str).map(str::to_owned);
    Ok(Json(DesktopSetupPreferences {
        theme: text("theme"),
        mode: text("mode"),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_known_themes_and_modes_are_saved() {
        let ok = check(&DesktopSetupPreferences {
            theme: Some("dark".into()),
            mode: None,
        })
        .unwrap_or_else(|e| panic!("{e:?}"));
        assert_eq!(Value::Object(ok), serde_json::json!({"theme": "dark"}));
        let bad = check(&DesktopSetupPreferences {
            theme: Some("neon".into()),
            mode: Some("expert".into()),
        });
        assert!(bad.is_err());
    }
}
