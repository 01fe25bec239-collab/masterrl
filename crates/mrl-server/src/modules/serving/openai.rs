//! Per-member credentials and OpenAI text/chat responses on loopback.
use super::*;
use crate::{
    modules::{auth::credentials, tenancy},
    seams::{Principal, PrincipalKind, RequestMeta, SeamError},
};
use axum::{
    body::{Body, Bytes},
    extract::{DefaultBodyLimit, State},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::post,
    Json,
};
use mrl_agent::serving::Generation;
use mrl_domain::ids::UserId;
use playground::{PlaygroundChat, PlaygroundMessage, PlaygroundReply, PlaygroundToken};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::sync::atomic::Ordering;
use tokio_util::sync::CancellationToken;

const WARNING: &str = "This chat template differs from the one used in training.";
fn unauthorized() -> JobsError {
    ApiError::new(
        ErrorCode::Unauthenticated,
        "Use a current Playground token for this session.",
    )
    .into()
}

enum Client {
    Local(Vec<u8>),
    Signed(Retry),
}

impl Core {
    pub async fn token(
        &self,
        state: &AppState,
        ctx: &RequestContext,
        access: Access,
        id: Uuid,
    ) -> Result<PlaygroundToken> {
        let port = self.port.load(Ordering::Acquire);
        if port == 0 {
            return Err(unavailable(()));
        }
        let issuer = if ctx.principal.kind == PrincipalKind::Service {
            Some(
                credentials::token_grant(&self.db, &ctx.principal.id)
                    .await?
                    .ok_or_else(unauthorized)?,
            )
        } else {
            None
        };
        let mut tx = self.db.begin().await?;
        let s = self.locked(&mut tx, &access, id).await?;
        if s.state != "READY" {
            return Err(JobsError::illegal("Wait for the model to be ready."));
        }
        let mut bytes = [0u8; 32];
        getrandom::fill(&mut bytes).map_err(unavailable)?;
        let key = crate::modules::models::store::hex(&bytes);
        sqlx::query(
            "INSERT INTO playground_keys(session_id,member_id,digest,issuer_token,not_after)
             VALUES ($1,$2,$3,$4,$5) ON CONFLICT(session_id,member_id) DO UPDATE SET
             digest=excluded.digest,issuer_token=excluded.issuer_token,not_after=excluded.not_after",
        )
        .bind(id)
        .bind(&access.who)
        .bind(Sha256::digest(key.as_bytes()).to_vec())
        .bind(issuer.as_ref().map(|g| g.id.to_string()))
        .bind(issuer.map(|g| g.expires_at))
        .execute(&mut *tx)
        .await?;
        scope::audit(
            &mut tx,
            state,
            ctx,
            access.scope,
            "playground.issue_token",
            id.to_string(),
        )
        .await?;
        tx.commit().await?;
        Ok(PlaygroundToken {
            base_url: format!("http://127.0.0.1:{port}/v1"),
            key,
        })
    }

    async fn authenticate(
        &self,
        state: &AppState,
        h: &HeaderMap,
    ) -> Result<(RequestContext, Access, Uuid, Vec<u8>)> {
        let key = h
            .get("authorization")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.strip_prefix("Bearer "))
            .filter(|v| v.len() == 64)
            .ok_or_else(unauthorized)?;
        let digest = Sha256::digest(key.as_bytes()).to_vec();
        let (id, who, org, project, issuer): (Uuid, String, Uuid, Uuid, Option<String>) = sqlx::query_as(
            "SELECT s.id,k.member_id,s.org_id,s.project_id,k.issuer_token FROM playground_keys k
             JOIN playground_sessions s ON k.session_id=s.id WHERE digest=$1 AND s.state='READY'
             AND (k.not_after IS NULL OR k.not_after>now())",
        )
        .bind(&digest)
        .fetch_optional(self.db.pool())
        .await?
        .ok_or_else(unauthorized)?;
        let user = who.parse::<UserId>().map_err(|_| unauthorized())?;
        if !tenancy::is_active(&self.db, user).await? {
            return Err(unauthorized());
        }
        let principal = if let Some(id) = issuer {
            // Reauthorize as the issuing token, including its current scopes and project.
            let grant = credentials::token_grant(&self.db, &id)
                .await?
                .filter(|g| g.user == user)
                .ok_or_else(unauthorized)?;
            Principal {
                id,
                kind: PrincipalKind::Service,
                org: grant.org.map(|o| o.to_string()),
            }
        } else {
            tenancy::principal_for(&self.db, state.config.server.mode, user).await?
        };
        let ctx = RequestContext::new(
            principal,
            &RequestMeta {
                request_id: Uuid::now_v7().to_string(),
                trace_id: Uuid::now_v7().simple().to_string(),
            },
        );
        let scope = self
            .scope(state, &ctx, &ProjectId::from_uuid(project).to_string())
            .await?;
        if scope.scope.0 != org {
            return Err(unauthorized());
        }
        Ok((ctx, scope, id, digest))
    }

    pub async fn chat(
        &self,
        state: &AppState,
        ctx: &RequestContext,
        access: Access,
        body: PlaygroundChat,
        retry: Retry,
    ) -> Result<PlaygroundReply> {
        let id = scope::parse_id(&body.session_id, "session")?;
        let request = Request {
            model: body.session_id,
            messages: Some(body.messages),
            prompt: None,
            max_tokens: body.max_tokens,
            temperature: body.temperature,
            top_p: body.top_p,
            stream: None,
        };
        let job = self
            .dispatch(
                state,
                ctx,
                access,
                id,
                request.input(true)?,
                Client::Signed(retry),
            )
            .await?;
        let output = job.wait().await?;
        Ok(PlaygroundReply {
            text: output.content,
            warning: job.warning,
        })
    }

    async fn dispatch(
        &self,
        state: &AppState,
        ctx: &RequestContext,
        access: Access,
        id: Uuid,
        request: Generation,
        client: Client,
    ) -> Result<Pending> {
        let mut tx = self.db.begin().await?;
        let s = self.locked(&mut tx, &access, id).await?;
        lifecycle::retire_failed(&mut *tx, Some(id)).await?;
        let rid = request.id.parse::<Uuid>().map_err(unavailable)?;
        let limit = request.max_tokens;
        if let Client::Signed(retry) = &client {
            if let Some(existing) = retry.claim(&mut tx, &access, rid).await? {
                return Ok(Pending {
                    db: self.db.clone(),
                    rid: existing,
                    warning: s.warning,
                    limit,
                });
            }
        }
        if let Client::Local(hash) = client {
            if !sqlx::query_scalar::<_, bool>(
                "SELECT EXISTS(SELECT 1 FROM playground_keys WHERE session_id=$1 AND member_id=$2
                 AND digest=$3)",
            )
            .bind(id)
            .bind(&access.who)
            .bind(hash)
            .fetch_one(&mut *tx)
            .await?
            {
                return Err(unauthorized());
            }
        }
        if s.state != "READY" || s.lease_until <= time::OffsetDateTime::now_utc() {
            return Err(JobsError::illegal(
                "The model is not ready. Check the serving session.",
            ));
        }
        let command = self
            .send(
                &mut tx,
                id,
                s.node_id,
                &s.subject,
                Operation::Generate(request),
            )
            .await?;
        let created = sqlx::query(
            "INSERT INTO playground_generations(id,session_id,command_id) VALUES ($1,$2,$3) ON
             CONFLICT DO NOTHING",
        )
        .bind(rid)
        .bind(id)
        .bind(command)
        .execute(&mut *tx)
        .await?;
        if created.rows_affected() == 0 {
            return Err(ApiError::new(
                ErrorCode::RateLimited,
                "The model is busy. Wait for its answer and try again.",
            )
            .into());
        }
        sqlx::query("UPDATE playground_sessions SET used_at=now() WHERE id=$1")
            .bind(id)
            .execute(&mut *tx)
            .await?;
        scope::audit(
            &mut tx,
            state,
            ctx,
            access.scope,
            "playground.generate",
            id.to_string(),
        )
        .await?;
        tx.commit().await?;
        Ok(Pending {
            db: self.db.clone(),
            rid,
            warning: s.warning,
            limit,
        })
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    model: String,
    prompt: Option<String>,
    messages: Option<Vec<PlaygroundMessage>>,
    #[serde(alias = "max_completion_tokens")]
    max_tokens: Option<u32>,
    temperature: Option<f64>,
    top_p: Option<f64>,
    stream: Option<bool>,
}
impl Request {
    fn input(self, chat: bool) -> Result<Generation> {
        let messages = self.messages.unwrap_or_default();
        let size = messages.iter().map(|m| m.content.len()).sum::<usize>()
            + self.prompt.as_ref().map_or(0, String::len);
        let (max_tokens, temperature, top_p) = (
            self.max_tokens.unwrap_or(128),
            self.temperature.unwrap_or(0.7),
            self.top_p.unwrap_or(1.),
        );
        if !(1..=65536).contains(&size)
            || messages.len() > 64
            || self.prompt.is_some() == chat
            || messages.is_empty() == chat
            || messages.iter().any(|m| {
                !matches!(m.role.as_str(), "user" | "assistant" | "system")
                    || m.content.contains('\0')
            })
            || !(1..=1024).contains(&max_tokens)
            || (temperature != 0. && !(0.0001..=2.0).contains(&temperature))
            || !(0.0001..=1.).contains(&top_p)
        {
            return Err(invalid("Send a prompt or up to 64 chat messages, 1–1024 new tokens, temperature 0 or 0.0001–2 and top p 0.0001–1."));
        }
        Ok(Generation {
            id: Uuid::now_v7().to_string(),
            prompt: self.prompt,
            messages: messages.into_iter().map(|m| json!(m)).collect(),
            max_tokens,
            temperature,
            top_p,
        })
    }
}

struct Pending {
    db: Db,
    rid: Uuid,
    warning: bool,
    limit: u32,
}
#[derive(sqlx::FromRow)]
struct Output {
    session_id: Uuid,
    content: String,
    prompt_tokens: Option<i32>,
    completion_tokens: Option<i32>,
    rejected: bool,
    failed: bool,
}
impl Pending {
    async fn read(&self) -> Result<Output> {
        let row = sqlx::query_as::<_, Output>(
            "SELECT g.session_id,g.content,g.prompt_tokens,g.completion_tokens,g.rejected,
             g.completion_tokens IS NULL AND (g.expires_at<=now() OR s.state<>'READY'
             OR c.state IN ('FAILED','EXPIRED','SUPERSEDED')) AS failed FROM
             playground_generations g
             JOIN playground_sessions s ON s.id=g.session_id JOIN agent_commands c ON
             c.id=g.command_id
             WHERE g.id=$1",
        )
        .bind(self.rid)
        .fetch_optional(self.db.pool())
        .await?
        .ok_or_else(|| unavailable(()))?;
        if row.rejected || row.completion_tokens.is_some() {
            sqlx::query("DELETE FROM playground_generations WHERE id=$1 AND NOT EXISTS (SELECT 1 FROM playground_requests WHERE result_id=$1)")
                .bind(self.rid)
                .execute(self.db.pool())
                .await?;
        }
        if row.rejected {
            return Err(invalid(
                "Generation failed. Check your message and sampling settings, then try again.",
            ));
        }
        if row.failed {
            lifecycle::retire_failed(self.db.pool(), Some(row.session_id)).await?;
            return Err(unavailable(()));
        }
        Ok(row)
    }
    async fn wait(&self) -> Result<Output> {
        loop {
            let row = self.read().await?;
            if row.completion_tokens.is_some() {
                return Ok(row);
            }
            tokio::time::sleep(Duration::from_millis(80)).await;
        }
    }

    fn render(&self, o: &Output, chat: bool, stream: bool, model: &str, offset: usize) -> Value {
        let text = &o.content[offset..];
        let reason = o.completion_tokens.map(|n| {
            if n >= self.limit as i32 {
                "length"
            } else {
                "stop"
            }
        });
        let mut choice = json!({"index":0,"finish_reason":reason});
        if chat {
            choice[if stream { "delta" } else { "message" }] =
                json!({"role":"assistant","content":text});
        } else {
            choice["text"] = json!(text);
        }
        let object = match (chat, stream) {
            (true, true) => "chat.completion.chunk",
            (true, false) => "chat.completion",
            _ => "text_completion",
        };
        let mut out = json!({
            "id":format!("cmpl-{}",self.rid),
            "created":time::OffsetDateTime::now_utc().unix_timestamp(),
            "object":object,
            "model":model,
            "choices":[choice],
        });
        if self.warning {
            out["warning"] = json!(WARNING);
        }
        if let (Some(a), Some(b)) = (o.prompt_tokens, o.completion_tokens) {
            out["usage"] = json!({"prompt_tokens":a,"completion_tokens":b,"total_tokens":a+b});
        }
        out
    }
    fn stream(self, chat: bool, model: String) -> Response {
        let stream = futures_util::stream::unfold(
            (self, model, 0, false),
            move |(job, model, offset, done)| async move {
                if done {
                    return None;
                }
                loop {
                    match job.read().await{
                    Ok(o) if o.content.len()>offset || o.completion_tokens.is_some()=>{
                        let done=o.completion_tokens.is_some();
                        let mut data=format!("data: {}\n\n",job.render(&o,chat,true,&model,offset));
                        if done{data.push_str("data: [DONE]\n\n");}
                        return Some((Ok::<_,std::convert::Infallible>(data),(job,model,o.content.len(),done)))
                    }
                    Err(_)=>return Some((Ok("data: {\"error\":{\"message\":\"Generation stopped. Check the session and prompt length.\"}}\n\n".to_owned()),(job,model,offset,true))),
                    _=>tokio::time::sleep(Duration::from_millis(50)).await
                }
                }
            },
        );
        (
            [
                ("content-type", "text/event-stream"),
                ("cache-control", "no-store"),
            ],
            Body::from_stream(stream),
        )
            .into_response()
    }
}

async fn request(
    State((core, state)): State<(Core, AppState)>,
    path: axum::extract::OriginalUri,
    h: HeaderMap,
    bytes: Bytes,
) -> Response {
    let result: Result<Response> = async {
        let (ctx, scope, id, digest) = core.authenticate(&state, &h).await?;
        let request: Request = serde_json::from_slice(&bytes)
            .map_err(|_| invalid("Check your completion request and model ID."))?;
        let model = request.model.clone();
        if model != id.to_string() {
            return Err(JobsError::not_found("model"));
        }
        let chat = path.path() == "/v1/chat/completions";
        let stream = request.stream.unwrap_or(false);
        let job = core
            .dispatch(
                &state,
                &ctx,
                scope,
                id,
                request.input(chat)?,
                Client::Local(digest),
            )
            .await?;
        if stream {
            return Ok(job.stream(chat, model));
        }
        let output = job.wait().await?;
        Ok(Json(job.render(&output, chat, false, &model, 0)).into_response())
    }
    .await;
    result.unwrap_or_else(|e| {
        let status = match &e {
            JobsError::Api(a) => a.code.status(),
            JobsError::Domain(d) => d.status,
            _ => StatusCode::SERVICE_UNAVAILABLE,
        };
        let message = if status.is_server_error() {
            "Check the model service and try again.".to_owned()
        } else {
            e.to_string()
        };
        (
            status,
            Json(json!({"error":{"message":message,"code":e.code(),"type":"request_error"}})),
        )
            .into_response()
    })
}

pub(super) async fn listen(
    core: Core,
    state: AppState,
    cancel: CancellationToken,
) -> std::result::Result<(), SeamError> {
    let err = |e: std::io::Error| SeamError::new("playground", e.to_string());
    let listener = tokio::net::TcpListener::bind((
        std::net::Ipv4Addr::LOCALHOST,
        state.config.playground_port,
    ))
    .await
    .map_err(err)?;
    core.port.store(
        listener.local_addr().map_err(err)?.port(),
        Ordering::Release,
    );
    let app = Router::new()
        .route("/v1/chat/completions", post(request))
        .route("/v1/completions", post(request))
        .layer(DefaultBodyLimit::max(128 * 1024))
        .with_state((core, state));
    axum::serve(listener, app)
        .with_graceful_shutdown(cancel.cancelled_owned())
        .await
        .map_err(err)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_unusable_sampling_on_both_routes() {
        for chat in [true, false] {
            for field in ["temperature", "top_p"] {
                let mut body = if chat {
                    json!({"model":"x","messages":[{"role":"user","content":"hi"}]})
                } else {
                    json!({"model":"x","prompt":"hi"})
                };
                body[field] = json!(1e-50);
                assert!(serde_json::from_value::<Request>(body)
                    .unwrap()
                    .input(chat)
                    .is_err());
            }
        }
    }
}
