//! `ServerModule`: how a part plugs routes, docs, tasks and checks into the server.

use super::AppState;
use crate::config::Role;
use crate::seams::{ReadinessCheck, SeamError, StartupStep};
use axum::Router;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use tokio_util::sync::CancellationToken;

type TaskFn = Box<
    dyn FnOnce(CancellationToken) -> Pin<Box<dyn Future<Output = Result<(), SeamError>> + Send>>
        + Send,
>;

/// A long-running task (background job or event consumer) owned by the server.
///
/// It must return soon after `cancel` fires. `Err` shuts the server down (MRL-INTERNAL-009).
pub struct Task {
    /// Name for logs and errors.
    pub name: String,
    /// The role a process needs to run this task.
    pub role: Role,
    run: TaskFn,
}

impl Task {
    /// A task that runs `f(cancel)` when this process has `role`.
    pub fn new<F, Fut>(name: impl Into<String>, role: Role, f: F) -> Self
    where
        F: FnOnce(CancellationToken) -> Fut + Send + 'static,
        Fut: Future<Output = Result<(), SeamError>> + Send + 'static,
    {
        Self {
            name: name.into(),
            role,
            run: Box::new(move |cancel| Box::pin(f(cancel))),
        }
    }

    pub(crate) fn start(
        self,
        cancel: CancellationToken,
    ) -> Pin<Box<dyn Future<Output = Result<(), SeamError>> + Send>> {
        (self.run)(cancel)
    }
}

/// Mutual TLS for the shared gRPC listener, for a module that must see client certificates
/// (the agent gateway). With it the listener speaks TLS in solo mode too.
pub struct GrpcTls {
    /// Checks client certificates; it may allow connections without one. Handlers see the
    /// accepted chain as `ConnectInfo<crate::http::tls::TlsPeer>`.
    pub client_verifier: Arc<dyn tokio_rustls::rustls::server::danger::ClientCertVerifier>,
    /// Served to clients that ask (SNI) for one of `server_names`, and to every client when
    /// `[server.tls]` is not set.
    pub certified_key: Arc<tokio_rustls::rustls::sign::CertifiedKey>,
    /// Names `certified_key` is for, like `core.masterrl.internal`.
    pub server_names: Vec<String>,
    /// gRPC services (`package.Service`) that authenticate their callers themselves (client
    /// certificates, join tokens). In solo mode only these skip the launch-secret check.
    pub open_services: Vec<&'static str>,
    /// Told the listener's bound address once it is bound.
    pub on_listen: Box<dyn FnOnce(std::net::SocketAddr) + Send>,
}

/// One feature area of the server. Every method has an empty default.
///
/// Register a module by adding one line inside `// <mrl:register>` in `registry.rs`,
/// and its `mod` line inside `// <mrl:modules>` in `modules/mod.rs`.
pub trait ServerModule: Send + Sync {
    /// Short unique name, like `runs`.
    fn name(&self) -> &'static str;

    /// Signed-in routes, mounted under `/api/v1`.
    fn routes(&self) -> Router<AppState> {
        Router::new()
    }

    /// POST route patterns relative to `/api/v1` whose handlers own durable idempotency.
    fn handler_idempotency_paths(&self) -> &'static [&'static str] {
        &[]
    }

    /// Routes that need no sign-in (like a login endpoint), mounted under `/api/v1`.
    fn public_routes(&self) -> Router<AppState> {
        Router::new()
    }

    /// Only ticket-protected artifact transfer routes, for the separate Solo listener.
    fn transfer_routes(&self) -> Router<AppState> {
        Router::new()
    }

    /// OpenAPI fragment for `routes` and `public_routes`, with paths relative to `/api/v1`.
    fn openapi(&self) -> utoipa::openapi::OpenApi {
        utoipa::openapi::OpenApiBuilder::new().build()
    }

    /// Background tasks.
    fn background_tasks(&self) -> Vec<Task> {
        Vec::new()
    }

    /// Background tasks using the server's configured seams. Modules with no need for
    /// seams can continue to provide `background_tasks`.
    fn background_tasks_with_seams(&self, _seams: &crate::seams::Seams) -> Vec<Task> {
        self.background_tasks()
    }

    /// Tasks that invoke the same authorized operations as HTTP handlers.
    fn background_tasks_with_state(&self, state: &AppState) -> Vec<Task> {
        self.background_tasks_with_seams(&state.seams)
    }

    /// Checks behind `/readyz`.
    fn readiness_checks(&self) -> Vec<Arc<dyn ReadinessCheck>> {
        Vec::new()
    }

    /// Event consumers; they run like background tasks.
    fn event_consumers(&self) -> Vec<Task> {
        Vec::new()
    }

    /// gRPC services. Adding any makes the server bind the gRPC listener.
    fn grpc_services(&self, routes: &mut tonic::service::RoutesBuilder) {
        let _ = routes;
    }

    /// Mutual TLS for the gRPC listener (asked after the startup steps ran; the first module
    /// that returns one sets it).
    fn grpc_tls(&self) -> Option<GrpcTls> {
        None
    }

    /// Steps run in order before listeners open, like database migrations.
    fn startup_steps(&self) -> Vec<Arc<dyn StartupStep>> {
        Vec::new()
    }
}
