//! First-party runtime sources available on a node with no prior project checkout.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use crate::attempts::AttemptError;
use crate::AgentError;

include!(concat!(env!("OUT_DIR"), "/builtin_runtime.rs"));

const LOCK: &[u8] = include_bytes!("../../../../python/builtin-env/uv.lock");
const TRL_LOCK: &[u8] = include_bytes!("../../../../python/adapters/mrl-adapter-trl/uv.lock");
const VERL_LOCK: &[u8] = include_bytes!("../../../../python/adapters/mrl-adapter-verl/uv.lock");
const VERL_PREFIX: &str = ".mrl-verl-";
pub(crate) const EMBEDDED_VERL_VERSION: &str = "0.1.0";
const PREFIX: &str = ".mrl-builtin-";
const TRL_PREFIX: &str = ".mrl-trl-";
pub(crate) const EMBEDDED_TRL_VERSION: &str = "0.2.2";

fn digest(files: &[(&str, &[u8])]) -> String {
    let mut manifest = String::new();
    for (path, bytes) in SHARED_FILES.iter().chain(files) {
        manifest.push_str(&mrl_storage::sha256_hex(path.as_bytes()));
        manifest.push_str(&mrl_storage::sha256_hex(bytes));
    }
    mrl_storage::sha256_hex(manifest.as_bytes())
}

pub(crate) fn lock_hash() -> String {
    mrl_storage::sha256_hex(LOCK)
}

fn builtin_digest() -> &'static str {
    static DIGEST: OnceLock<String> = OnceLock::new();
    DIGEST.get_or_init(|| digest(BUILTIN_FILES))
}

pub(crate) fn project(state: &Path, lock_sha256: &str) -> Result<Option<PathBuf>, AttemptError> {
    if lock_sha256 != lock_hash() {
        return Ok(None);
    }
    materialize_project(
        state,
        PREFIX,
        builtin_digest(),
        BUILTIN_FILES,
        "builtin-env",
    )
    .map(Some)
}

pub(crate) fn trl_project(
    state: &Path,
    lock_sha256: &str,
) -> Result<Option<PathBuf>, AttemptError> {
    if lock_sha256 != mrl_storage::sha256_hex(TRL_LOCK) {
        return Ok(None);
    }
    static DIGEST: OnceLock<String> = OnceLock::new();
    materialize_project(
        state,
        TRL_PREFIX,
        DIGEST.get_or_init(|| digest(TRL_FILES)),
        TRL_FILES,
        "adapters/mrl-adapter-trl",
    )
    .map(Some)
}

pub(crate) fn verl_project(
    state: &Path,
    lock_sha256: &str,
) -> Result<Option<PathBuf>, AttemptError> {
    if lock_sha256 != mrl_storage::sha256_hex(VERL_LOCK) {
        return Ok(None);
    }
    static DIGEST: OnceLock<String> = OnceLock::new();
    materialize_project(
        state,
        VERL_PREFIX,
        DIGEST.get_or_init(|| digest(VERL_FILES)),
        VERL_FILES,
        "adapters/mrl-adapter-verl",
    )
    .map(Some)
}

fn materialize_project(
    state: &Path,
    prefix: &str,
    digest: &str,
    files: &[(&str, &[u8])],
    project: &str,
) -> Result<PathBuf, AttemptError> {
    let root = state.join("runtimes").join(format!("{prefix}{digest}"));
    let ready = root.join(".ready");
    if !ready.is_file() {
        for (path, bytes) in SHARED_FILES.iter().chain(files) {
            let destination = root.join(path);
            if let Some(dir) = destination.parent() {
                std::fs::create_dir_all(dir).map_err(|e| AgentError::state(dir, e))?;
            }
            crate::state::atomic_write(&destination, bytes)
                .map_err(|e| AgentError::state(&destination, e))?;
        }
        crate::state::atomic_write(&ready, b"").map_err(|e| AgentError::state(&ready, e))?;
    }
    Ok(root.join(project))
}

pub(crate) fn cache_suffix(project: &Path) -> Option<&str> {
    let (root, prefix) = match project.file_name()?.to_str()? {
        "builtin-env" => (project.parent()?, PREFIX),
        "mrl-adapter-verl" => (project.parent()?.parent()?, VERL_PREFIX),
        "mrl-adapter-trl" => (project.parent()?.parent()?, TRL_PREFIX),
        _ => return None,
    };
    let hash = root.file_name()?.to_str()?.strip_prefix(prefix)?;
    (hash.len() == 64 && hash.bytes().all(|c| c.is_ascii_hexdigit())).then_some(hash)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verl_stages_the_exact_lock_adapter_and_shared_runtime() {
        let state = tempfile::tempdir().unwrap();
        let hash = mrl_storage::sha256_hex(VERL_LOCK);
        let project = verl_project(state.path(), &hash).unwrap().unwrap();
        assert!(cache_suffix(&project).is_some());
        assert_eq!(std::fs::read(project.join("uv.lock")).unwrap(), VERL_LOCK);
        for file in [
            "src/mrl_adapter_verl/engine.py",
            "src/mrl_adapter_verl/mrl-engine.yaml",
            "../../mrl-runtime/pyproject.toml",
            "../../mrl-rewards/pyproject.toml",
        ] {
            assert!(project.join(file).is_file());
        }
        assert!(verl_project(state.path(), &lock_hash()).unwrap().is_none());
    }

    #[test]
    fn trl_source_has_its_own_environment_even_with_the_same_lock() {
        let state = tempfile::tempdir().unwrap();
        let hash = mrl_storage::sha256_hex(TRL_LOCK);
        let project = trl_project(state.path(), &hash).unwrap().unwrap();
        assert_ne!(
            project,
            state
                .path()
                .join("runtimes")
                .join(format!("uv-sha256-{hash}"))
        );
        assert!(cache_suffix(&project).is_some());
        assert_eq!(std::fs::read(project.join("uv.lock")).unwrap(), TRL_LOCK);
        let manifest =
            std::fs::read_to_string(project.join("src/mrl_adapter_trl/mrl-engine.yaml")).unwrap();
        assert!(manifest.contains(&format!("version: {EMBEDDED_TRL_VERSION}")));
        assert!(manifest.contains("mrl_adapter_trl.preference:TrlEngine"));
        assert!(project
            .join("../../mrl-runtime/src/mrl_runtime/adapter/events.py")
            .is_file());
    }

    #[test]
    fn pinned_builtin_runtime_is_available_on_a_new_node() {
        let state = tempfile::tempdir().unwrap();
        let hash = mrl_storage::sha256_hex(LOCK);
        assert!(project(state.path(), &"0".repeat(64)).unwrap().is_none());
        let env = project(state.path(), &hash).unwrap().unwrap();
        assert_eq!(std::fs::read(env.join("uv.lock")).unwrap(), LOCK);
        assert!(env
            .join("../mrl-runtime/src/mrl_runtime/builtin/import_model.py")
            .is_file());
        assert_eq!(cache_suffix(&env), Some(builtin_digest()));
        assert_eq!(project(state.path(), &hash).unwrap(), Some(env));
    }
}
