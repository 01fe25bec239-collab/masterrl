//! Prefixed ids for the Evaluation Lab's own records (same text form as `mrl_domain::ids`:
//! a prefix, `_` and the UUID in Crockford base32). Evaluations use `EvaluationId` (`evr_`).

use mrl_domain::ids::{decode_base32, encode_base32};
use uuid::Uuid;

/// Suites.
pub const SUITE: &str = "evs";
/// Suite versions.
pub const SUITE_VERSION: &str = "evsv";
/// Benchmarks.
pub const BENCHMARK: &str = "bm";
/// Benchmark versions.
pub const BENCHMARK_VERSION: &str = "bmv";
/// Promotion requests.
pub const PROMOTION: &str = "prm";
/// Promotion policies.
pub const POLICY: &str = "prp";

/// `prefix_…` for `id`.
pub fn text(prefix: &str, id: Uuid) -> String {
    format!("{prefix}_{}", encode_base32(id.into_bytes()))
}

/// The UUID of a `prefix_…` id; `None` for anything else.
pub fn parse(prefix: &str, text: &str) -> Option<Uuid> {
    let rest = text.strip_prefix(prefix)?.strip_prefix('_')?;
    decode_base32(rest).ok().map(Uuid::from_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_round_trip_and_refuse_other_prefixes() {
        let id = Uuid::now_v7();
        let t = text(SUITE_VERSION, id);
        assert!(t.starts_with("evsv_"));
        assert_eq!(parse(SUITE_VERSION, &t), Some(id));
        assert_eq!(parse(SUITE, &t), None, "evs_ is not a prefix of evsv_ ids");
        assert_eq!(parse(SUITE_VERSION, &t.to_lowercase()), Some(id));
        assert_eq!(parse(SUITE_VERSION, "evsv_x"), None);
    }
}
