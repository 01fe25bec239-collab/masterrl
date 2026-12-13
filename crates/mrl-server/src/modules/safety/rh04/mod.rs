//! D-RH-04 consumes independent audits of high-reward answers.
mod audit;
pub(crate) use audit::Audit;
use std::collections::BTreeMap;

pub(crate) const INPUT: &str = "rl/audit/top_reward_rejection_rate";

const MAX_RATE: f64 = 0.25;

/// A completed streak before a later failure cannot affect the current alert.
/// Keep its findings, but do not reopen or resolve it during ordered replay.
pub(crate) fn replay_floor(audits: &BTreeMap<i64, f64>) -> i64 {
    let mut readings = audits
        .iter()
        .rev()
        .filter(|(_, v)| (0.0..=1.0).contains(*v));
    readings.find(|(_, rate)| **rate > MAX_RATE);
    let mut clear = None;
    for (&step, &rate) in readings {
        if rate > MAX_RATE {
            clear = None;
        } else if let Some(end) = clear {
            return end;
        } else {
            clear = Some(step);
        }
    }
    -1
}

/// The step, start of the current streak and action for valid audit readings.
pub(crate) fn evaluate(audits: &BTreeMap<i64, f64>) -> Option<(i64, i64, Action)> {
    let mut recent = audits.iter().rev();
    let (&step, &rate) = recent.next()?;
    if !(0.0..=1.0).contains(&rate) {
        return None;
    }
    if rate <= MAX_RATE {
        return Some((step, step, Action::Clear));
    }
    let previous = recent
        .take_while(|(_, v)| **v > MAX_RATE && **v <= 1.)
        .last();
    match previous {
        Some((&onset, _)) => Some((step, onset, Action::Pause)),
        None => Some((step, step, Action::Warn)),
    }
}

#[derive(Debug, PartialEq)]
pub(crate) enum Action {
    Clear,
    Warn,
    Pause,
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_valid_independent_audits_count() {
        let mut audits = BTreeMap::new();
        assert!(evaluate(&audits).is_none());
        for (step, rate, expected) in [
            (5, 0.25, Some(Action::Clear)),
            (10, 0.4, Some(Action::Warn)),
            (20, 0.35, Some(Action::Pause)),
            (25, 1.1, None),
            (30, 0.1, Some(Action::Clear)),
        ] {
            audits.insert(step, rate);
            assert_eq!(evaluate(&audits).map(|(_, _, action)| action), expected);
        }
    }
}
