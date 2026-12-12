//! Debounce hard thresholds and leave headroom before rearming.

use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Level {
    Soft,
    Hard,
}

#[derive(Default)]
pub(super) struct Threshold {
    active: Option<Level>,
    hot_since: Option<Instant>,
    hard_reported: Option<Instant>,
}

impl Threshold {
    pub(super) fn sample(
        &mut self,
        value: f64,
        soft: f64,
        hard: f64,
        clear: f64,
        dwell: Duration,
        now: Instant,
    ) -> Option<Level> {
        if !value.is_finite() {
            return None;
        }
        if value <= clear {
            *self = Self::default();
            return None;
        }
        let hard_due = if value >= hard {
            now.duration_since(*self.hot_since.get_or_insert(now)) >= dwell
        } else {
            self.hot_since = None;
            false
        };
        let next = match self.active {
            _ if hard_due
                && self
                    .hard_reported
                    .is_none_or(|last| now.duration_since(last) >= Duration::from_secs(10)) =>
            {
                self.hard_reported = Some(now);
                Some(Level::Hard)
            }
            Some(Level::Hard) => None,
            None if value >= soft => Some(Level::Soft),
            _ => None,
        };
        if next.is_some() {
            self.active = next;
        }
        next
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hysteresis_and_continuous_thermal_dwell() {
        let start = Instant::now();
        let mut state = Threshold::default();
        let mut sample = |value, secs| {
            state.sample(
                value,
                80.0,
                90.0,
                75.0,
                Duration::from_secs(60),
                start + Duration::from_secs(secs),
            )
        };
        assert_eq!(sample(80.0, 0), Some(Level::Soft));
        assert_eq!(sample(92.0, 1), None);
        assert_eq!(sample(89.0, 60), None);
        assert_eq!(sample(92.0, 61), None);
        assert_eq!(sample(91.0, 121), Some(Level::Hard));
        assert_eq!(sample(91.0, 124), None);
        assert_eq!(sample(91.0, 160), Some(Level::Hard));
        assert_eq!(sample(77.0, 161), None);
        assert_eq!(sample(91.0, 162), None);
        assert_eq!(sample(75.0, 163), None);
        assert_eq!(sample(81.0, 164), Some(Level::Soft));
    }
}
