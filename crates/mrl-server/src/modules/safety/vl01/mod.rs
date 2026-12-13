//! D-VL-01 critic health over the current attempt's value loss.

use std::collections::BTreeMap;

/// The most recent value and the 22 preceding steps, when available.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Health {
    Clear,
    Spike,
    NonFinite,
}

pub(crate) fn critic(points: &BTreeMap<i64, f64>) -> Option<(i64, Health)> {
    let (&step, &value) = points.last_key_value()?;
    if !value.is_finite() {
        return Some((step, Health::NonFinite));
    }
    let start = step.checked_sub(22)?;
    let Some(mut baseline) = (start..start + 20)
        .map(|s| points.get(&s).copied().filter(|v| v.is_finite()))
        .collect::<Option<Vec<_>>>()
    else {
        return Some((step, Health::Clear));
    };
    baseline.sort_by(f64::total_cmp);
    let threshold = 10.0 * (baseline[9] * 0.5 + baseline[10] * 0.5).max(1e-8);
    let spike = (step - 2..=step).all(|s| points.get(&s).is_some_and(|&v| v > threshold));
    Some((step, if spike { Health::Spike } else { Health::Clear }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requires_a_critic_and_consecutive_spikes() {
        let mut points = BTreeMap::new();
        assert!(critic(&points).is_none());
        points.extend((1..=20).map(|s| (s, 1.0)));
        for s in [21, 23] {
            points.insert(s, 11.0);
            assert_eq!(critic(&points), Some((s, Health::Clear)));
        }
        points.insert(22, 11.0);
        assert_eq!(critic(&points), Some((23, Health::Spike)));
        points.insert(24, 1.0);
        assert_eq!(critic(&points), Some((24, Health::Clear)));
        points.insert(25, f64::NAN);
        assert_eq!(critic(&points), Some((25, Health::NonFinite)));
    }
}
