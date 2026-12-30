use std::time::Instant;

/// Unit attached to a measured component.
pub enum Metric {
    /// Billions of floating-point operations per second.
    Gflops,
    /// Trillions of floating-point operations per second.
    Tflops,
    /// Billions of bytes per second.
    Gbs,
    /// Nanoseconds per dependent access.
    Nanoseconds,
}

/// Statistics for one component produced by repeated sustained samples.
pub struct Measured {
    /// Unit of every value in this struct.
    pub metric: Metric,
    /// Raw sample values in execution order.
    pub samples: Vec<f64>,
    /// Median of `samples`.
    pub median: f64,
    /// Smallest sample.
    pub min: f64,
    /// Largest sample.
    pub max: f64,
}

/// Minimum, median and maximum of `samples`.
///
/// The median of an even-length slice is the mean of the two middle values.
/// Panics when `samples` is empty.
pub fn stats(samples: &[f64]) -> (f64, f64, f64) {
    assert!(!samples.is_empty(), "stats requires at least one sample");

    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);

    let min = sorted[0];
    let max = sorted[sorted.len() - 1];
    let mid = sorted.len() / 2;
    let median = if sorted.len().is_multiple_of(2) {
        (sorted[mid - 1] + sorted[mid]) / 2.0
    } else {
        sorted[mid]
    };

    (min, median, max)
}

/// Call `step` until `seconds` have elapsed since `start`, returning the count.
///
/// `step` always runs at least once, so a very short budget cannot produce zero
/// work. Returns the number of completed calls.
pub fn repeat_until(start: Instant, seconds: f64, mut step: impl FnMut()) -> u64 {
    let mut count = 0;
    loop {
        step();
        count += 1;
        if start.elapsed().as_secs_f64() >= seconds {
            return count;
        }
    }
}

/// Run one untimed warmup, then `count` timed samples, and collect statistics.
///
/// `sample` returns the value of one sample in `metric` units; the raw values
/// are kept in execution order alongside `min`, `median` and `max`. Panics when
/// `count == 0`.
pub fn measure(
    metric: Metric,
    count: usize,
    warmup: impl FnOnce(),
    mut sample: impl FnMut() -> f64,
) -> Measured {
    assert!(count > 0, "measure requires at least one sample");

    warmup();
    let samples: Vec<f64> = (0..count).map(|_| sample()).collect();
    let (min, median, max) = stats(&samples);

    Measured {
        metric,
        samples,
        median,
        min,
        max,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stats_of_single_element() {
        assert_eq!(stats(&[4.0]), (4.0, 4.0, 4.0));
    }

    #[test]
    fn stats_of_odd_count_uses_middle_value() {
        assert_eq!(stats(&[3.0, 1.0, 2.0]), (1.0, 2.0, 3.0));
    }

    #[test]
    fn stats_of_even_count_averages_middle_values() {
        assert_eq!(stats(&[4.0, 1.0, 3.0, 2.0]), (1.0, 2.5, 4.0));
    }

    #[test]
    #[should_panic(expected = "stats requires at least one sample")]
    fn stats_of_empty_slice_panics() {
        stats(&[]);
    }

    #[test]
    fn repeat_until_runs_step_at_least_once() {
        let mut calls = 0;
        let count = repeat_until(Instant::now(), 0.0, || calls += 1);
        assert_eq!(count, 1);
        assert_eq!(calls, 1);
    }

    #[test]
    fn measure_collects_samples_and_statistics() {
        let mut values = [2.0, 4.0, 3.0].into_iter();
        let m = measure(Metric::Gflops, 3, || {}, || values.next().unwrap());
        assert_eq!(m.samples, vec![2.0, 4.0, 3.0]);
        assert_eq!((m.min, m.median, m.max), (2.0, 3.0, 4.0));
    }

    #[test]
    #[should_panic(expected = "measure requires at least one sample")]
    fn measure_with_zero_count_panics() {
        measure(Metric::Gflops, 0, || {}, || 1.0);
    }
}
