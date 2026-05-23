use std::time::Duration;

use indicatif::{MultiProgress, ProgressBar, ProgressStyle};

/// Add a new spinner to `mp` with the given label as its initial message.
///
/// The spinner auto-ticks every 100 ms and shows elapsed time.  Call
/// `pb.finish_with_message(...)` once the associated task is complete.
pub fn make_spinner(mp: &MultiProgress, label: &str) -> ProgressBar {
    let pb = mp.add(ProgressBar::new_spinner());
    pb.set_style(
        ProgressStyle::with_template("{spinner:.cyan} [{elapsed_precise}] {msg}")
            .unwrap()
            .tick_strings(&["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏", "✓"]),
    );
    pb.set_message(label.to_string());
    pb.enable_steady_tick(Duration::from_millis(100));
    pb
}
