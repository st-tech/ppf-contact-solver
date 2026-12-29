// File: crates/ppf-cts-compute/cpu/sched.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
//! Scheduling policy: how work is cut up.
//!
//! Scheduling computes no values, so this is skeleton and has no shared body.
//! It exists as a module rather than as constants beside each kernel because the
//! policy is one decision applied in many places, and two copies of a policy
//! drift the way two copies of a kernel do, just more quietly: nothing fails,
//! the backend merely stops being tuned the way its measurements said.
//!
//! # The chunk rule, and why it is a rule rather than a number
//!
//! Measured on this project's reference host: a rayon region costs about 3
//! microseconds at its floor and 8 to 17 for a real one. So a chunk must carry
//! enough work to dwarf that, and few enough items that the tail does not idle
//! most of the pool. The rule that follows is **size a chunk so one call carries
//! roughly 10 to 30 microseconds of work**, which for a body costing `c`
//! nanoseconds per item is `10_000 / c` to `30_000 / c` items.
//!
//! Both ends were measured on the elastic body at about 237 ns per face:
//! 64 to 256 faces per chunk was the optimum (6.3x to 6.5x on 8 threads), 16 was
//! worse from region overhead, and 65536 was much worse from load imbalance,
//! because three chunks cannot fill eight threads. A number would encode the
//! elastic body's cost into kernels that cost something else; the rule scales.

/// Items per chunk for a body costing `nanos_per_item`.
///
/// Applies the rule above: target the middle of the 10 to 30 microsecond band,
/// which is 20 microseconds of work. Clamped so a very cheap body does not
/// produce an unbounded chunk and a very expensive one still yields at least
/// one item.
pub fn chunk_for(nanos_per_item: f64, total_items: usize) -> usize {
    const TARGET_NANOS: f64 = 20_000.0;
    const MAX_CHUNK: usize = 1 << 20;

    if total_items == 0 {
        return 1;
    }
    let cost = nanos_per_item.max(0.001);
    let ideal = (TARGET_NANOS / cost).round() as usize;
    ideal.clamp(1, MAX_CHUNK).min(total_items.max(1))
}

/// Below this much total work, run serially: the region costs more than the job.
///
/// Expressed in nanoseconds of total work rather than in items, because the
/// threshold is about the region's cost and not about the item count. The bound
/// is the measured upper end of a real region, so a job below it cannot repay
/// even one.
pub fn should_run_serially(nanos_per_item: f64, total_items: usize) -> bool {
    const REGION_NANOS: f64 = 17_000.0;
    nanos_per_item.max(0.0) * total_items as f64 <= REGION_NANOS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_chunk_rule_reproduces_the_measured_optimum() {
        // The elastic body was measured at about 237 ns per face, and 64 to 256
        // faces per chunk measured best. The rule must land inside that band
        // without being told about it.
        let chunk = chunk_for(237.0, 200_000);
        assert!(
            (64..=256).contains(&chunk),
            "the rule gave {chunk}, outside the measured optimum of 64 to 256"
        );
    }

    #[test]
    fn a_cheaper_body_gets_a_proportionally_larger_chunk() {
        let expensive = chunk_for(237.0, 1_000_000);
        let cheap = chunk_for(2.0, 1_000_000);
        assert!(
            cheap > expensive * 10,
            "a body about 100x cheaper should take a much larger chunk; got \
             {cheap} against {expensive}"
        );
    }

    #[test]
    fn a_chunk_never_exceeds_the_work_available() {
        assert_eq!(chunk_for(0.5, 10), 10);
        assert_eq!(chunk_for(1000.0, 0), 1);
    }

    #[test]
    fn a_chunk_is_never_zero() {
        // A body so expensive that the ideal chunk rounds below one still has to
        // make progress.
        assert_eq!(chunk_for(1.0e9, 1000), 1);
    }

    #[test]
    fn a_job_smaller_than_one_region_runs_serially() {
        // 100 items at 2 ns is 200 ns of work against a region costing up to
        // 17 us: parallelising it is pure loss.
        assert!(should_run_serially(2.0, 100));
        // 200k faces at 237 ns is 47 ms: obviously worth a region.
        assert!(!should_run_serially(237.0, 200_000));
    }
}
