//! `LELEKA_POOL_TIMING=layers` (test tooling, off by default): one `leleka-serve pool-layer {json}` line per layer
//! window of the CPU expert pool. It splits the time of the pool's group into the dispatch of each phase (gate/up =
//! mode 5, down = mode 6): when the threads woke, when the last task of each ended, how long each computed, how the
//! tasks spread over the threads and how long a task took. All times are microseconds from the publication of the
//! phase; `[a,b,c,d]` is min, p50, p90, max over the threads (`task`: over the tasks).

use leleka_native_cpu_expert::{PhaseTrace, POOL_TIMING_STAGES};

/// What the engine knows about the group the pool just computed.
pub(super) struct GroupTraceInfo {
    pub(super) layer: usize,
    pub(super) tokens: usize,
    pub(super) entries: usize,
    pub(super) wall: std::time::Duration,
}

/// The pool's size and the group's expert count.
pub(super) struct PoolSize {
    pub(super) workers: usize,
    pub(super) experts: usize,
}

fn quantile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let at = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[at]
}

/// `[min,p50,p90,max]` of the values.
fn spread(mut v: Vec<f64>) -> String {
    v.sort_by(f64::total_cmp);
    format!("[{:.1},{:.1},{:.1},{:.1}]", quantile(&v, 0.0), quantile(&v, 0.5), quantile(&v, 0.9), quantile(&v, 1.0))
}

fn us(ns: u64) -> f64 {
    ns as f64 / 1e3
}

fn phase_json(p: &PhaseTrace) -> String {
    let wake = spread(p.threads.iter().map(|t| us(t.wake_ns)).collect());
    let last = spread(p.threads.iter().map(|t| us(t.last_ns)).collect());
    let busy = spread(p.threads.iter().map(|t| us(t.busy_ns)).collect());
    let per = spread(p.threads.iter().map(|t| f64::from(t.tasks)).collect());
    let task = spread(p.task_ns.iter().map(|&n| us(u64::from(n))).collect());
    let host = p.threads.iter().find(|t| t.host).map_or(0, |t| t.tasks);
    format!(
        "{{\"m\":{},\"tasks\":{},\"wall\":{:.1},\"wake\":{wake},\"last\":{last},\"busy\":{busy},\"per\":{per},\
         \"host\":{host},\"idle\":{},\"task\":{task}}}",
        p.mode,
        p.tasks,
        us(p.wall_ns),
        p.idle
    )
}

fn stages_json(stages: Option<[f64; POOL_TIMING_STAGES]>) -> String {
    let Some(s) = stages else { return "[]".to_owned() };
    let items: Vec<String> = s.iter().map(|ms| format!("{:.1}", ms * 1e3)).collect();
    format!("[{}]", items.join(","))
}

/// The line for one group (`stages` are the pool's host stage times in ms, `POOL_TIMING_NAMES` order).
pub(super) fn line(
    (info, size): (&GroupTraceInfo, &PoolSize),
    stages: Option<[f64; POOL_TIMING_STAGES]>,
    phases: &[PhaseTrace],
) -> String {
    let ph: Vec<String> = phases.iter().map(phase_json).collect();
    format!(
        "leleka-serve pool-layer {{\"layer\":{},\"tok\":{},\"experts\":{},\"entries\":{},\"workers\":{},\"wall\":{:.1},\
         \"stages\":{},\"ph\":[{}]}}",
        info.layer,
        info.tokens,
        size.experts,
        info.entries,
        size.workers,
        info.wall.as_secs_f64() * 1e6,
        stages_json(stages),
        ph.join(",")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_spread_is_min_median_p90_max() {
        assert_eq!(spread((1..=10).map(f64::from).collect()), "[1.0,6.0,9.0,10.0]");
        assert_eq!(spread(Vec::new()), "[0.0,0.0,0.0,0.0]");
    }

    #[test]
    fn a_group_without_stages_prints_an_empty_stage_list() {
        let info = GroupTraceInfo { layer: 7, tokens: 3, entries: 30, wall: std::time::Duration::from_micros(250) };
        let text = line((&info, &PoolSize { workers: 15, experts: 21 }), None, &[]);
        let head = "leleka-serve pool-layer {\"layer\":7,\"tok\":3,\"experts\":21,\"entries\":30,\"workers\":15,";
        assert!(text.starts_with(head));
        assert!(text.ends_with("\"wall\":250.0,\"stages\":[],\"ph\":[]}"));
    }
}
