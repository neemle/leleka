//! A stated host for the end-to-end tests (built only with `--features test-fakes`).
//!
//! The end-to-end tests spawn the real `leleka` binary, and `probe` would read the machine they run on: its RAM, its
//! free disk and its GPU. The planner sizes the pinned or the mapped archive form from exactly those numbers, so the
//! same command printed a different plan on a 16 GB CI runner than on the 5090 server. A test that needs a host
//! states it in `LELEKA_TEST_HOST` as one JSON document; `probe` then replaces the memory, the GPUs and the free
//! space of every directory with it and leaves everything else (processes, files, ports, tools) as it found it.

use super::{Facts, Gpu, Memory};

#[derive(serde::Deserialize)]
struct StatedHost {
    memory: Memory,
    gpus: Vec<Gpu>,
    free_bytes: u64,
}

/// `facts` with the host of `LELEKA_TEST_HOST` laid over them; unchanged when the variable is not set.
pub(super) fn pretend(facts: Facts) -> Facts {
    pretend_with(facts, crate::env_settings::test_host())
}

fn pretend_with(mut facts: Facts, text: Option<String>) -> Facts {
    let Some(text) = text else {
        return facts;
    };
    let stated: StatedHost = serde_json::from_str(&text).expect("LELEKA_TEST_HOST is one JSON host description");
    facts.memory = stated.memory;
    facts.cgroup_memory_max = None;
    facts.lab_holder = false;
    facts.nvidia_smi_found = !stated.gpus.is_empty();
    facts.nvidia_smi_error = stated.gpus.is_empty().then(|| "nvidia-smi was not found in PATH".to_owned());
    facts.gpus = stated.gpus;
    for dir in facts.dirs.values_mut() {
        dir.free_bytes = Some(stated.free_bytes);
    }
    facts
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::facts::DirFact;

    const CARD: &str =
        r#"{"index": 0, "name": "g", "driver": "595.71", "vram_total_mib": 32607, "vram_free_mib": 1, "sm": 120}"#;

    fn stated(cards: &str) -> String {
        let memory = r#"{"total": 17179869184, "available": 12884901888, "swap_total": 0}"#;
        format!(r#"{{"memory": {memory}, "gpus": [{cards}], "free_bytes": 1000}}"#)
    }

    fn probed() -> Facts {
        let mut facts = Facts { cgroup_memory_max: Some(1), lab_holder: true, ..Facts::default() };
        facts.memory.total = 5;
        facts.dirs.insert("state".into(), DirFact { free_bytes: Some(7), ..DirFact::default() });
        facts
    }

    #[test]
    fn an_unset_variable_leaves_the_probed_host_as_it_is() {
        let facts = pretend_with(probed(), None);
        assert_eq!(facts.memory.total, 5);
        assert_eq!(facts.dirs["state"].free_bytes, Some(7));
        assert!(facts.lab_holder && facts.gpus.is_empty());
    }

    #[test]
    fn a_stated_host_replaces_the_memory_the_gpus_and_the_free_space() {
        let facts = pretend_with(probed(), Some(stated(CARD)));
        assert_eq!((facts.memory.total, facts.memory.available), (16 << 30, 12 << 30));
        assert_eq!(facts.gpus.len(), 1);
        assert_eq!(facts.gpus[0].sm, Some(120));
        assert!(facts.nvidia_smi_found && facts.nvidia_smi_error.is_none());
        assert_eq!(facts.dirs["state"].free_bytes, Some(1000));
        assert!(facts.cgroup_memory_max.is_none() && !facts.lab_holder);
    }

    #[test]
    fn a_stated_host_without_cards_reports_that_nvidia_smi_is_missing() {
        let facts = pretend_with(probed(), Some(stated("")));
        assert!(facts.gpus.is_empty() && !facts.nvidia_smi_found);
        assert!(facts.nvidia_smi_error.is_some());
    }
}
