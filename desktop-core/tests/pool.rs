use std::time::Duration;
use strata_desktop_core::pool::*;
const WAIT: Duration = Duration::from_secs(3);
fn pool(shared: bool, limit: usize) -> Pool {
    Pool::new(
        (0..3)
            .map(|i| Worker {
                id: format!("w{i}"),
                group: if shared { "g0".into() } else { format!("g{i}") },
                slots: 1,
                request_bytes: 10,
            })
            .collect(),
        (0..3)
            .map(|i| ResourceGroup {
                id: format!("g{i}"),
                slots: 2,
                available_bytes: 15,
            })
            .collect(),
        limit,
    )
    .unwrap()
}
#[tokio::test]
async fn three_workers_and_queue_then_handoff() {
    let p = pool(false, 2);
    let a = p.acquire(vec![0], WAIT).await.unwrap();
    let b = p.acquire(vec![1], WAIT).await.unwrap();
    let c = p.acquire(vec![2], WAIT).await.unwrap();
    assert_eq!(p.snapshot().active, 3);
    let pp = p.clone();
    let fourth = tokio::spawn(async move { pp.acquire(vec![0, 1, 2], WAIT).await.unwrap() });
    tokio::task::yield_now().await;
    assert_eq!(p.snapshot().queued, 1);
    drop(b);
    let d = fourth.await.unwrap();
    assert_eq!(d.worker(), 1);
    drop((a, c, d));
    assert_eq!(p.snapshot().active, 0);
}
#[tokio::test]
async fn fifo_and_unrelated_worker_avoids_head_of_line_blocking() {
    let p = pool(false, 4);
    let hold = p.acquire(vec![0], WAIT).await.unwrap();
    let pp = p.clone();
    let first = tokio::spawn(async move { pp.acquire(vec![0], WAIT).await.unwrap() });
    tokio::task::yield_now().await;
    let pp = p.clone();
    let second = tokio::spawn(async move { pp.acquire(vec![0], WAIT).await.unwrap() });
    tokio::task::yield_now().await;
    let independent = p.acquire(vec![1], WAIT).await.unwrap();
    drop(hold);
    let first = first.await.unwrap();
    assert!(!second.is_finished());
    drop(first);
    drop(second.await.unwrap());
    drop(independent);
    assert_eq!(p.snapshot().active, 0);
}
#[tokio::test]
async fn cancel_timeout_and_queue_bound_release_every_reservation() {
    let p = pool(false, 1);
    let hold = p.acquire(vec![0], WAIT).await.unwrap();
    let pp = p.clone();
    let pending = tokio::spawn(async move { pp.acquire(vec![0], WAIT).await });
    tokio::task::yield_now().await;
    assert!(matches!(
        p.acquire(vec![0], WAIT).await,
        Err(AdmissionError::Full)
    ));
    pending.abort();
    let _ = pending.await;
    assert_eq!(p.snapshot().queued, 0);
    assert!(matches!(
        p.acquire(vec![0], Duration::from_millis(10)).await,
        Err(AdmissionError::Expired)
    ));
    assert_eq!(p.snapshot().queued, 0);
    drop(hold);
    let lease = p.acquire(vec![0], WAIT).await.unwrap();
    drop(lease);
    assert_eq!(p.snapshot().active, 0);
}
#[tokio::test]
async fn shared_memory_budget_prevents_alias_overbooking() {
    let p = pool(true, 2);
    let a = p.acquire(vec![0], WAIT).await.unwrap();
    assert!(matches!(
        p.acquire(vec![1], Duration::from_millis(10)).await,
        Err(AdmissionError::Expired)
    ));
    drop(a);
    let b = p.acquire(vec![1], WAIT).await.unwrap();
    drop(b);
}
#[tokio::test]
async fn dispatch_cancel_race_does_not_leak() {
    let p = pool(false, 8);
    for _ in 0..100 {
        let a = p.acquire(vec![0], WAIT).await.unwrap();
        let pp = p.clone();
        let b = tokio::spawn(async move { pp.acquire(vec![0], WAIT).await });
        tokio::task::yield_now().await;
        drop(a);
        b.abort();
        let _ = b.await;
        assert_eq!(p.snapshot().active, 0);
        assert_eq!(p.snapshot().queued, 0);
    }
}
#[tokio::test]
async fn unhealthy_worker_waits_and_other_worker_continues() {
    let p = pool(false, 2);
    p.set_ready(0, false).unwrap();
    let pp = p.clone();
    let a = tokio::spawn(async move { pp.acquire(vec![0], WAIT).await.unwrap() });
    tokio::task::yield_now().await;
    let b = p.acquire(vec![1], WAIT).await.unwrap();
    assert_eq!(p.snapshot().queued, 1);
    p.set_ready(0, true).unwrap();
    drop(a.await.unwrap());
    drop(b);
}
