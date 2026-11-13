//! The stages of `Fetcher::inventory`: the index, the shard headers, the checks and the two reports.

use super::{BTreeMap, BTreeSet, Fetcher, Result, Row, Value};

impl Fetcher {
    /// The `mtp.*` tensors of the checkpoint index and the shard that holds each.
    pub(super) async fn mtp_shards(&self) -> Result<BTreeMap<String, String>> {
        let index: Value = serde_json::from_slice(
            &self
                .get(&format!("{}model.safetensors.index.json", self.repo), None)
                .await?,
        )?;
        index["weight_map"]
            .as_object()
            .ok_or("index has no weight_map")?
            .iter()
            .filter(|(k, _)| k.starts_with("mtp."))
            .map(|(k, v)| {
                Ok((
                    k.clone(),
                    v.as_str().ok_or("shard name expected")?.to_owned(),
                ))
            })
            .collect()
    }

    /// One row per `mtp.*` tensor, read from the header of the shard that holds it.
    pub(super) async fn inventory_rows(&self, mtp: &BTreeMap<String, String>) -> Result<Vec<Row>> {
        let mut rows = Vec::new();
        for shard in mtp.values().collect::<BTreeSet<_>>() {
            let (base, header) = self.shard_header(shard).await?;
            for (name, meta) in &header {
                if mtp.get(name) == Some(shard) {
                    rows.push(header_row(name, shard, meta, base)?);
                }
            }
        }
        Ok(rows)
    }
}

fn header_row(name: &str, shard: &str, meta: &Value, base: u64) -> Result<Row> {
    let offsets = meta["data_offsets"]
        .as_array()
        .and_then(|o| Some((o.first()?.as_u64()?, o.get(1)?.as_u64()?)))
        .ok_or("data_offsets must hold two numbers")?;
    Ok(Row {
        name: name.to_owned(),
        shard: shard.to_owned(),
        dtype: meta["dtype"].as_str().unwrap_or_default().to_owned(),
        shape: meta["shape"]
            .as_array()
            .map(|s| s.iter().filter_map(Value::as_u64).collect())
            .unwrap_or_default(),
        start: base + offsets.0,
        end: base + offsets.1 - 1,
        bytes: offsets.1 - offsets.0,
    })
}

/// Every tensor the index names has a row.
pub(super) fn check_all_found(rows: &[Row], mtp: &BTreeMap<String, String>) -> Result<()> {
    let found: BTreeSet<&String> = rows.iter().map(|r| &r.name).collect();
    let missing: Vec<&String> = mtp.keys().filter(|k| !found.contains(k)).collect();
    if !missing.is_empty() {
        return Err(format!(
            "tensors named in the index but absent from their shard headers: {missing:?}"
        )
        .into());
    }
    Ok(())
}

/// The Markdown report of the inventory (also printed).
pub(super) fn inventory_markdown(rows: &[Row], total: u64) -> String {
    let mut lines = vec![
        "# MTP block in the BF16 checkpoint".to_owned(),
        String::new(),
        format!(
            "{} tensors, {:.3} GB, in {} shards.",
            rows.len(),
            total as f64 / 1e9,
            rows.iter().map(|r| &r.shard).collect::<BTreeSet<_>>().len()
        ),
        String::new(),
        "| tensor | dtype | shape | MB |".to_owned(),
        "|---|---|---|---:|".to_owned(),
    ];
    for r in rows {
        lines.push(format!(
            "| `{}` | {} | {} | {:.1} |",
            r.name,
            r.dtype,
            r.shape
                .iter()
                .map(u64::to_string)
                .collect::<Vec<_>>()
                .join("x"),
            r.bytes as f64 / 1e6
        ));
    }
    lines.join("\n") + "\n"
}
