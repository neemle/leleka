//! Print the tensor inventory and per-token byte budget of a GGUF file.
//!
//! Run: `cargo run --release -p leleka-gguf --example gguf_inventory -- <file.gguf> [GB/s] [--json] [--partial]`
//! The optional bandwidth (default 36.0, the read ceiling measured on the reference laptop) gives the
//! decode speed ceiling if every per-token byte streamed at that rate. Only the header is read.
//! `--partial` skips the check that every tensor lies inside the file, for inspecting the header of a
//! file that is still downloading; the report then says nothing about the tensor data.

use leleka_gguf::inventory::{Group, Inventory};
use leleka_gguf::{Gguf, Limits};
use std::fs::File;
use std::io::BufReader;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let json = args.iter().any(|a| a == "--json");
    let partial = args.iter().any(|a| a == "--partial");
    let positional: Vec<&String> = args.iter().filter(|a| !a.starts_with("--")).collect();
    let Some(path) = positional.first() else {
        eprintln!("usage: gguf_inventory <file.gguf> [GB/s] [--json] [--partial]");
        std::process::exit(2);
    };
    let bandwidth: f64 = positional
        .get(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(36.0);

    let (size, gguf) = read_gguf(path, partial);
    let inv = Inventory::build(&gguf).unwrap_or_else(|e| fail(&format!("{e}")));

    if json {
        println!("{}", inv.to_json());
        return;
    }
    print_report(path, size, bandwidth, &gguf, &inv);
}

/// Open and parse the header; `partial` skips the check that every tensor lies inside the file.
fn read_gguf(path: &str, partial: bool) -> (u64, Gguf) {
    let file = File::open(path).unwrap_or_else(|e| fail(&format!("cannot open {path}: {e}")));
    let size = file
        .metadata()
        .unwrap_or_else(|e| fail(&e.to_string()))
        .len();
    let limits = Limits {
        check_data_range: !partial,
        ..Limits::default()
    };
    if partial {
        eprintln!("warning: --partial skips the tensor range check; the file may be incomplete");
    }
    let gguf = Gguf::read_with_limits(BufReader::with_capacity(1 << 20, file), size, limits)
        .unwrap_or_else(|e| fail(&format!("{e}")));
    (size, gguf)
}

fn print_report(path: &str, size: u64, bandwidth: f64, gguf: &Gguf, inv: &Inventory) {
    println!("file            {path}");
    println!(
        "size            {:.3} GB on disk now, header ends at byte {}, alignment {}",
        size as f64 / 1e9,
        gguf.data_offset,
        gguf.alignment
    );
    println!("architecture    {}", inv.architecture);
    println!(
        "blocks {:?}, experts {:?}, experts used per token {:?}",
        inv.block_count, inv.expert_count, inv.expert_used_count
    );
    println!(
        "\n{:<10} {:>8} {:>14} {:>16}",
        "group", "tensors", "resident MB", "per token MB"
    );
    print_groups(gguf, inv);
    print_types_and_ceiling(inv, bandwidth);
}

fn print_groups(gguf: &Gguf, inv: &Inventory) {
    for group in Group::ALL {
        if let Some(g) = inv.groups.get(&group) {
            println!(
                "{:<10} {:>8} {:>14.1} {:>16.1}",
                group.name(),
                g.tensors,
                g.resident_bytes as f64 / 1e6,
                g.per_token_bytes / 1e6
            );
        }
    }
    println!(
        "{:<10} {:>8} {:>14.1} {:>16.1}",
        "total",
        gguf.tensors.len(),
        inv.resident_bytes as f64 / 1e6,
        inv.per_token_bytes / 1e6
    );
}

fn print_types_and_ceiling(inv: &Inventory, bandwidth: f64) {
    println!("\nresident bytes by tensor type:");
    for (t, b) in &inv.bytes_by_type {
        println!("  {:<8} {:>10.1} MB", t.name(), *b as f64 / 1e6);
    }
    println!(
        "\nstreaming every per-token byte at {bandwidth:.1} GB/s gives a decode ceiling of {:.1} tokens/s (a bound, \
            not a prediction)",
        inv.ceiling_tokens_per_second(bandwidth)
    );
    for note in &inv.notes {
        println!("note: {note}");
    }
}

fn fail(message: &str) -> ! {
    eprintln!("error: {message}");
    std::process::exit(1);
}
