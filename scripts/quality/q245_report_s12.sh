#!/usr/bin/env bash
# Regenerates the S1/S2 tables of docs/quality-gate.md section 13 from the run directories under /data/leleka-e2e/quality-245k/runs (offline, CPU only).
# usage: q245_report_s12.sh [OUT_DIR]   (default analysis/)
set -uo pipefail
Q=/data/leleka-e2e/quality-245k
O=${1:-$Q/analysis}; mkdir -p "$O"; cd "$Q"
ARGS="--data inputs/data --orig oa=runs/orig-oa --orig ob=runs/orig-ob --orig oc=runs/orig-oc --orig olg=runs/orig-olg --orig olk=runs/orig-olk --orig olk2=runs/orig-olk2 \
 --port pa=runs/pa/port.full:both:ship,shipb,tailoff --port pb=runs/pb/port.full:both:cold8192,cold2048 --port pc=runs/pc/port.full:both:ship --port pd=runs/pd/port.full:both:ship --port pe=runs/pe/port.full:both:ship"
ENV="--envelope oa:ob,oa:oa.pcie_frac=0,oa:oc,ob:oc"
J="oa:pa.ship,oa:pa.shipb,oa:pa.tailoff,oa:pb.cold8192,oa:pb.cold2048,oa:pc.ship,oa:pd.ship,oa:pe.ship,olk:pa.ship,olk:pa.shipb,olk:pa.tailoff,olk:pb.cold8192,olk:pb.cold2048,olk:pc.ship,olk:pd.ship,olk:pe.ship,oa:olk,oa:olg,olg:olk,pa.ship:pa.shipb,pa.ship:pa.tailoff,pa.ship:pb.cold8192,pb.cold8192:pb.cold2048,pa.ship:pc.ship,pa.ship:pd.ship,pa.ship:pe.ship"
python3 -I tools/q245_analyze.py $ARGS $ENV --judge $J --pair olk:olk2 --per-request --json "$O/s12.json" > "$O/s12-all.txt" 2>&1
for src in port orig; do python3 -I tools/q245_analyze.py $ARGS $ENV --judge $J --sources $src > "$O/s12-src-$src.txt" 2>&1; done
grep -E "^JUDGE|^TOLERANCE|^  \{" "$O/s12-all.txt" | cut -c1-260
