#!/usr/bin/env bash
# Generates the six holder-queue jobs (905..910-roofline-*.sh) in the directory given as $1.
#   make_jobs.sh ~/work/gpu-runs/holder2/jobs
# Each job is model-free (no model process, no KAR memfd use) but runs inside the holder so the GPU is not shared.
set -euo pipefail
dir="${1:?jobs dir}"
gen() {  # number name suite
  cat > "$dir/$1-roofline-$2.sh" <<EOF
# claude/schedule: model-free roofline microbenchmark "$3" (tools/microbench), not a model process. 
set -uo pipefail
cd \$HOME/work/roofline-bin
G=/home/para/work/leleka/models/leleka-gates/assets/model/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
nvidia-smi --query-gpu=timestamp,pstate,pcie.link.gen.current,pcie.link.width.current,clocks.sm,clocks.mem,power.draw,temperature.gpu --format=csv,noheader -lms 1000 > /tmp/roofline-$2.smi &
S=\$!
bash ./run_all.sh \$HOME/work/roofline-bin "\$G" $3
kill \$S 2>/dev/null
echo "--- nvidia-smi samples during the suite (1 s): time, pstate, pcie gen, width, sm MHz, mem MHz, W, C"
awk 'NR%2==1' /tmp/roofline-$2.smi | head -60
echo "max sm clock seen: \$(awk -F, '{gsub(/ MHz/,"",\$5); if (\$5+0>m) m=\$5+0} END{print m}' /tmp/roofline-$2.smi) MHz; min pcie gen seen: \$(awk -F, '{print \$3+0}' /tmp/roofline-$2.smi | sort -n | head -1)"
rm -f /tmp/roofline-$2.smi
EOF
}
gen 905 lat lat
gen 906 gpu gpu
gen 907 h2d h2d
gen 908 dram dram
gen 909 mix mix
# 910 runs the model-switch probe (STRA-502 S0) directly: it is not a suite of run_all.sh, and it needs the service stopped.
cat > "$dir/910-roofline-switch.sh" <<EOF
# claude/schedule: model-free switch probe (tools/microbench/mb_switch_probe), not a model process.
set -uo pipefail
cd \$HOME/work/roofline-bin
./mb_switch_probe
EOF
ls -la "$dir"/9*-roofline-*.sh
