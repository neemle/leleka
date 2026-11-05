#!/usr/bin/env bash
# Freeze the inputs of the 245k equivalence test (rnr5090): build the two-source capture dir (cap-both = all prompts with the port's recorded replies, then all
# prompts with the Original's own free replies), write MANIFEST.sha256 (data, the job scripts, test binary; absolute paths, checked by every port job with `cd / && sha256sum -c`)
# and make the data read-only. Run once, after the Original's free pass has written r_orig<k>.ids. No hard delete: nothing is removed.
set -euo pipefail
Q=/data/leleka-e2e/quality-245k
cd "$Q/inputs"
for k in 1 2 3 4 5; do [ -s data/r_orig$k.ids ] || { echo "missing data/r_orig$k.ids (run the Original's free pass first)"; exit 3; }; done
chmod -R u+w data 2>/dev/null || true
python3 -I "$Q/tools/q245_prep.py" mkcap data port,orig both
{ find "$Q/inputs/data" -type f | sort | xargs sha256sum; sha256sum "$Q"/tools/q245_port.sh "$Q"/tools/q245_orig.py "$Q"/tools/q245_orig_job.sh "$Q"/bin/*; sha256sum "$Q"/inputs/night5-source.sha256; } > MANIFEST.sha256.new
mv MANIFEST.sha256.new MANIFEST.sha256
chmod -R a-w data
echo "frozen: $(wc -l < MANIFEST.sha256) files in $Q/inputs/MANIFEST.sha256"
