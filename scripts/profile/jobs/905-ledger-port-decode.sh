# claude/ledger: CUPTI timeline of the decode rounds of the PORT: 6-prompt corpus x 2 passes x 128 tokens, spec 4 + suffix 3, min_p 0.5, 2048 slots/layer, static residency.
# Window of 10 s after the 2nd finished request (the first prompt, twice), i.e. over the 2nd prompt's two requests.
source ~/work/ledger/ledger-common.sh
mem_ok 60 || { echo "abort: MemAvailable < 60 GiB"; exit 3; }
header
port_corpus port-corpus 2 10
date -u +%FT%TZ
