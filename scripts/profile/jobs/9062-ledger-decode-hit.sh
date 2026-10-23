# claude/ledger: decode ledger in the regime of real agent sessions (high tier hit rate): a STATIC tier (2048 slots/layer) ranked by the corpus's OWN routing.
# 1) the Original serves the 6-prompt corpus once with --dump-routing (untraced); 2) tools/make_profile.py --no-base turns the trace into a profile;
# 3) port (traced window) and Original (traced window) run the corpus again with that profile, static (adapt 0).
source ~/work/ledger/ledger-common.sh
mem_ok 60 || { echo "abort: MemAvailable < 60 GiB"; exit 3; }
header
RT=$LD/corpus.routing; CP=$LD/corpus-profile.bin; rm -f $RT $CP
R=$G/round-profile/original-requests.txt
OF="--prefill 2048 --max-context 4096 --spec 4 --suffix-draft 3 --spec-min-p 0.5 --expert-cache 2048 --expert-cache-per-layer --pcie-frac 0.55 --adapt-every 0"
orig_serve orig-routing-dump 0 0 "$OF --expert-profile $PROFILE --dump-routing $RT" $R
ls -la $RT
python3 $G/round-profile/make_profile.py $RT --no-base --out $CP 2>&1 | tail -3
ls -la $CP || { echo "no profile"; exit 4; }
port_corpus port-corpus-hit 2 10 LELEKA_ORIGINAL_SERVE_EXPERT_PROFILE=$CP
orig_serve orig-corpus-hit 3 10 "$OF --expert-profile $CP" $R
date -u +%FT%TZ
