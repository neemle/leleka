# claude/ledger: the port's decode windows aligned with the Original's (jobs 906/9062 trace requests 3-6 = corpus prompts 2 and 3, each twice):
# the port's smoke prints one "DBG profile request" per request (5 smoke requests + corpus 0 pass 0/1 = 7), so the window starts after the 7th and covers
# corpus 1 pass 0/1, corpus 2. Standard profile and the corpus-own profile (high hit rate).
source ~/work/ledger/ledger-common.sh
mem_ok 60 || { echo "abort: MemAvailable < 60 GiB"; exit 3; }
header
CP=$LD/corpus-profile.bin
port_corpus port-corpus-b 7 10
[ -e $CP ] && port_corpus port-corpus-hit-b 7 10 LELEKA_ORIGINAL_SERVE_EXPERT_PROFILE=$CP
date -u +%FT%TZ
# the port with the Original's draft vocabulary: LELEKA_ORIGINAL_SERVE_RT_DIR = the MTP pack (dense.bin, experts.bin, draft_vocab.bin). Without it the smokes
# bind no draft_vocab subset and the MTP head is the full 248,320-row Q6_K head (309 us per chain step) instead of the Original's 106,299-row head (133 us).
port_corpus port-corpus-rt 7 10 LELEKA_ORIGINAL_SERVE_RT_DIR=$A/data/mtp-rt
[ -e $CP ] && port_corpus port-corpus-hit-rt 7 10 LELEKA_ORIGINAL_SERVE_EXPERT_PROFILE=$CP LELEKA_ORIGINAL_SERVE_RT_DIR=$A/data/mtp-rt
date -u +%FT%TZ
