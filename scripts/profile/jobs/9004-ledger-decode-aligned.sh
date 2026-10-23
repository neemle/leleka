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
