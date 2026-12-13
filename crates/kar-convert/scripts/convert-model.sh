#!/usr/bin/env bash
# Converts the routed experts of a Hugging Face model repository into the KAR arm files, one shard at a time, inside a
# RAM directory: download (size and SHA-256 as the repository lists them), convert under the GPU lock, remove the shard.
# Rerunning continues where it stopped. It writes only under <work dir> and removes only shards it downloaded there.
#
#   convert-model.sh <converter> <work dir> <repo> <revision> <arms: ref,tr1,tr2> <gpu lock file> [<layers: 19,20>]
#
# KAR_KEEP_FREE_BYTES: the room left for others (default 8 GB). KAR_QUOTA_PERCENT: the share of the file system this
# user may fill (default 100). df does not see a user quota; systemd gives /dev/shm one of 80 percent.
set -euo pipefail

converter=$1 work=$2 repo=$3 revision=$4 arms=$5 lock=$6 layers=${7:-}
agent=leleka-fetch
keep_free=${KAR_KEEP_FREE_BYTES:-8000000000}
quota_percent=${KAR_QUOTA_PERCENT:-100}
meta=$work/meta shards=$work/shards out=$work/out
mkdir -p "$meta" "$shards" "$out"

fetch_file() { # <url> <path>
    [ -f "$2" ] && return 0
    curl -sS -f -L --retry 3 -A "$agent" -o "$2.part" "$1"
    mv -- "$2.part" "$2"
}

fetch_file "https://huggingface.co/api/models/$repo/tree/$revision" "$meta/tree.json"
fetch_file "https://huggingface.co/$repo/resolve/$revision/model.safetensors.index.json" \
    "$meta/model.safetensors.index.json"
plan=$("$converter" plan "$meta/model.safetensors.index.json" "$meta/tree.json" ${layers:+"$layers"})
sizes=() sums=() names=()
while read -r size sum name; do
    sizes+=("$size") sums+=("$sum") names+=("$name")
done <<<"$plan"
done_mark=$meta/done-$arms${layers:+-$layers}

# The bytes this user may still write.
free_bytes() {
    local size used
    read -r size used < <(df -B1 --output=size,used "$work" | tail -n 1)
    echo $((size / 100 * quota_percent - used))
}

# Waits until <bytes> fit beside the space others keep; gives up after an hour.
wait_for_room() { # <bytes> <for what>
    local minutes free
    for ((minutes = 0; minutes <= 60; minutes++)); do
        free=$(free_bytes)
        if ((free - $1 >= keep_free)); then
            return 0
        fi
        echo "$(date +%T) $free bytes free, waiting for room for $2" >&2
        sleep 60
    done
    echo "stop: no room for $2" >&2
    return 1
}

# Downloads shard <i> unless it is there; a shard appears under its name only after both checks.
fetch() {
    local i=$1
    local name=${names[i]} path=$shards/${names[i]}
    [ -f "$path" ] && return 0
    grep -qxF "$name" "$done_mark" 2>/dev/null && return 0
    wait_for_room "$((sizes[i] * 2))" "$name"
    curl -sS -f -L --retry 3 -A "$agent" -o "$path.part" "https://huggingface.co/$repo/resolve/$revision/$name"
    [ "$(stat -c %s "$path.part")" = "${sizes[i]}" ] || { echo "$name: wrong size" >&2; return 1; }
    echo "${sums[i]}  $path.part" | sha256sum --check --quiet
    mv -- "$path.part" "$path"
    echo "$(date +%T) fetched $name"
}

convert() { # <i>
    local name=${names[$1]}
    exec 9>>"$lock"
    flock 9
    while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do
        echo "$(date +%T) the GPU has another user; waiting" >&2
        flock -u 9
        sleep 60
        flock 9
    done
    nice -n 5 "$converter" convert "$shards/$name" "$out" "$arms" ${layers:+"$layers"}
    flock -u 9
}

pid=
total=${#names[@]}
echo "$(date +%T) $total shards, arms $arms"
for ((i = 0; i < total; i++)); do
    if [ -n "$pid" ]; then
        wait "$pid"
        pid=
    fi
    grep -qxF "${names[i]}" "$done_mark" 2>/dev/null && continue
    fetch "$i"
    if ((i + 1 < total)); then
        fetch "$((i + 1))" &
        pid=$!
    fi
    convert "$i"
    echo "${names[i]}" >>"$done_mark"
    rm -- "$shards/${names[i]}"
    echo "$(date +%T) converted ${names[i]} ($((i + 1)) of $total)"
done
echo "$(date +%T) all done"
