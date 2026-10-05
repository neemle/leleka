# Fixed program; all positional arguments are constrained by the Rust client.
set -eu
umask 077
fail() { printf 'error:%s\n' "$1"; exit 1; }
strata_action=$1
strata_slot=$2
strata_os=$3
strata_arch=$4
strata_binary_hash=$5
strata_profile_hash=$6
strata_release=$7
strata_binary_size=$8
strata_profile_size=$9
[ "$(uname -s)" = "$strata_os" ] || fail target_os
[ "$(uname -m)" = "$strata_arch" ] || fail target_arch
strata_uid=$(id -u)
private_dir() {
    [ ! -L "$1" ] || fail directory_symlink
    if [ ! -e "$1" ]; then mkdir "$1" || fail directory_create; fi
    [ -d "$1" ] || fail directory_type
    if [ "$strata_os" = Darwin ]; then
        strata_stat=$(stat -f '%u:%Lp' "$1")
    else
        strata_stat=$(stat -c '%u:%a' "$1")
    fi
    [ "$strata_stat" = "$strata_uid:700" ] || fail directory_permissions
}
digest() {
    if [ "$strata_os" = Darwin ]; then shasum -a 256 "$1" | awk '{print $1}';
    else sha256sum "$1" | awk '{print $1}'; fi
}
verify() {
    private_dir "$1"
    [ -f "$1/strata-desktop" ] && [ ! -L "$1/strata-desktop" ] || fail runtime_type
    [ -f "$1/worker.json" ] && [ ! -L "$1/worker.json" ] || fail profile_type
    [ "$(digest "$1/strata-desktop")" = "$strata_binary_hash" ] || fail runtime_digest
    [ "$(digest "$1/worker.json")" = "$strata_profile_hash" ] || fail profile_digest
    "$1/strata-desktop" validate-worker "$1/worker.json" </dev/null >/dev/null 2>&1 || fail profile_validation
}
private_dir "$HOME/.strata-next"
private_dir "$HOME/.strata-next/installations"
strata_root="$HOME/.strata-next/installations/$strata_slot"
private_dir "$strata_root"
private_dir "$strata_root/releases"
mkdir "$strata_root/.lock" 2>/dev/null || fail slot_locked
strata_stage=
strata_marker_owned=
cleanup() {
    if [ -n "$strata_stage" ]; then rm -rf "$strata_stage"; fi
    if [ -n "$strata_marker_owned" ]; then rm -f "$strata_root/.current-next"; fi
    rmdir "$strata_root/.lock"
}
trap cleanup EXIT
trap 'exit 1' HUP INT TERM
[ ! -L "$strata_root/current" ] || fail marker_symlink
[ ! -e "$strata_root/current" ] || [ -f "$strata_root/current" ] || fail marker_type
[ ! -e "$strata_root/.current-next" ] && [ ! -L "$strata_root/.current-next" ] || fail stale_marker
strata_dest="$strata_root/releases/$strata_release"
strata_result=activated
if [ "$strata_action" = install ]; then
    strata_free=$(df -Pk "$strata_root" | awk 'END {print $4}')
    case "$strata_free" in ''|*[!0-9]*) fail disk_probe;; esac
    strata_needed=$(( (2 * (strata_binary_size + strata_profile_size) + 1023) / 1024 + 1024 ))
    [ "$strata_free" -ge "$strata_needed" ] || fail disk_capacity
    strata_stage=$(mktemp -d "$strata_root/.stage.XXXXXXXX")
    # BSD head can read ahead on a pipe. Spool one bounded frame, then split
    # regular files so no profile bytes are lost between reader processes.
    strata_total=$((strata_binary_size + strata_profile_size))
    head -c "$strata_total" > "$strata_stage/payload"
    [ "$(wc -c < "$strata_stage/payload" | tr -d ' ')" = "$strata_total" ] || fail upload_size
    head -c "$strata_binary_size" "$strata_stage/payload" > "$strata_stage/strata-desktop"
    tail -c "$strata_profile_size" "$strata_stage/payload" > "$strata_stage/worker.json"
    rm "$strata_stage/payload"
    [ "$(wc -c < "$strata_stage/strata-desktop" | tr -d ' ')" = "$strata_binary_size" ] || fail runtime_size
    [ "$(wc -c < "$strata_stage/worker.json" | tr -d ' ')" = "$strata_profile_size" ] || fail profile_size
    chmod 700 "$strata_stage/strata-desktop"
    verify "$strata_stage"
    if [ -e "$strata_dest" ] || [ -L "$strata_dest" ]; then
        verify "$strata_dest"
        strata_result=reused
    else
        mv "$strata_stage" "$strata_dest"
        strata_stage=
        strata_result=installed
    fi
else
    [ -d "$strata_dest" ] || fail release_missing
    verify "$strata_dest"
fi
# No process operation: this only selects a release for a future managed launch.
strata_marker_owned=yes
printf '%s\n' "$strata_release" > "$strata_root/.current-next"
mv -f "$strata_root/.current-next" "$strata_root/current"
printf 'ok:%s\n' "$strata_result"
