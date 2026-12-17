# Fixed program; all positional arguments are constrained by the Rust client.
set -eu
umask 077
fail() { printf 'error:%s\n' "$1"; exit 1; }
leleka_action=$1
leleka_slot=$2
leleka_os=$3
leleka_arch=$4
leleka_binary_hash=$5
leleka_profile_hash=$6
leleka_release=$7
leleka_binary_size=$8
leleka_profile_size=$9
[ "$(uname -s)" = "$leleka_os" ] || fail target_os
[ "$(uname -m)" = "$leleka_arch" ] || fail target_arch
leleka_uid=$(id -u)
private_dir() {
    [ ! -L "$1" ] || fail directory_symlink
    if [ ! -e "$1" ]; then mkdir "$1" || fail directory_create; fi
    [ -d "$1" ] || fail directory_type
    if [ "$leleka_os" = Darwin ]; then
        leleka_stat=$(stat -f '%u:%Lp' "$1")
    else
        leleka_stat=$(stat -c '%u:%a' "$1")
    fi
    [ "$leleka_stat" = "$leleka_uid:700" ] || fail directory_permissions
}
digest() {
    if [ "$leleka_os" = Darwin ]; then shasum -a 256 "$1" | awk '{print $1}';
    else sha256sum "$1" | awk '{print $1}'; fi
}
verify() {
    private_dir "$1"
    [ -f "$1/leleka-desktop" ] && [ ! -L "$1/leleka-desktop" ] || fail runtime_type
    [ -f "$1/worker.json" ] && [ ! -L "$1/worker.json" ] || fail profile_type
    [ "$(digest "$1/leleka-desktop")" = "$leleka_binary_hash" ] || fail runtime_digest
    [ "$(digest "$1/worker.json")" = "$leleka_profile_hash" ] || fail profile_digest
    "$1/leleka-desktop" validate-worker "$1/worker.json" </dev/null >/dev/null 2>&1 || fail profile_validation
}
private_dir "$HOME/.leleka-api"
private_dir "$HOME/.leleka-api/installations"
leleka_root="$HOME/.leleka-api/installations/$leleka_slot"
private_dir "$leleka_root"
private_dir "$leleka_root/releases"
mkdir "$leleka_root/.lock" 2>/dev/null || fail slot_locked
leleka_stage=
leleka_marker_owned=
cleanup() {
    if [ -n "$leleka_stage" ]; then rm -rf "$leleka_stage"; fi
    if [ -n "$leleka_marker_owned" ]; then rm -f "$leleka_root/.current-next"; fi
    rmdir "$leleka_root/.lock"
}
trap cleanup EXIT
trap 'exit 1' HUP INT TERM
[ ! -L "$leleka_root/current" ] || fail marker_symlink
[ ! -e "$leleka_root/current" ] || [ -f "$leleka_root/current" ] || fail marker_type
[ ! -e "$leleka_root/.current-next" ] && [ ! -L "$leleka_root/.current-next" ] || fail stale_marker
leleka_dest="$leleka_root/releases/$leleka_release"
leleka_result=activated
if [ "$leleka_action" = install ]; then
    leleka_free=$(df -Pk "$leleka_root" | awk 'END {print $4}')
    case "$leleka_free" in ''|*[!0-9]*) fail disk_probe;; esac
    leleka_needed=$(( (2 * (leleka_binary_size + leleka_profile_size) + 1023) / 1024 + 1024 ))
    [ "$leleka_free" -ge "$leleka_needed" ] || fail disk_capacity
    leleka_stage=$(mktemp -d "$leleka_root/.stage.XXXXXXXX")
    # BSD head can read ahead on a pipe. Spool one bounded frame, then split
    # regular files so no profile bytes are lost between reader processes.
    leleka_total=$((leleka_binary_size + leleka_profile_size))
    head -c "$leleka_total" > "$leleka_stage/payload"
    [ "$(wc -c < "$leleka_stage/payload" | tr -d ' ')" = "$leleka_total" ] || fail upload_size
    head -c "$leleka_binary_size" "$leleka_stage/payload" > "$leleka_stage/leleka-desktop"
    tail -c "$leleka_profile_size" "$leleka_stage/payload" > "$leleka_stage/worker.json"
    rm "$leleka_stage/payload"
    [ "$(wc -c < "$leleka_stage/leleka-desktop" | tr -d ' ')" = "$leleka_binary_size" ] || fail runtime_size
    [ "$(wc -c < "$leleka_stage/worker.json" | tr -d ' ')" = "$leleka_profile_size" ] || fail profile_size
    chmod 700 "$leleka_stage/leleka-desktop"
    verify "$leleka_stage"
    if [ -e "$leleka_dest" ] || [ -L "$leleka_dest" ]; then
        verify "$leleka_dest"
        leleka_result=reused
    else
        mv "$leleka_stage" "$leleka_dest"
        leleka_stage=
        leleka_result=installed
    fi
else
    [ -d "$leleka_dest" ] || fail release_missing
    verify "$leleka_dest"
fi
# No process operation: this only selects a release for a future managed launch.
leleka_marker_owned=yes
printf '%s\n' "$leleka_release" > "$leleka_root/.current-next"
mv -f "$leleka_root/.current-next" "$leleka_root/current"
printf 'ok:%s\n' "$leleka_result"
