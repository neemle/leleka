#!/usr/bin/env bash
# Offline assembly acceptance only; no installed driver, GPU, or PTX execution.
set -euo pipefail
[[ $# == 0 ]] || { echo 'Usage: scripts/test-cuda-fixed-ptx.sh' >&2; exit 2; }
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
image='ubuntu@sha256:f610ab94648195aa356059f5b41d6085c9d4d903c072430cdd1af7bdb646106b'
work="$(mktemp -d "${TMPDIR:-/tmp}/leleka-fixed-ptx.XXXXXX")"
container=''
cleanup() {
  local result=$? failed=0
  set +e
  if [[ -n "$container" ]]; then docker rm -f "$container" >/dev/null || failed=1; fi
  rm -rf "$work" || failed=1
  if [[ "$failed" == 1 ]]; then echo 'PTX owned cleanup failed' >&2; result=1; else echo 'PTX owned container/files removed; shared base retained'; fi
  exit "$result"
}
trap cleanup EXIT
python3 - "$repo_root" "$work" <<'PY'
import hashlib, json, pathlib, sys, tarfile, urllib.request
root, work = map(pathlib.Path, sys.argv[1:])
lock = json.loads((root/'deploy/cuda-toolkit.lock.json').read_text())
component = next(row for row in lock['components'] if row['component'] == 'cuda_nvcc')
expected = '48e35be3cfbf4b4fbc16828eaec8a7048ee789403049dc409f7b643d6259cf7a'
assert component['version']=='13.0.88' and component['sha256']==expected
assert component['relative_path']=='cuda_nvcc/linux-x86_64/cuda_nvcc-linux-x86_64-13.0.88-archive.tar.xz'
assert int(component['size'])==26657716
url='https://developer.download.nvidia.com/compute/cuda/redist/'+component['relative_path']
with urllib.request.urlopen(url, timeout=60) as response:
    data=response.read(26657717)
assert len(data)==26657716 and hashlib.sha256(data).hexdigest()==expected
archive=work/'nvcc.tar.xz'; archive.write_bytes(data)
with tarfile.open(archive, 'r:xz') as source:
    member=source.getmember('cuda_nvcc-linux-x86_64-13.0.88-archive/bin/ptxas')
    assert member.isfile() and member.size < 100_000_000
    binary=source.extractfile(member).read()
assert binary[:4]==b'\x7fELF'
(work/'ptxas').write_bytes(binary); (work/'ptxas').chmod(0o755)
ptx=(root/'crates/cuda-driver/src/vector_add.ptx').read_bytes()
assert 0<len(ptx)<=16384 and b'\0' not in ptx
(work/'vector_add.ptx').write_bytes(ptx)
print('Official archive URL:',url)
print('Official archive bytes/SHA256:',len(data),expected)
print('Extracted ptxas SHA256:',hashlib.sha256(binary).hexdigest())
print('PTX file SHA256:',hashlib.sha256(ptx).hexdigest())
print('Embedded PTX including final NUL SHA256:',hashlib.sha256(ptx+b'\0').hexdigest())
PY
docker pull --platform linux/amd64 "$image" >/dev/null
docker image inspect "$image" --format 'Pinned assembly CPU base {{.Id}} architecture={{.Architecture}}'
container="$(docker create --platform linux/amd64 --runtime runc --user 65532:65532 \
  --cap-drop ALL --security-opt no-new-privileges --network none --read-only \
  --memory 768m --cpus 2 --pids-limit 64 --tmpfs /tmp:rw,nosuid,exec,size=128m \
  "$image" sleep 900)"
configuration="$(docker inspect "$container" --format '{{.HostConfig.NetworkMode}}|{{.HostConfig.Runtime}}|{{.HostConfig.Privileged}}|{{.Config.User}}|{{len .HostConfig.Devices}}|{{len .HostConfig.DeviceRequests}}|{{len .HostConfig.Binds}}|{{.HostConfig.CapDrop}}|{{.HostConfig.SecurityOpt}}')"
[[ "$configuration" == 'none|runc|false|65532:65532|0|0|0|[ALL]|[no-new-privileges]' ]]
echo "PTX assembly container $container: $configuration"
docker start "$container" >/dev/null
# Docker cp writes the container rootfs rather than this running tmpfs on some
# daemon versions. Stream only the two verified files into the owned tmpfs.
docker exec -i "$container" sh -c 'cat > /tmp/ptxas && chmod 0755 /tmp/ptxas' < "$work/ptxas"
docker exec -i "$container" sh -c 'cat > /tmp/vector_add.ptx' < "$work/vector_add.ptx"
docker exec "$container" bash -euc '
  for device in /dev/nvidia* /dev/dri/*; do [[ ! -e "$device" ]] || exit 1; done
  [[ "$(awk '\''/^Cap(Eff|Prm|Bnd):/{print $2}'\'' /proc/self/status)" == $'\''0000000000000000\n0000000000000000\n0000000000000000'\'' ]]
  if ldconfig -p 2>/dev/null | grep -q "libcuda\.so"; then exit 1; fi
  uname -sm
  /tmp/ptxas --version
  echo "argv: /tmp/ptxas -arch=sm_120 /tmp/vector_add.ptx -o /tmp/vector_add.cubin"
  /tmp/ptxas -arch=sm_120 /tmp/vector_add.ptx -o /tmp/vector_add.cubin
  sha256sum /tmp/ptxas /tmp/vector_add.ptx /tmp/vector_add.cubin
  test -s /tmp/vector_add.cubin
  echo "Pinned PTX assembler acceptance: PASS (no GPU execution)"
'
