#!/bin/sh
# A stand-in for strata-vision (tools/vision/strata_vision.cpp): the same line protocol, no model.
# usage: fake_vision.sh MODE LOGDIR [strata-vision arguments...]
mode="$1"; dir="$2"; shift 2
printf '%s\n' "$*" >> "$dir/starts.log"
case "$mode" in
  badready) printf 'NOPE\n'; exit 1 ;;
esac
printf 'READY 4\n'
while IFS= read -r line; do
  case "$line" in
    QUIT) exit 0 ;;
    'ENC '*)
      rest="${line#ENC }"
      out="${rest##* }"
      img="${rest% *}"
      tag=$(tail -c 1 "$img" | od -An -tu1 | tr -d ' ')
      printf '%s tag=%s\n' "$line" "$tag" >> "$dir/enc.log"
      case "$mode" in
        die) exit 0 ;;
        err) printf 'ERR cannot read the image\n'; continue ;;
      esac
      {
        printf 'SVE1\006\000\000\000\003\000\000\000\002\000\000\000\004\000\000\000'
        printf "\\$(printf %03o "$tag")\\000\\000\\000"
        i=1
        while [ "$i" -lt 24 ]; do printf '\000\000\000\000'; i=$((i+1)); done
      } > "$out"
      printf 'OK 6 3 2 1\n'
      ;;
    *) printf 'ERR expected: ENC <image> <output>\n' ;;
  esac
done
