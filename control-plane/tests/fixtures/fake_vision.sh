#!/bin/sh
# A stand-in for strata-vision (tools/vision/strata_vision.cpp): the same line protocol, no model.
# It is started with the real argument list and nothing else, so a test needs no wrapper script written at run time:
# a script written and executed by a multithreaded test process fails now and then with "Text file busy", because a
# fork in another thread inherits the still open write descriptor. The log directory is the directory of the --mmproj
# path and the mode (ok, err, die or badready) is the file name of the --model path without its .gguf suffix.
# usage: fake_vision.sh --mmproj LOGDIR/mmproj.gguf --model LOGDIR/MODE.gguf [more strata-vision arguments...]
dir=$(dirname "$2")
mode=$(basename "$4" .gguf)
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
