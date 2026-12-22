#!/bin/sh
# cek.sh "s1 s2 ..."  -> out/kare/sN/####.png (var olan kareleri atlar)
cd "$(dirname "$0")"; PY=${PY:-python3}
for s in $1; do for d in 1 2 3; do $PY sahneler.py $s 67 8 out/kare hepsi </dev/null >> out/cek_$s.log 2>&1 && break; done; done
