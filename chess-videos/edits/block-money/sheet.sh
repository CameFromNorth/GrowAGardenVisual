V=../../build/edits/block-money/venv/bin/python; T=/tmp/claude-0/s/831845427474/scratchpad/money; export OPENCV_IO_ENABLE_OPENEXR=1
for k in $1; do nice -n 19 $V stage.py $k $T/s_$k.exr ${2:-.3} ${3:-12} 2>&1 | grep -E "built|rendered|Error|error|line" ; nice -n 19 $V comp0.py $T/s_$k.exr $k $T/s_$k.png; done
