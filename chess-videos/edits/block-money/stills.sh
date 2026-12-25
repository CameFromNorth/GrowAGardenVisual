export OPENCV_IO_ENABLE_OPENEXR=1; V="nice -n 19 ../../build/edits/block-money/venv/bin/python"
$V film.py big shots=X scale=1 spp=14 frames=580
$V film.py big shots=M5 scale=1 plate=12 only=land,base
$V film.py big shots=M1 scale=1 plate=12 only=land,base,after39
echo finished
