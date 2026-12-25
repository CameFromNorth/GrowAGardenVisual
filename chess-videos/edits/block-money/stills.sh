export OPENCV_IO_ENABLE_OPENEXR=1; V="nice -n 19 ../../build/edits/block-money/venv/bin/python"
$V film.py big shots=C scale=1 spp=32 frames=130
$V film.py big shots=M1 scale=1 plate=28 only=base,after39
$V film.py big shots=M5 scale=1 plate=28 only=base
$V film.py big shots=X scale=1 spp=28 frames=580
