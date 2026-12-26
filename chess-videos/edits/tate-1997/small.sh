# joined parts -> one compact master: small.sh <concat list> <out>
ffmpeg -v error -y -f concat -i "$1" -an -c:v libx264 -threads 2 -preset medium -b:v 10.6M -maxrate 13M -bufsize 30M -g 150 -pix_fmt yuv420p -colorspace bt709 -color_primaries bt709 -color_trc bt709 -movflags +faststart "$2"
