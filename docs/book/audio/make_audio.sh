#!/bin/bash
# Generate the audiobook: 13 spoken chunks -> one mp3.
# Simple and non-destructive: no rm, no heredoc, fixed absolute paths.
EDGE=/home/yahya/.hermes/installs/15d969a29be1af88/environments/7c7750f1e3d5471e920a055130314e9b/venv/bin/edge-tts
FF=/home/yahya/.hermes/tools/ffmpeg-9.0.1-linux-x64/bin/ffmpeg
cd "/run/media/yahya/HARD DISK 4/GlassNet/docs/book/audio" || exit 1
: > list.txt
for f in chunk01.txt chunk02.txt chunk03.txt chunk04.txt chunk05.txt chunk06.txt chunk07.txt chunk08.txt chunk09.txt chunk10.txt chunk11.txt chunk12.txt chunk13.txt; do
  n="${f%.txt}"
  "$EDGE" --voice en-US-EricNeural --rate=-4% --file "$f" --write-media "$n.mp3" >> tts.log 2>&1
  if [ -s "$n.mp3" ]; then
    echo "$n $(stat -c%s "$n.mp3") bytes" >> tts.log
    echo "file '$n.mp3'" >> list.txt
  else
    echo "$n FAILED" >> tts.log
  fi
done
"$FF" -y -f concat -safe 0 -i list.txt -c copy THE-GLASSNET-BOOK-audio.mp3 >> tts.log 2>&1
echo "FINAL $(stat -c%s THE-GLASSNET-BOOK-audio.mp3 2>/dev/null || echo 0)" >> tts.log
echo ALLDONE >> tts.log
