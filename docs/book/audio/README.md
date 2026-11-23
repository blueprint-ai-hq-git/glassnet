# Audiobook build notes

## The working output
`/home/yahya/GlassNet-BOOK-audio.mp3` - **31 minutes**, 22,398,956 bytes, built with **piper**.

## What does NOT work here
`edge-tts` fails on this machine with a websocket connection error:

```
edge_tts/communicate.py, in session.ws_connect
```

It needs an outbound websocket, which is unavailable/blocked, so every request wrote a **0-byte mp3**. The `chunk*.mp3` files in this folder are those empty results - ignore them. `tts.log` records the failure.

**Do not retry edge-tts.** Use Hermes TTS (provider `piper`, voice `en_US-lessac-medium`), which runs locally and needs no network.

## How the audiobook was made
Six narrated parts were written by hand (not a mechanical read of the markdown - tables and code blocks do not speak well), generated with piper, then concatenated:

```
ffmpeg -i part1.ogg ... -filter_complex "[0:a][1:a][2:a][3:a][4:a][5:a]concat=n=6:v=0:a=1[out]" -map "[out]" -b:a 96k out.mp3
```

Build script: `/home/yahya/glassnet_book_audio.sh`
Narration sources: `chunk01.txt` .. `chunk13.txt` were the edge-tts script; the piper narration is the condensed spoken version of `docs/book/THE-GLASSNET-BOOK.md`.

## Length reality
The full book is ~9,934 words, which is about **66 minutes** read aloud at 150 words per minute. The delivered narration is a **31-minute condensed walkthrough** of the same argument. A full word-for-word read would need roughly 12 piper calls and a second concat pass.
