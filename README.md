# Automated Video Dubbing System

Dubs a YouTube video (any spoken language) into English: downloads it,
transcribes and translates the speech, synthesizes English audio, and
remixes it onto the original video without touching the picture.

## Setup

```bash
# System dependency
sudo apt install ffmpeg      # or: brew install ffmpeg

# Python dependencies
pip install yt-dlp openai-whisper deep-translator edge-tts pydub
```

## Usage

```bash
python dub.py "https://www.youtube.com/watch?v=XXXXXXXX"

# Bigger/more accurate transcription model
python dub.py "<url>" --whisper-model medium

# Male voice, custom output filename
python dub.py "<url>" --voice en-US-GuyNeural --output my_dub.mp4

# Keep intermediate files (original audio, per-segment TTS clips) for debugging
python dub.py "<url>" --keep-temp
```

The script prints timestamped progress for every stage: download,
transcription, translation, synthesis, and remixing.

## How it works

| Stage | Tool | Notes |
|---|---|---|
| Download | `yt-dlp` | Grabs best available mp4 video + audio, merges to one file |
| Extract audio | `ffmpeg` | 16kHz mono WAV — the format Whisper expects |
| Transcribe | `openai-whisper` | Runs in the **source** language (not translate mode) so we keep segment-level timestamps and can control translation quality separately |
| Translate | `deep-translator` (Google Translate) | Free, no API key, translates each segment for meaning rather than word-for-word |
| Synthesize | `edge-tts` | Free, natural-sounding neural voices; each segment is time-stretched (`ffmpeg atempo`, capped 0.85x–1.6x) to roughly fit its original time slot |
| Remix | `ffmpeg` | `-c:v copy` re-uses the original video stream untouched; only the audio stream is replaced |

## Known limitations (honest notes, not hidden)

- **Voice matching**: `edge-tts` gives a natural, generic voice — it does
  **not** clone the original speaker's actual voice. Timing/pacing is
  matched per-segment (via time-stretching), which gets you "same energy"
  roughly, but true voice cloning would need a model like Coqui **XTTS-v2**
  (see enhancement below).
- **Sync accuracy**: alignment is done at the sentence/segment level, not
  word level, so lip-sync is approximate, not frame-perfect.
- **Translation quality**: Google Translate (via `deep-translator`) is used
  for simplicity and zero setup. For Indian-language sources specifically,
  swapping in **IndicTrans2** would likely improve fluency — see below.

## Suggested enhancements (if extending this)

1. **Voice cloning**: replace `edge-tts` with Coqui XTTS-v2, feeding it a
   short clip of the original speaker's voice, for true "same voice" dubbing.
2. **IndicTrans2**: for Hindi/other Indian-language sources, swap
   `translate_segments()` to call IndicTrans2 instead of Google Translate
   for more natural, domain-aware phrasing.
3. **Word-level alignment**: use Whisper's word-timestamps output to
   fine-tune sync instead of segment-level stretching.
4. **Multiple speakers**: diarize with `pyannote-audio` and assign a
   distinct TTS voice per speaker.
