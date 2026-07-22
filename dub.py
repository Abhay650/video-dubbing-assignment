#!/usr/bin/env python3
"""
Automated Video Dubbing System
--------------------------------
Takes a YouTube URL (any spoken language), downloads the video,
transcribes + translates the speech to English, synthesizes natural
English speech, and remixes it back onto the original video.

Pipeline:
    1. Download video            -> yt-dlp
    2. Extract audio             -> ffmpeg
    3. Transcribe (orig lang)    -> openai-whisper
    4. Translate segments -> EN  -> deep-translator (Google Translate)
    5. Synthesize EN speech      -> edge-tts (+ ffmpeg atempo for timing)
    6. Remix audio into video    -> ffmpeg (video stream copied, not re-encoded)

Usage:
    python dub.py "https://www.youtube.com/watch?v=XXXXXXXX"
    python dub.py "<url>" --whisper-model small --voice en-US-GuyNeural
    python dub.py "<url>" --keep-temp

Requirements (pip):
    yt-dlp openai-whisper deep-translator edge-tts pydub

System requirement:
    ffmpeg must be installed and on PATH.
"""

import argparse
import asyncio
import os
import shutil
import subprocess
import sys
import tempfile
import time

# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def log(msg: str) -> None:
    """Timestamped progress print so long steps don't look frozen."""
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd: list, **kwargs) -> subprocess.CompletedProcess:
    """Run a subprocess command, raising with useful output on failure."""
    result = subprocess.run(cmd, capture_output=True, text=True, **kwargs)
    if result.returncode != 0:
        raise RuntimeError(
            f"Command failed: {' '.join(cmd)}\n--- stdout ---\n{result.stdout}"
            f"\n--- stderr ---\n{result.stderr}"
        )
    return result


def check_dependencies() -> None:
    missing = []
    if shutil.which("ffmpeg") is None:
        missing.append("ffmpeg (install via apt/brew, not pip)")
    for module in ["yt_dlp", "whisper", "deep_translator", "edge_tts", "pydub"]:
        try:
            __import__(module)
        except ImportError:
            missing.append(module.replace("_", "-"))
    if missing:
        log("Missing dependencies:")
        for m in missing:
            log(f"  - {m}")
        log("Install python deps with:")
        log("  pip install yt-dlp openai-whisper deep-translator edge-tts pydub")
        sys.exit(1)


# ---------------------------------------------------------------------------
# Step 1: Download
# ---------------------------------------------------------------------------

def download_video(url: str, workdir: str) -> str:
    import yt_dlp

    log(f"Downloading video: {url}")
    out_template = os.path.join(workdir, "source.%(ext)s")
    ydl_opts = {
        "format": "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
        "outtmpl": out_template,
        "merge_output_format": "mp4",
        "quiet": True,
        "no_warnings": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])

    # Find whatever file yt-dlp actually produced
    for f in os.listdir(workdir):
        if f.startswith("source."):
            path = os.path.join(workdir, f)
            log(f"Downloaded: {path}")
            return path
    raise RuntimeError("Download finished but no output file was found.")


# ---------------------------------------------------------------------------
# Step 2: Extract audio
# ---------------------------------------------------------------------------

def extract_audio(video_path: str, workdir: str) -> str:
    log("Extracting audio track for transcription...")
    audio_path = os.path.join(workdir, "source_audio.wav")
    run([
        "ffmpeg", "-y", "-i", video_path,
        "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
        audio_path,
    ])
    log(f"Audio extracted: {audio_path}")
    return audio_path


# ---------------------------------------------------------------------------
# Step 3: Transcribe (original language, with segment timestamps)
# ---------------------------------------------------------------------------

def transcribe_audio(audio_path: str, model_size: str) -> list:
    import whisper

    log(f"Loading Whisper model '{model_size}' (first run downloads weights)...")
    model = whisper.load_model(model_size)

    log("Transcribing speech in original language...")
    result = model.transcribe(audio_path, task="transcribe", verbose=False)

    lang = result.get("language", "unknown")
    log(f"Detected source language: {lang}")

    segments = [
        {"start": s["start"], "end": s["end"], "text": s["text"].strip()}
        for s in result["segments"]
        if s["text"].strip()
    ]
    log(f"Got {len(segments)} speech segments.")
    return segments


# ---------------------------------------------------------------------------
# Step 4: Translate each segment to English
# ---------------------------------------------------------------------------

def translate_segments(segments: list) -> list:
    from deep_translator import GoogleTranslator

    log("Translating segments to English...")
    translator = GoogleTranslator(source="auto", target="en")

    translated = []
    for i, seg in enumerate(segments, 1):
        try:
            en_text = translator.translate(seg["text"])
        except Exception as e:
            log(f"  Warning: translation failed for segment {i} ({e}); keeping original text.")
            en_text = seg["text"]
        translated.append({**seg, "text_en": en_text})
        if i % 10 == 0 or i == len(segments):
            log(f"  Translated {i}/{len(segments)} segments")
    return translated


# ---------------------------------------------------------------------------
# Step 5: Synthesize English speech and place it on a timeline
# ---------------------------------------------------------------------------

async def _tts_to_file(text: str, voice: str, out_path: str) -> None:
    import edge_tts
    communicate = edge_tts.Communicate(text, voice)
    await communicate.save(out_path)


def synthesize_track(segments: list, voice: str, total_duration: float, workdir: str) -> str:
    from pydub import AudioSegment

    log(f"Synthesizing English speech with voice '{voice}'...")
    timeline = AudioSegment.silent(duration=int(total_duration * 1000) + 1000)

    tts_dir = os.path.join(workdir, "tts_segments")
    os.makedirs(tts_dir, exist_ok=True)

    failed_segments = 0

    for i, seg in enumerate(segments, 1):
        text = seg["text_en"].strip()
        if not text:
            continue

        raw_path = os.path.join(tts_dir, f"seg_{i:04d}_raw.mp3")

        # Retry a few times -- edge-tts occasionally drops a request
        # ("No audio was received") due to a network hiccup / rate limit.
        success = False
        last_error = None
        for attempt in range(1, 4):
            try:
                asyncio.run(_tts_to_file(text, voice, raw_path))
                if os.path.exists(raw_path) and os.path.getsize(raw_path) > 0:
                    success = True
                    break
                last_error = "empty audio file returned"
            except Exception as e:
                last_error = e
            if attempt < 3:
                time.sleep(2 * attempt)  # brief backoff before retrying

        if not success:
            log(f"  Warning: TTS failed for segment {i} after 3 attempts "
                f"({last_error}); leaving that slot silent.")
            failed_segments += 1
            continue

        try:
            clip = AudioSegment.from_file(raw_path)
            target_ms = max(int((seg["end"] - seg["start"]) * 1000), 300)

            # Speed the clip up/down (via ffmpeg atempo) so it fits the original
            # segment's time slot -> keeps rough sync and pacing/"energy".
            clip = _fit_duration(clip, target_ms, tts_dir, i)

            start_ms = int(seg["start"] * 1000)
            timeline = timeline.overlay(clip, position=start_ms)
        except Exception as e:
            log(f"  Warning: could not place segment {i} audio ({e}); skipping it.")
            failed_segments += 1

        if i % 10 == 0 or i == len(segments):
            log(f"  Synthesized {i}/{len(segments)} segments")

    if failed_segments:
        log(f"Note: {failed_segments} segment(s) could not be synthesized and were left silent.")

    dubbed_audio_path = os.path.join(workdir, "dubbed_audio.wav")
    timeline.export(dubbed_audio_path, format="wav")
    log(f"Full dubbed audio track built: {dubbed_audio_path}")
    return dubbed_audio_path


def _fit_duration(clip, target_ms: int, tts_dir: str, idx: int):
    """Speed up/slow down a pydub AudioSegment to roughly match target_ms,
    using ffmpeg's atempo filter (limited to a sane 0.5x-2.0x range so
    speech doesn't become distorted or unnaturally slow)."""
    from pydub import AudioSegment

    current_ms = len(clip)
    if current_ms == 0:
        return clip

    tempo = current_ms / target_ms
    tempo = max(0.85, min(1.6, tempo))  # keep voice sounding natural

    if abs(tempo - 1.0) < 0.03:
        return clip  # close enough, skip re-encoding

    in_path = os.path.join(tts_dir, f"seg_{idx:04d}_in.wav")
    out_path = os.path.join(tts_dir, f"seg_{idx:04d}_fit.wav")
    clip.export(in_path, format="wav")

    run([
        "ffmpeg", "-y", "-i", in_path,
        "-filter:a", f"atempo={tempo:.4f}",
        out_path,
    ])
    return AudioSegment.from_file(out_path)


# ---------------------------------------------------------------------------
# Step 6: Remix - swap audio track, keep original video stream untouched
# ---------------------------------------------------------------------------

def remix_video(video_path: str, dubbed_audio_path: str, output_path: str) -> None:
    log("Remixing: replacing original audio with dubbed English audio...")
    run([
        "ffmpeg", "-y",
        "-i", video_path,
        "-i", dubbed_audio_path,
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "copy",          # don't re-encode video
        "-c:a", "aac", "-b:a", "192k",
        "-shortest",
        output_path,
    ])
    log(f"Final dubbed video saved: {output_path}")


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def get_duration(path: str) -> float:
    result = run([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", path,
    ])
    return float(result.stdout.strip())


def main():
    parser = argparse.ArgumentParser(description="Dub a YouTube video into English.")
    parser.add_argument("url", help="YouTube video URL")
    parser.add_argument("--whisper-model", default="small",
                         choices=["tiny", "base", "small", "medium", "large"],
                         help="Whisper model size (default: small; bigger = more accurate, slower)")
    parser.add_argument("--voice", default="en-US-AriaNeural",
                         help="edge-tts voice name (e.g. en-US-GuyNeural for a male voice)")
    parser.add_argument("--output", default="dubbed_output.mp4",
                         help="Path for the final dubbed video")
    parser.add_argument("--keep-temp", action="store_true",
                         help="Keep intermediate files instead of deleting them")
    args = parser.parse_args()

    check_dependencies()

    workdir = tempfile.mkdtemp(prefix="dubbing_")
    log(f"Working directory: {workdir}")

    try:
        video_path = download_video(args.url, workdir)
        audio_path = extract_audio(video_path, workdir)
        duration = get_duration(video_path)

        segments = transcribe_audio(audio_path, args.whisper_model)
        if not segments:
            log("No speech detected — nothing to dub. Exiting.")
            sys.exit(1)

        segments = translate_segments(segments)
        dubbed_audio_path = synthesize_track(segments, args.voice, duration, workdir)

        output_path = os.path.abspath(args.output)
        remix_video(video_path, dubbed_audio_path, output_path)

        log("Done!")
        log(f"Final file: {output_path}")

    finally:
        if args.keep_temp:
            log(f"Temp files kept at: {workdir}")
        else:
            shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    main()
