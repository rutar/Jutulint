# transcribe_and_diarize_pyannote.py
# ------------------------------------------------------------
# Faster-Whisper transcription + pyannote.audio diarization
# Optimized for RTX 5080 + CUDA 12.9, Windows-safe.
# Generates merged speaker-labeled outputs with timestamps.
# Progress: conversion (ffmpeg), preprocessing, transcription, diarization.
# Video inputs supported (mp4, mkv, mov, webm, avi, m4v).
# Temporary WAVs are deleted by default; use keep flags to retain them.
# Batch mode: process all .mp3 in a folder, output per-file subfolders.
# Language is LOCKED to Estonian ("et") and task="transcribe".
# ------------------------------------------------------------

import os
os.environ["MPLBACKEND"] = "Agg"  # prevent matplotlib GUI popups
# If you rely on env token, set it outside code in practice:
# os.environ["HUGGINGFACE_TOKEN"] = "hf_..."

import json
import argparse
from pathlib import Path
from typing import List, Tuple, Optional
import time
import threading
import subprocess
import shutil
import sys
import re
from datetime import datetime

import torch
import librosa
from tqdm import tqdm

try:
    from openai import OpenAI  # modern OpenAI client (>=1.0)
except Exception:  # pragma: no cover - optional dependency
    OpenAI = None

try:
    import openai as openai_legacy  # legacy openai.ChatCompletion client
except Exception:  # pragma: no cover - optional dependency
    openai_legacy = None

# -------------------------
# Compatibility shim for pyannote + modern torchaudio
# -------------------------
import typing
try:
    import torchaudio
    if not hasattr(torchaudio, "set_audio_backend"):
        def _noop(*args, **kwargs): ...
        torchaudio.set_audio_backend = _noop
    if not hasattr(torchaudio, "AudioMetaData"):
        class AudioMetaData(typing.Protocol):
            ...
        torchaudio.AudioMetaData = AudioMetaData
    if not hasattr(torchaudio, "list_audio_backends"):
        def list_audio_backends():
            return ["soundfile", "sox_io", "ffmpeg"]
        torchaudio.list_audio_backends = list_audio_backends
except ImportError:
    pass

# Faster-Whisper
from faster_whisper import WhisperModel

# Pyannote for diarization
from pyannote.audio import Pipeline
from pyannote.core import Annotation, Segment


# ---------- Progress helpers ----------

class Spinner:
    def __init__(self, message="Working..."):
        self.message = message
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._spin, daemon=True)

    def _spin(self):
        frames = ["⠋","⠙","⠹","⠸","⠼","⠴","⠦","⠧","⠇","⠏"]
        i = 0
        while not self._stop.is_set():
            print(f"\r{self.message} {frames[i % len(frames)]}", end="", flush=True)
            time.sleep(0.09)
            i += 1
        print("\r" + " " * (len(self.message) + 2) + "\r", end="", flush=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self._stop.set()
        self._thread.join()


# ---------- Video/Audio extraction ----------

VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v"}
AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac", ".wma", ".opus", ".mp2"}
MEDIA_EXTS = AUDIO_EXTS | VIDEO_EXTS

DEFAULT_SUMMARY_PROMPT = (
    "Palun tee kokkuvõtte sellest transcribationist koos peamiste teemade "
    "prioriteseerimisega:\n\n{transcription}\n"
)


def find_ffmpeg() -> Optional[str]:
    env_path = os.getenv("FFMPEG_PATH")
    if env_path and Path(env_path).exists():
        return env_path
    return shutil.which("ffmpeg")

def find_ffprobe() -> Optional[str]:
    env_path = os.getenv("FFPROBE_PATH")
    if env_path and Path(env_path).exists():
        return env_path
    return shutil.which("ffprobe")

def _parse_hhmmss_to_seconds(text: str) -> Optional[float]:
    # Accept "HH:MM:SS.mmm" (ffmpeg stderr time=) or just seconds float
    m = re.search(r"(\d{1,2}):(\d{2}):(\d{2}(?:\.\d+)?)", text)
    if m:
        h = int(m.group(1)); mi = int(m.group(2)); s = float(m.group(3))
        return h * 3600 + mi * 60 + s
    m2 = re.search(r"\btime=(\d+(?:\.\d+)?)\b", text)
    if m2:
        try:
            return float(m2.group(1))
        except:
            return None
    return None

def ffprobe_duration_seconds(path: Path) -> Optional[float]:
    fp = find_ffprobe()
    if not fp:
        return None
    cmd = [fp, "-v", "error", "-show_entries", "format=duration", "-of", "default=nk=1:nw=1", str(path)]
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True).strip()
        return float(out) if out else None
    except Exception:
        return None

def extract_audio_ffmpeg_with_progress(
    input_media: Path,
    output_wav: Path,
    sr: int = 16000,
    mono: bool = True
) -> None:
    """Extract PCM 16k mono WAV with ffmpeg, showing a progress bar when possible."""
    ff = find_ffmpeg()
    if not ff:
        raise RuntimeError(
            "ffmpeg not found. Install it and add to PATH, "
            "or set FFMPEG_PATH to the ffmpeg executable."
        )

    total = ffprobe_duration_seconds(input_media)

    cmd = [
        ff, "-y", "-hide_banner", "-nostats",
        "-i", str(input_media),
        "-vn",  # drop video
        "-acodec", "pcm_s16le",
        "-ar", str(sr),
        "-ac", "1" if mono else "2",
        str(output_wav),
    ]

    print("Extracting audio with ffmpeg...")
    if total and total > 0:
        # Live stderr parse for "time="
        with tqdm(total=total, unit="s", desc="Converting", dynamic_ncols=True) as pbar:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            last = 0.0
            try:
                while True:
                    line = proc.stderr.readline()
                    if not line and proc.poll() is not None:
                        break
                    if not line:
                        time.sleep(0.02)
                        continue
                    t = _parse_hhmmss_to_seconds(line)
                    if t is not None:
                        t = min(t, total)
                        delta = max(0.0, t - last)
                        if delta:
                            pbar.update(delta)
                            last = t
                # finalize to 100% if needed
                if last < total:
                    pbar.update(max(0.0, total - last))
            finally:
                proc.wait()
                if proc.returncode != 0:
                    # print stderr to help debugging
                    stderr = proc.stderr.read() if proc.stderr else ""
                    raise RuntimeError(f"ffmpeg failed (code {proc.returncode}).\n{stderr}")
    else:
        # Fallback spinner if duration unknown
        with Spinner("Converting"):
            result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if result.returncode != 0:
                raise RuntimeError(f"ffmpeg failed:\n{result.stderr}")

    print(f"Audio extracted to: {output_wav}")


# ---------- Pre-processing (denoise, filter, normalize) ----------

def preprocess_audio_ffmpeg_with_progress(
    input_wav: Path,
    output_wav: Path,
    sr: int = 16000,
) -> None:
    """
    Apply a conservative meeting-optimized filter chain:
      - Resample sync + DC mode
      - High-pass @80 Hz, Low-pass @7.6 kHz (for 16 kHz SR)
      - Spectral denoise (afftdn)
      - EBU R128 loudness normalization
      - Peak limiter
    """
    ff = find_ffmpeg()
    if not ff:
        raise RuntimeError("ffmpeg not found for preprocessing.")

    # Compose filter chain
    afilter = (
        "aresample=async=1:min_hard_comp=0.100:first_pts=0,"
        "highpass=f=80,lowpass=f=7600,"
        "afftdn=nf=-25,"
        "loudnorm=I=-23:TP=-2.0:LRA=7,alimiter=limit=0.95"
    )

    cmd = [
        ff, "-y", "-hide_banner", "-nostats",
        "-i", str(input_wav),
        "-ac", "1",           # ensure mono
        "-ar", str(sr),       # ensure 16k
        "-af", afilter,
        "-acodec", "pcm_s16le",
        str(output_wav),
    ]

    print("Pre-processing audio (denoise/filter/normalize)...")
    total = ffprobe_duration_seconds(input_wav)
    if total and total > 0:
        with tqdm(total=total, unit="s", desc="Preprocessing", dynamic_ncols=True) as pbar:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            last = 0.0
            try:
                while True:
                    line = proc.stderr.readline()
                    if not line and proc.poll() is not None:
                        break
                    if not line:
                        time.sleep(0.02)
                        continue
                    t = _parse_hhmmss_to_seconds(line)
                    if t is not None:
                        t = min(t, total)
                        delta = max(0.0, t - last)
                        if delta:
                            pbar.update(delta)
                            last = t
                if last < total:
                    pbar.update(max(0.0, total - last))
            finally:
                proc.wait()
                if proc.returncode != 0:
                    stderr = proc.stderr.read() if proc.stderr else ""
                    raise RuntimeError(f"ffmpeg preprocessing failed (code {proc.returncode}).\n{stderr}")
    else:
        with Spinner("Preprocessing"):
            result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if result.returncode != 0:
                raise RuntimeError(f"ffmpeg preprocessing failed:\n{result.stderr}")

    print(f"Preprocessed audio saved to: {output_wav}")


# ---------- Utility functions ----------

def pyannote_to_segments(diarization: Annotation) -> List[Tuple[float, float, str]]:
    segments = []
    for segment, _, speaker in diarization.itertracks(yield_label=True):
        segments.append((segment.start, segment.end, speaker))
    segments.sort(key=lambda x: x[0])
    return segments

def label_whisper_segments(
    whisper_segments: List[dict],
    diarization_segments: List[Tuple[float, float, str]]
) -> List[Tuple[str, float, float, str]]:
    labeled = []
    for ws in whisper_segments:
        ws_start = float(ws["start"]); ws_end = float(ws["end"])
        best_spk, best_olap = "SPEAKER_UNKNOWN", 0.0
        for ds_start, ds_end, spk in diarization_segments:
            olap = max(0.0, min(ws_end, ds_end) - max(ws_start, ds_start))
            if olap > best_olap:
                best_olap, best_spk = olap, spk
        labeled.append((best_spk, ws_start, ws_end, ws["text"].strip()))
    return labeled

def merge_consecutive_by_speaker(
    labeled_segments: List[Tuple[str, float, float, str]]
) -> List[Tuple[str, float, float, str]]:
    if not labeled_segments:
        return []
    merged = []
    cur_spk, cur_start, cur_end, cur_text = labeled_segments[0]
    for spk, s, e, text in labeled_segments[1:]:
        if spk == cur_spk:
            cur_end = max(cur_end, e)
            cur_text = (cur_text + " " + text).strip()
        else:
            merged.append((cur_spk, cur_start, cur_end, cur_text.strip()))
            cur_spk, cur_start, cur_end, cur_text = spk, s, e, text
    merged.append((cur_spk, cur_start, cur_end, cur_text.strip()))
    return merged

def to_vtt_time(t: float) -> str:
    ms = int((t - int(t)) * 1000)
    sec = int(t) % 60
    minute = (int(t) // 60) % 60
    hour = int(t) // 3600
    return f"{hour:02d}:{minute:02d}:{sec:02d}.{ms:03d}"

def write_speaker_txt(lines, out_path: Path):
    with open(out_path, "w", encoding="utf-8") as f:
        for spk, s, e, text in lines:
            f.write(f"[{to_vtt_time(s)} → {to_vtt_time(e)}] {spk}: {text}\n")

def write_speaker_vtt(lines, out_path: Path):
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("WEBVTT\n\n")
        for i, (spk, s, e, text) in enumerate(lines, 1):
            f.write(f"{i}\n{to_vtt_time(s)} --> {to_vtt_time(e)}\n{spk}: {text}\n\n")

def write_rttm(diarization_segments: List[Tuple[float, float, str]], out_path: Path, audio_filename: str = "audio"):
    with open(out_path, "w", encoding="utf-8") as f:
        for start, end, speaker in diarization_segments:
            duration = end - start
            f.write(f"SPEAKER {audio_filename} 1 {start:.3f} {duration:.3f} <NA> <NA> {speaker} <NA>\n")


def _extract_text_from_openai_content(content):
    """Best-effort extraction of text from OpenAI client responses."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    # OpenAI v1 client returns a list of content parts
    text_parts = []
    try:
        iterator = list(content)
    except TypeError:
        iterator = [content]
    for part in iterator:
        if part is None:
            continue
        if isinstance(part, str):
            text_parts.append(part)
        elif isinstance(part, dict):
            if part.get("type") == "text":
                text_parts.append(part.get("text", ""))
        else:
            part_type = getattr(part, "type", None)
            if part_type == "text":
                text_parts.append(getattr(part, "text", ""))
            else:
                maybe_text = getattr(part, "content", None)
                if isinstance(maybe_text, str):
                    text_parts.append(maybe_text)
    return "\n".join(t for t in text_parts if t).strip()


def call_chatgpt_summary(prompt: str, model: str, api_key: str, temperature: float = 0.2) -> str:
    """Call the OpenAI ChatGPT API using either the modern or legacy client."""
    if not api_key:
        raise RuntimeError("OpenAI API key is required for summary generation.")

    if OpenAI is not None:
        client = OpenAI(api_key=api_key)
        response = client.chat.completions.create(
            model=model,
            temperature=temperature,
            messages=[
                {
                    "role": "system",
                    "content": "Sa oled abivalmis eestikeelne kokkuvõtte tegija, kes prioriseerib olulisemad teemad.",
                },
                {"role": "user", "content": prompt},
            ],
        )
        message = response.choices[0].message
        return _extract_text_from_openai_content(getattr(message, "content", None))

    if openai_legacy is not None:
        openai_legacy.api_key = api_key
        response = openai_legacy.ChatCompletion.create(
            model=model,
            temperature=temperature,
            messages=[
                {
                    "role": "system",
                    "content": "Sa oled abivalmis eestikeelne kokkuvõtte tegija, kes prioriseerib olulisemad teemad.",
                },
                {"role": "user", "content": prompt},
            ],
        )
        return _extract_text_from_openai_content(response.choices[0].message["content"])

    raise RuntimeError(
        "The 'openai' package is not installed. Install it or disable the summary step with --skip-summary."
    )


def maybe_create_summary_file(
    transcription_text: str,
    out_dir: Path,
    prompt_template: Optional[str],
    openai_model: str,
    api_key: Optional[str],
) -> Optional[Path]:
    if not transcription_text.strip():
        print("Transcription text is empty; skipping ChatGPT summary generation.")
        return None

    api_key = api_key or os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("OpenAI API key not provided; skipping summary generation.")
        return None

    prompt = (prompt_template or DEFAULT_SUMMARY_PROMPT).format(transcription=transcription_text)
    try:
        summary_text = call_chatgpt_summary(prompt, model=openai_model, api_key=api_key)
    except Exception as exc:
        print(f"Warning: Failed to generate summary via ChatGPT API: {exc}")
        return None

    summary_text = summary_text.strip()
    if not summary_text:
        print("ChatGPT returned an empty summary; skipping file creation.")
        return None

    filename = f"Kokkuvõte_{datetime.now().strftime('%y%m%d')}.txt"
    out_path = out_dir / filename
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(summary_text)

    return out_path


# ---------- pyannote setup & diarization ----------

def setup_pyannote_pipeline(hf_token: Optional[str], use_auth_token_flag: bool) -> Pipeline:
    if not use_auth_token_flag:
        print("Loading pyannote pipeline (no auth token)...")
        return Pipeline.from_pretrained("pyannote/speaker-diarization")

    token = hf_token or os.getenv("HUGGINGFACE_TOKEN") or os.getenv("HF_TOKEN")
    if not token:
        raise RuntimeError("HuggingFace token missing. Use --hf-token or set HUGGINGFACE_TOKEN/HF_TOKEN.")

    print("Loading pyannote/speaker-diarization-3.1 with token...")
    pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token=token)

    # Optional: slightly increase sensitivity (safe no-op if not present)
    try:
        if hasattr(pipeline, "segmentation") and hasattr(pipeline.segmentation, "params"):
            pipeline.segmentation.params["onset"] = 0.35
            pipeline.segmentation.params["offset"] = 0.35
    except Exception:
        pass

    return pipeline

def run_diarization(audio_path: Path, pipeline: Pipeline, num_speakers: Optional[int] = None) -> Annotation:
    print(f"Running diarization on: {audio_path}")
    waveform, sample_rate = librosa.load(str(audio_path), sr=None, mono=True)
    wf = torch.as_tensor(waveform, dtype=torch.float32).contiguous().unsqueeze(0)
    audio = {"waveform": wf, "sample_rate": sample_rate}
    diarization = pipeline(audio, num_speakers=num_speakers) if num_speakers else pipeline(audio)
    print(f"Diarization completed. Found {len(diarization.labels())} speakers.")
    return diarization

def run_diarization_chunked(
    audio_path: Path,
    pipeline: Pipeline,
    num_speakers: Optional[int],
    chunk_seconds: float = 60.0,
    overlap_seconds: float = 1.5,
) -> Annotation:
    print(f"Running chunked diarization on: {audio_path}")
    waveform, sample_rate = librosa.load(str(audio_path), sr=None, mono=True)
    total_duration = len(waveform) / float(sample_rate)

    ann_total = Annotation()
    pbar = tqdm(total=total_duration, unit="s", desc="Diarizing", dynamic_ncols=True)

    hop = max(0.01, chunk_seconds - overlap_seconds)
    t = 0.0
    while t < total_duration:
        start_t = t
        end_t = min(total_duration, t + chunk_seconds)
        pad_before = 0.0 if start_t == 0.0 else min(0.5, start_t)
        pad_after = 0.0 if end_t == total_duration else min(0.5, total_duration - end_t)

        s_idx = int((start_t - pad_before) * sample_rate)
        e_idx = int((end_t + pad_after) * sample_rate)

        wf_chunk = torch.as_tensor(waveform[s_idx:e_idx], dtype=torch.float32).contiguous().unsqueeze(0)
        audio_chunk = {"waveform": wf_chunk, "sample_rate": sample_rate}

        ann_chunk = pipeline(audio_chunk, num_speakers=num_speakers) if num_speakers else pipeline(audio_chunk)

        offset = (start_t - pad_before)
        for (seg, _, label) in ann_chunk.itertracks(yield_label=True):
            seg_start = max(seg.start + offset, start_t)
            seg_end = min(seg.end + offset, end_t)
            if seg_end > seg_start:
                ann_total[Segment(seg_start, seg_end)] = label

        pbar.update(end_t - start_t)
        t += hop

    pbar.close()
    return ann_total


# ---------- Main pipeline ----------

def pick_device(pref: str) -> str:
    if pref == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    return pref

def run_pipeline(
    input_media: Path,
    out_dir: Path,
    whisper_model: str = "large-v3",
    fp16: bool = True,
    num_speakers: Optional[int] = None,
    use_auth_token: bool = True,
    hf_token: Optional[str] = None,
    device_pref: str = "auto",
    whisper_vad: bool = False,
    progress_mode: str = "auto",
    diar_chunk_seconds: float = 60.0,
    diar_chunk_overlap: float = 1.5,
    target_sr: int = 16000,
    keep_audio: bool = False,
    keep_raw: bool = False,
    keep_preproc: bool = False,
    do_preprocess: bool = True,
    skip_summary: bool = False,
    openai_api_key: Optional[str] = None,
    openai_model: str = "gpt-4o-mini",
    summary_prompt: Optional[str] = None,
):
    assert input_media.is_file(), f"Expected a file, got directory: {input_media}"

    """
    Faster-Whisper transcription + pyannote diarization + speaker-change transcript.
    Accepts audio OR video. If video, extracts audio to WAV mono@target_sr first.
    Preprocesses audio (denoise/filter/normalize) before transcription/diarization.
    Temporary WAVs are deleted by default; keep flags control retention.
    Language is locked to Estonian ("et") and task='transcribe'.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== Processing: {input_media.name} ===")
    print(f"Input path: {input_media}")

    # 0) Extract audio
    raw_wav = out_dir / f"{input_media.stem}_audio_{target_sr}hz.wav"
    extract_audio_ffmpeg_with_progress(input_media, raw_wav, sr=target_sr, mono=True)
    print(f"Extracted audio: {raw_wav}")

    # 0.5) Preprocess audio for better ASR/diarization
    preproc_wav = out_dir / f"{input_media.stem}_audio_{target_sr}hz_preproc.wav"
    if do_preprocess:
        preprocess_audio_ffmpeg_with_progress(raw_wav, preproc_wav, sr=target_sr)
        prepared_for_models = preproc_wav
    else:
        print("Skipping preprocessing by request.")
        prepared_for_models = raw_wav

    # Pick device
    device = pick_device(device_pref)
    print(f"Using device: {device}")

    # 1) Transcription (language locked to Estonian)
    print("Loading Faster-Whisper model...")
    compute_type = "float16" if device == "cuda" and fp16 else "float32"
    fw = WhisperModel(whisper_model, device=device, compute_type=compute_type)

    print("Starting transcription (language=et, task=transcribe)...")
    segments_iter, info = fw.transcribe(
        str(prepared_for_models),
        beam_size=5,
        vad_filter=whisper_vad,
        language="et",          # Estonian
        task="transcribe"       # do NOT translate
    )

    # Estimate duration for progress bar
    try:
        total_dur = float(getattr(info, "duration", None)) if getattr(info, "duration", None) is not None else None
    except Exception:
        total_dur = None
    if total_dur is None:
        try:
            total_dur = float(librosa.get_duration(path=str(prepared_for_models)))
        except Exception:
            total_dur = None

    pbar = tqdm(total=total_dur, unit="s", desc="Transcribing", dynamic_ncols=True) if total_dur else None
    last_t = 0.0

    whisper_segments = []
    full_text_parts = []
    for i, seg in enumerate(segments_iter):
        whisper_segments.append({"id": i, "start": seg.start, "end": seg.end, "text": seg.text})
        full_text_parts.append(seg.text.strip())
        if pbar and seg.end is not None:
            delta = max(0.0, float(seg.end) - last_t)
            pbar.update(delta)
            last_t = float(seg.end)

    if pbar:
        if last_t < pbar.total:
            pbar.update(max(0.0, pbar.total - last_t))
        pbar.close()

    transcription_text = " ".join(full_text_parts).strip()
    with open(out_dir / "whisper_transcript.txt", "w", encoding="utf-8") as f:
        f.write(transcription_text)

    with open(out_dir / "whisper_segments.json", "w", encoding="utf-8") as f:
        json.dump(whisper_segments, f, indent=2, ensure_ascii=False)

    # 2) Diarization
    print("Setting up pyannote diarization...")
    pipeline = setup_pyannote_pipeline(hf_token=hf_token, use_auth_token_flag=use_auth_token)

    mode = progress_mode
    if mode == "auto":
        mode = "spinner"  # one-pass; better quality

    if mode == "chunked":
        diarization = run_diarization_chunked(
            prepared_for_models, pipeline, num_speakers=num_speakers,
            chunk_seconds=diar_chunk_seconds, overlap_seconds=diar_chunk_overlap
        )
    else:
        with Spinner("Diarizing"):
            diarization = run_diarization(prepared_for_models, pipeline, num_speakers=num_speakers)

    diarization_segments = pyannote_to_segments(diarization)

    rttm_path = out_dir / "diarization.rttm"
    write_rttm(diarization_segments, rttm_path, input_media.stem)

    # 3) Merge + format output
    labeled_segments = label_whisper_segments(whisper_segments, diarization_segments)
    speaker_runs = merge_consecutive_by_speaker(labeled_segments)

    merged_txt = out_dir / "speaker_transcript.txt"
    merged_vtt = out_dir / "speaker_transcript.vtt"
    write_speaker_txt(speaker_runs, merged_txt)
    write_speaker_vtt(speaker_runs, merged_vtt)

    try:
        speaker_transcript_text = merged_txt.read_text(encoding="utf-8").strip()
    except Exception:
        speaker_transcript_text = ""

    # Also save JSONL for easy parsing
    jsonl_path = out_dir / "speaker_segments.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for spk, s, e, text in speaker_runs:
            f.write(json.dumps({"speaker": spk, "start": s, "end": e, "text": text}, ensure_ascii=False) + "\n")

    summary_path = None
    if not skip_summary:
        summary_path = maybe_create_summary_file(
            transcription_text=speaker_transcript_text or transcription_text,
            out_dir=out_dir,
            prompt_template=summary_prompt,
            openai_model=openai_model,
            api_key=openai_api_key,
        )

    print("\nResults saved:")
    print(f" - Full transcript: {out_dir / 'whisper_transcript.txt'}")
    print(f" - Diarization RTTM: {rttm_path}")
    print(f" - Speaker transcript (TXT): {merged_txt}")
    print(f" - Speaker transcript (VTT): {merged_vtt}")
    print(f" - JSONL segments: {jsonl_path}")
    if summary_path:
        print(f" - Kokkuvõte (ChatGPT): {summary_path}")

    # 4) Handle temporary WAVs based on flags
    to_keep_raw = keep_audio or keep_raw
    to_keep_pre = keep_audio or keep_preproc

    if to_keep_raw:
        print(f"Kept raw audio: {raw_wav}")
    else:
        if raw_wav.exists():
            try:
                os.remove(raw_wav)
                print(f"Temporary audio removed: {raw_wav}")
            except Exception as e:
                print(f"Note: could not delete temp audio ({raw_wav}): {e}")

    if do_preprocess:
        if to_keep_pre:
            print(f"Kept preprocessed audio: {preproc_wav}")
        else:
            if preproc_wav.exists():
                try:
                    os.remove(preproc_wav)
                    print(f"Temporary audio removed: {preproc_wav}")
                except Exception as e:
                    print(f"Note: could not delete temp audio ({preproc_wav}): {e}")
    else:
        if keep_preproc or (keep_audio and not keep_raw):
            print("Warning: --keep-preproc was requested but preprocessing is disabled; no preprocessed WAV to keep.")


def main():
    parser = argparse.ArgumentParser(
        description="Faster-Whisper + pyannote diarization (audio/video or folder). Language locked to Estonian (et). Includes denoise/filter/normalize preprocessing by default.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("media", type=str,
                        help="Path to input audio/video FILE (e.g., .wav, .mp3, .mp4) "
                             "or a FOLDER containing media files (non-recursive).")
    parser.add_argument("--out", type=str, default="diarization_out", help="Output folder (base for batch mode)")
    parser.add_argument("--whisper-model", type=str, default="large-v3", help="Whisper model")
    parser.add_argument("--no-fp16", action="store_true", help="Disable fp16 on CUDA")
    parser.add_argument("--speakers", type=int, default=None, help="Number of speakers (optional)")
    parser.add_argument("--no-auth-token", action="store_true", help="Use older pyannote model (no HF token)")
    parser.add_argument("--hf-token", type=str, default=None, help="HuggingFace token")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu", "mps"], help="Device")
    parser.add_argument("--whisper-vad", action="store_true", help="Enable VAD in Faster-Whisper")

    # Progress options
    parser.add_argument("--progress", choices=["auto", "spinner", "chunked"], default="auto",
                        help="Diarization progress mode: spinner (accurate) or chunked (real progress bar).")
    parser.add_argument("--diarize-chunk-seconds", type=float, default=60.0,
                        help="Chunk length when using --progress chunked (default: 60s).")
    parser.add_argument("--diarize-chunk-overlap", type=float, default=1.5,
                        help="Overlap between chunks when using --progress chunked (default: 1.5s).")

    parser.add_argument("--target-sr", type=int, default=16000,
                        help="Target sampling rate for extracted WAV (default 16kHz)")

    # Keep/Preprocess flags
    parser.add_argument("--keep-audio", action="store_true",
                        help="Keep both raw and preprocessed WAVs (if preprocessing is enabled).")
    parser.add_argument("--keep-raw", action="store_true",
                        help="Keep only the raw extracted WAV (unioned with --keep-audio).")
    parser.add_argument("--keep-preproc", action="store_true",
                        help="Keep only the preprocessed WAV (unioned with --keep-audio).")
    parser.add_argument("--no-preprocess", action="store_true",
                        help="Skip denoise/filter/normalize stage (not recommended).")

    parser.add_argument("--skip-summary", action="store_true",
                        help="Skip ChatGPT summary generation (Kokkuvõte_YYMMDD.txt).")
    parser.add_argument("--openai-api-key", type=str, default=None,
                        help="OpenAI API key (falls back to OPENAI_API_KEY env variable).")
    parser.add_argument("--openai-model", type=str, default="gpt-4o-mini",
                        help="OpenAI ChatGPT model to use for the summary step.")
    parser.add_argument("--summary-prompt", type=str, default=None,
                        help="Custom summary prompt template. Use {transcription} placeholder.")

    args = parser.parse_args()

    input_path = Path(args.media).expanduser().resolve()
    out_base = Path(args.out).expanduser().resolve()
    do_preprocess = not args.no_preprocess
    
    if input_path.is_dir():
        # Process all supported media files in the directory
        medias = sorted(p for p in input_path.iterdir()
                        if p.is_file() and p.suffix.lower() in MEDIA_EXTS)
        if not medias:
            print(f"No supported media files found in: {input_path}")
            print(f"Supported extensions: {sorted(MEDIA_EXTS)}")
            sys.exit(1)
    
        out_base.mkdir(parents=True, exist_ok=True)
        print(f"Found {len(medias)} media files in {input_path}")
        print(f"Output base: {out_base}")
        print(f"Media files to process:")
        for media in medias:
            print(f"  - {media.name}")
        print()
    
        for i, media in enumerate(medias, 1):
            print(f"\n[{i}/{len(medias)}] Processing: {media.name}")
            per_out = out_base / media.stem
            try:
                run_pipeline(
                    input_media=media,
                    out_dir=per_out,
                    whisper_model=args.whisper_model,
                    fp16=not args.no_fp16,
                    num_speakers=args.speakers,
                    use_auth_token=not args.no_auth_token,
                    hf_token=args.hf_token,
                    device_pref=args.device,
                    whisper_vad=args.whisper_vad,
                    progress_mode=args.progress,
                    diar_chunk_seconds=args.diarize_chunk_seconds,
                    diar_chunk_overlap=args.diarize_chunk_overlap,
                    target_sr=args.target_sr,
                    keep_audio=args.keep_audio,
                    keep_raw=args.keep_raw,
                    keep_preproc=args.keep_preproc,
                    do_preprocess=do_preprocess,
                    skip_summary=args.skip_summary,
                    openai_api_key=args.openai_api_key,
                    openai_model=args.openai_model,
                    summary_prompt=args.summary_prompt,
                )
                print(f"✓ Successfully processed: {media.name}")
            except Exception as e:
                print(f"\n✗ [Error] Failed on {media.name}: {e}")
                print(f"  Continuing with next file...\n")
        print(f"\n{'='*50}")
        print(f"Batch processing complete!")
        print(f"Processed {len(medias)} files. Results in: {out_base}")
    
    else:
        # Process a single file
        if not input_path.is_file():
            raise SystemExit(f"Error: Path is neither a file nor a directory: {input_path!r}")
        if input_path.suffix.lower() not in MEDIA_EXTS:
            print(f"Warning: File extension '{input_path.suffix}' not in standard media extensions.")
            print(f"Supported: {sorted(MEDIA_EXTS)}")
            print("Attempting to process anyway...")
        
        run_pipeline(
            input_media=input_path,
            out_dir=out_base,
            whisper_model=args.whisper_model,
            fp16=not args.no_fp16,
            num_speakers=args.speakers,
            use_auth_token=not args.no_auth_token,
            hf_token=args.hf_token,
            device_pref=args.device,
            whisper_vad=args.whisper_vad,
            progress_mode=args.progress,
            diar_chunk_seconds=args.diarize_chunk_seconds,
            diar_chunk_overlap=args.diarize_chunk_overlap,
            target_sr=args.target_sr,
            keep_audio=args.keep_audio,
            keep_raw=args.keep_raw,
            keep_preproc=args.keep_preproc,
            do_preprocess=do_preprocess,
            skip_summary=args.skip_summary,
            openai_api_key=args.openai_api_key,
            openai_model=args.openai_model,
            summary_prompt=args.summary_prompt,
        )
        print(f"\nProcessing complete! Results in: {out_base}")


if __name__ == "__main__":
    main()
