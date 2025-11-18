# Environment Setup for RTX 5080 (Linux)

This guide explains how to prepare a Linux environment for transcription and diarization on an NVIDIA RTX 5080 GPU.

## 1. Install Python and Create a Virtual Environment
1. Install Python 3.9+ using your package manager.
2. Create and activate a virtual environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

## 2. Install NVIDIA Driver and CUDA Toolkit
1. Install an NVIDIA driver compatible with RTX 5080, e.g. **555.85**.
2. Install CUDA Toolkit **12.4** from [developer.nvidia.com/cuda-downloads](https://developer.nvidia.com/cuda-downloads).
3. Verify installation:
   ```bash
   nvidia-smi
   ```

## 3. Add FFmpeg to PATH
Install FFmpeg and ensure its binaries are on the `PATH`:
```bash
sudo apt install ffmpeg
ffmpeg -version
```

## 4. Install Python Dependencies
1. From the project root, install requirements:
   ```bash
   pip install -r requirements.txt
   ```
   This installs required packages such as `ipython`, `editdistance`, and `datasets`, along with dependencies for dataset processing (`lhotse`), model architectures (`einops`, `transformers`), tokenization (`sentencepiece`), data handling (`pandas`), WER evaluation (`jiwer`), and diarization metrics (`pyannote.metrics`) used by NeMo.

2. Confirm GPU access in PyTorch:
   ```bash
   python -c "import torch; print(torch.cuda.is_available())"
   ```

## 5. Test Transcription and Diarization
Use the snippet below to verify that transcription and diarization work:
```bash
cat <<'PY' > test_script.py
import whisper
from nemo.collections.asr.models.msdd_models import ClusteringDiarizer

AUDIO_FILE = "sample.wav"  # replace with your audio path

# Transcription
whisper_model = whisper.load_model("small")
result = whisper_model.transcribe(AUDIO_FILE)
print("Transcription:", result["text"])

# Diarization
# Requires a pretrained MS-DD model; download if necessary
model = ClusteringDiarizer()
print("Diarization segments:", model.diarize(paths2audio_files=[AUDIO_FILE]))
PY
python test_script.py
```
If both commands print output, your setup is ready.
