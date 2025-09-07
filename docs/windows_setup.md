# Windows Setup for RTX 5080

This guide lists the GPU driver, CUDA toolkit, and PyTorch versions verified to work with an RTX 5080, and it shows how to install audio transcription packages and their dependencies on Windows.

## Verified versions
- **NVIDIA driver:** 555.85
- **CUDA Toolkit:** 12.4
- **PyTorch:** 2.3.0 with CUDA 12.4 support

## Install drivers and CUDA Toolkit
1. Download the [NVIDIA driver 555.85](https://www.nvidia.com/Download/index.aspx) and install it.
2. Install the [CUDA Toolkit 12.4](https://developer.nvidia.com/cuda-downloads) (choose the *Network Installer* for Windows).
3. After reboot, confirm the CUDA compiler is available:
   ```powershell
   nvcc --version
   ```

## Install PyTorch
Install PyTorch matching the CUDA 12.4 toolkit:
```powershell
pip install torch==2.3.0+cu124 torchvision==0.18.0+cu124 torchaudio==2.3.0+cu124 --index-url https://download.pytorch.org/whl/cu124
```

## Install OpenAI Whisper and Faster‑Whisper
```powershell
pip install git+https://github.com/openai/whisper.git
pip install faster-whisper
```

## Install NeMo
```powershell
pip install nemo_toolkit[all]
```

## Install additional dependencies
Install FFmpeg using a package manager and Python audio libraries:
```powershell
winget install Gyan.ffmpeg
pip install ffmpeg-python librosa soundfile
```

## Typical errors and fixes
| Error | Cause | Fix |
|------|-------|-----|
| `OSError: [WinError 126] The specified module could not be found: 'cudart64_120.dll'` | CUDA DLL not on `PATH` | Ensure the CUDA `bin` directory is in the system `PATH` and reinstall the toolkit if missing |
| PyTorch reports `CUDA not available` | Driver or toolkit mismatch | Confirm the driver is ≥555.85, reinstall CUDA 12.4, and verify with `nvidia-smi` |
| `ffmpeg not found` during transcription | FFmpeg not installed or not on `PATH` | Install FFmpeg (e.g. `winget install Gyan.ffmpeg`) and restart the shell |
| `ModuleNotFoundError: No module named 'librosa'` | Missing Python dependency | Run `pip install librosa soundfile` |
| PIP error about long paths | Windows path length limit | Enable long paths by running `reg add HKLM\SYSTEM\CurrentControlSet\Control\FileSystem /v LongPathsEnabled /t REG_DWORD /d 1 /f` and reboot |

