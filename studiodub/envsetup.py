# @title 📦 Install Dependencies (CUDA-Safe — Protects Kaggle PyTorch GPU Wheel)
import subprocess
import sys
import shutil
import inspect

def _run_cmd(cmd):
    print(f"▶ {' '.join(cmd)}")
    subprocess.check_call(cmd)

if not shutil.which("ffmpeg"):
    _run_cmd(["apt-get", "-qq", "update"])
    _run_cmd(["apt-get", "-qq", "install", "-y", "ffmpeg"])

# Keep existing PyTorch CUDA wheel untouched!
_packages = [
    "google-genai",
    "voxcpm",
    "gradio",
    "soundfile",
    "pydub",
    "huggingface_hub",
    "av<19",
    "faster-whisper",
    "edge-tts",
    "pandas",
    "pillow",
]

_run_cmd([
    sys.executable, "-m", "pip", "install", "-q",
    "--upgrade-strategy", "only-if-needed",
    *_packages,
])

# Keep google-genai fresh for latest Gemini 3.x models + timeout support
_run_cmd([sys.executable, "-m", "pip", "install", "-q", "-U", "google-genai"])

# ============================================================
# POST-INSTALL GPU & LIBRARY DIAGNOSTICS
# ============================================================
import torch
import google.genai as _genai
import gradio as _gr

print(f"✅ PyTorch: {torch.__version__} | CUDA still active: {torch.cuda.is_available()} (devices: {torch.cuda.device_count()})")
if not torch.cuda.is_available():
    print("⚠️ WARNING: PyTorch cannot see CUDA! Make sure Accelerator is set to 'GPU T4 x2' and restart.")

# Ensure CUDA 12 runtime libs (libcublas.so.12, libcudnn*.so.9) exist & are preloaded
# for faster-whisper / CTranslate2 on Kaggle CUDA 13 (PyTorch +cu130) images!
def _setup_ctranslate2_cuda12_libs(install_if_missing: bool = True):
    import ctypes, glob, os, site
    def _try_load(lib_names):
        for ln in lib_names:
            try:
                ctypes.CDLL(ln, mode=ctypes.RTLD_GLOBAL)
                return ln
            except OSError:
                pass
        return None

    def _collect_nvidia_lib_dirs():
        dirs = []
        roots = []
        try:
            roots.extend(site.getsitepackages())
        except Exception:
            pass
        try:
            usp = site.getusersitepackages()
            if usp:
                roots.append(usp)
        except Exception:
            pass
        for r in roots:
            for sub in ("cublas", "cudnn", "cuda_runtime", "cuda_nvrtc"):
                p = os.path.join(r, "nvidia", sub, "lib")
                if os.path.isdir(p) and p not in dirs:
                    dirs.append(p)
        return dirs

    lib_dirs = _collect_nvidia_lib_dirs()
    cublas_ok = bool(_try_load(["libcublas.so.12", "libcublasLt.so.12"]))
    cudnn_ok = bool(_try_load(["libcudnn.so.9", "libcudnn_ops.so.9", "libcudnn_cnn.so.9"]))

    if install_if_missing and torch.cuda.is_available() and (not cublas_ok or not cudnn_ok) and not lib_dirs:
        print("🔧 Installing CUDA 12 runtime libs for faster-whisper/CTranslate2 (--no-deps, PyTorch untouched)...")
        try:
            subprocess.check_call([
                sys.executable, "-m", "pip", "install", "-q", "--no-deps",
                "nvidia-cublas-cu12", "nvidia-cudnn-cu12",
            ])
        except Exception as _ie:
            print(f"   ⚠️ Optional cu12 install warning: {_ie}")
        lib_dirs = _collect_nvidia_lib_dirs()

    if lib_dirs:
        cur_ld = os.environ.get("LD_LIBRARY_PATH", "")
        add_ld = ":".join(d for d in lib_dirs if d not in cur_ld.split(":"))
        if add_ld:
            os.environ["LD_LIBRARY_PATH"] = f"{add_ld}:{cur_ld}" if cur_ld else add_ld
        # Explicitly preload .so files so already-running Python dlopen() finds them immediately!
        for d in lib_dirs:
            for so in sorted(glob.glob(os.path.join(d, "*.so*"))):
                if any(k in os.path.basename(so) for k in ("libcublas", "libcudnn")):
                    try:
                        ctypes.CDLL(so, mode=ctypes.RTLD_GLOBAL)
                    except OSError:
                        pass
        cublas_ok = cublas_ok or bool(_try_load(["libcublas.so.12"]) or any(glob.glob(os.path.join(d, "libcublas.so.12*")) for d in lib_dirs))
        cudnn_ok = cudnn_ok or bool(_try_load(["libcudnn.so.9"]) or any(glob.glob(os.path.join(d, "libcudnn.so.9*")) for d in lib_dirs))
    return cublas_ok, cudnn_ok, lib_dirs

try:
    _cublas_ok, _cudnn_ok, _nv_dirs = _setup_ctranslate2_cuda12_libs(install_if_missing=True)
    import ctranslate2 as _ct2
    _ct2_gpus = _ct2.get_cuda_device_count()
    print(f"✅ faster-whisper / CTranslate2 CUDA devices: {_ct2_gpus} | cuBLAS12: {_cublas_ok} | cuDNN9: {_cudnn_ok}")
    if _nv_dirs:
        print(f"   ↳ Preloaded CUDA12 lib dirs: {_nv_dirs}")
    if torch.cuda.is_available() and (_ct2_gpus == 0 or not _cublas_ok):
        print("   ↳ Note: Whisper will automatically fall back safely if CUDA12 runtime is unavailable.")
except Exception as _e:
    print(f"ℹ️ CTranslate2 check note: {_e}")

try:
    import edge_tts as _etts
    print(f"✅ edge-tts ready: {getattr(_etts, '__version__', 'installed')}")
except Exception as _e:
    print(f"⚠️ edge-tts import warning: {_e}")

try:
    from voxcpm import VoxCPM as _VoxCPM
    print(f"✅ VoxCPM.from_pretrained params: {list(inspect.signature(_VoxCPM.from_pretrained).parameters.keys())}")
    print(f"   VoxCPM.generate params:        {list(inspect.signature(_VoxCPM.generate).parameters.keys())}")
    if hasattr(_VoxCPM, "_generate"):
        print(f"   VoxCPM._generate params:       {list(inspect.signature(_VoxCPM._generate).parameters.keys())}")
except Exception as _e:
    print(f"ℹ️ VoxCPM inspection note: {_e}")

print(f"✅ Ready! google-genai: {getattr(_genai, '__version__', 'installed')} | gradio: {_gr.__version__}")
