# @title ⚙️ Config: Directories, Secrets & GPU Self-Test
import os
import sys
import json
import time
import shutil
import subprocess

# ============================================================
# API KEYS — never stored in a public repo.
# Priority: Kaggle Secrets > environment variable > Settings page in the app.
# Add GEMINI_API_KEY / GROQ_API_KEY in: Notebook menu -> Add-ons -> Secrets.
# ============================================================
_EMBEDDED_GEMINI_API_KEY = ""
_EMBEDDED_GROQ_API_KEY = ""

DEFAULT_GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip() or _EMBEDDED_GEMINI_API_KEY
DEFAULT_GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip() or _EMBEDDED_GROQ_API_KEY

try:
    from kaggle_secrets import UserSecretsClient
    _usc = UserSecretsClient()
    for _name, _target in [("GEMINI_API_KEY", "gemini"), ("GROQ_API_KEY", "groq")]:
        try:
            _val = _usc.get_secret(_name)
            if _val and _val.strip():
                if _target == "gemini":
                    DEFAULT_GEMINI_API_KEY = _val.strip()
                    print("🔐 Loaded GEMINI_API_KEY from Kaggle Secrets.")
                else:
                    DEFAULT_GROQ_API_KEY = _val.strip()
                    print("🔐 Loaded GROQ_API_KEY from Kaggle Secrets.")
        except Exception:
            pass
except Exception:
    pass

# Persistent Working Directories
WORK_DIR = "/kaggle/working/studiodub" if os.path.exists("/kaggle/working") else os.path.abspath("./studiodub")
MODEL_CACHE_DIR = os.path.join(WORK_DIR, "models", "VoxCPM2")
VOICE_PROFILES_DIR = os.path.join(WORK_DIR, "voice_profiles")
PROJECTS_DIR = os.path.join(WORK_DIR, "projects")
PROJECT_DIR = os.path.join(WORK_DIR, "project")
CLIPS_DIR = os.path.join(PROJECT_DIR, "clips")
KEYFRAMES_DIR = os.path.join(PROJECT_DIR, "keyframes")
EXPORTS_DIR = os.path.join(PROJECT_DIR, "exports")
MODEL_HEALTH_FILE = os.path.join(WORK_DIR, "model_health.json")
SETTINGS_FILE = os.path.join(WORK_DIR, "settings.json")
EDGE_VOICES_CACHE_FILE = os.path.join(WORK_DIR, "edge_voices_cache.json")

for _d in [WORK_DIR, MODEL_CACHE_DIR, VOICE_PROFILES_DIR, PROJECTS_DIR, PROJECT_DIR, CLIPS_DIR, KEYFRAMES_DIR, EXPORTS_DIR]:
    os.makedirs(_d, exist_ok=True)

# ============================================================
# HARDWARE & LIVE CUDA SELF-TEST (NEVER ASSUME GPU WORKS!)
# ============================================================
import torch

CUDA_SELF_TEST_OK = False
GPU_COUNT = 0
GPU_NAMES = []
GPU_SUMMARY_TEXT = "CPU ONLY — Enable GPU T4 x2 in Session options"

print(f"🐍 Python: {sys.version.split()[0]} | PyTorch: {torch.__version__} | CUDA build: {torch.version.cuda}")
if torch.cuda.is_available():
    GPU_COUNT = torch.cuda.device_count()
    for _i in range(GPU_COUNT):
        _props = torch.cuda.get_device_properties(_i)
        _cap = torch.cuda.get_device_capability(_i)
        _vram_gb = _props.total_memory / (1024 ** 3)
        GPU_NAMES.append(f"{_props.name} ({_vram_gb:.1f} GB)")
        print(f"   • cuda:{_i}: {_props.name} | VRAM: {_vram_gb:.1f} GB | sm_{_cap[0]}{_cap[1]}")
        if _cap[0] < 8:
            print("     ↳ Turing/T4 detected: float16 + optimize=False safety mode active.")
    # Tiny live matmul sanity check to prove CUDA kernels execute cleanly
    try:
        _a = torch.randn(64, 64, device="cuda:0", dtype=torch.float16)
        _b = _a @ _a
        torch.cuda.synchronize()
        del _a, _b
        CUDA_SELF_TEST_OK = True
        _short_name = torch.cuda.get_device_properties(0).name.replace("Tesla ", "")
        GPU_SUMMARY_TEXT = f"{GPU_COUNT}× {_short_name} Ready"
        print(f"✅ CUDA Live Self-Test PASSED on cuda:0 ({GPU_SUMMARY_TEXT})!")
    except Exception as _ce:
        print(f"❌ CUDA Self-Test FAILED: {_ce}")
        GPU_SUMMARY_TEXT = "CUDA ERROR — Check GPU Driver"
else:
    print("⚠️ CRITICAL: No GPU detected! Running on CPU will be 10x–30x slower.")
    print("   Fix: Right sidebar -> Session options -> Accelerator -> 'GPU T4 x2' -> Restart session.")

print(f"🔑 Gemini Key: {'Set (' + DEFAULT_GEMINI_API_KEY[:6] + '...' + DEFAULT_GEMINI_API_KEY[-4:] + ')' if DEFAULT_GEMINI_API_KEY else 'Not set'}")
print(f"🔑 Groq Key:   {'Set (' + DEFAULT_GROQ_API_KEY[:6] + '...' + DEFAULT_GROQ_API_KEY[-4:] + ')' if DEFAULT_GROQ_API_KEY else 'Not set'}")
print(f"🎞️ FFmpeg: {shutil.which('ffmpeg') or 'will install at startup'} | FFprobe: {shutil.which('ffprobe') or 'will install at startup'}")
print(f"📁 Workspace: {WORK_DIR}")
