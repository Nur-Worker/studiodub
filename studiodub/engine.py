
# ---------------------------------------------------------------------------
# Namespace bridge.  This app used to live in one notebook.  The code below is
# unchanged and still uses the names that the earlier files defined, so we copy
# those names into this module first.
# ---------------------------------------------------------------------------
import studiodub.config as _prev_config
import studiodub.envsetup as _prev_envsetup
import studiodub.utils as _prev_utils
globals().update({_k: _v for _k, _v in vars(_prev_config).items() if not _k.startswith('__')})
globals().update({_k: _v for _k, _v in vars(_prev_envsetup).items() if not _k.startswith('__')})
globals().update({_k: _v for _k, _v in vars(_prev_utils).items() if not _k.startswith('__')})

# @title 🎙️ Cell 4: Fixed Dual-GPU VoxCPM2, Edge TTS Actors, T4-Safe Whisper, Smart Timing & Save-as-ZIP
import os
import re
import sys
import gc
import json
import time
import glob
import math
import shutil
import random
import asyncio
import zipfile
import inspect
import textwrap
import threading
import subprocess
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import soundfile as sf
import torch
from huggingface_hub import snapshot_download

_WARM_VOXCPM_MODEL = None
_WARM_MODEL_DIR = None
_WARM_DEVICE_STR = "cpu"
_EDGE_VOICES_CACHE: Optional[List[Dict[str, str]]] = None
_MODEL_DOWNLOAD_LOCK = threading.Lock()
_PREFETCH_STATE: Dict[str, Any] = {"status": "idle", "note": "Checking VoxCPM2...", "started": False}

# ============================================================
# BUILT-IN VOXCPM2 VOICE DESIGN PRESETS (ZERO REFERENCE AUDIO NEEDED!)
# ============================================================
# Note: VoxCPM2 has NO static hardcoded speaker ID list — it generates voices via
# natural-language design prompts or cloning reference audio. These curated presets
# give you instant, consistent studio actors out of the box on T4 GPU!
VOXCPM2_BUILTIN_PRESETS: Dict[str, Dict[str, Any]] = {
    "Alex — Tech Creator (Male, Clear)": {
        "prompt": "a young adult male tech creator with a clear, confident, friendly voice and crisp articulation",
        "seed": 1024,
        "gender": "Male",
        "lang": "Multilingual",
    },
    "Maya — Studio Narrator (Female, Warm)": {
        "prompt": "a young woman narrator with a warm, clear, natural, welcoming voice and smooth pace",
        "seed": 2048,
        "gender": "Female",
        "lang": "Multilingual",
    },
    "David — Documentary Deep (Male, Calm)": {
        "prompt": "a mature male documentary narrator with a deep, calm, authoritative, well-paced voice",
        "seed": 3072,
        "gender": "Male",
        "lang": "Multilingual",
    },
    "Sofia — Podcast Host (Female, Bright)": {
        "prompt": "a friendly adult female podcast host with a bright, conversational, expressive voice",
        "seed": 4096,
        "gender": "Female",
        "lang": "Multilingual",
    },
    "Rayan — Energetic Reviewer (Male, Upbeat)": {
        "prompt": "an energetic young male product reviewer with an upbeat, lively, clear voice",
        "seed": 5120,
        "gender": "Male",
        "lang": "Multilingual",
    },
    "Nadia — Clear Educator (Female, Steady)": {
        "prompt": "a composed female teacher with a crystal-clear, patient, steady, encouraging voice",
        "seed": 6144,
        "gender": "Female",
        "lang": "Multilingual",
    },
    "Bangla Storyteller (Male, Warm)": {
        "prompt": "a warm Bangladeshi male storyteller with a natural, calm, friendly, expressive voice",
        "seed": 7168,
        "gender": "Male",
        "lang": "Bengali",
    },
    "Bangla Educator (Female, Gentle)": {
        "prompt": "a gentle South Asian female educator with a soft, clear, confident voice",
        "seed": 8192,
        "gender": "Female",
        "lang": "Bengali",
    },
}

LANG_TO_EDGE_PREFIX = {
    "English": "en-",
    "Bengali": "bn-",
    "Hindi": "hi-",
    "Spanish": "es-",
    "French": "fr-",
    "German": "de-",
    "Arabic": "ar-",
    "Japanese": "ja-",
    "Portuguese": "pt-",
    "Russian": "ru-",
    "Urdu": "ur-",
}

FALLBACK_EDGE_VOICES = [
    {"ShortName": "en-US-AndrewMultilingualNeural", "Locale": "en-US", "Gender": "Male", "FriendlyName": "Andrew Multilingual (US Male)"},
    {"ShortName": "en-US-AvaMultilingualNeural", "Locale": "en-US", "Gender": "Female", "FriendlyName": "Ava Multilingual (US Female)"},
    {"ShortName": "en-US-BrianMultilingualNeural", "Locale": "en-US", "Gender": "Male", "FriendlyName": "Brian Multilingual (US Male)"},
    {"ShortName": "en-US-EmmaMultilingualNeural", "Locale": "en-US", "Gender": "Female", "FriendlyName": "Emma Multilingual (US Female)"},
    {"ShortName": "en-GB-RyanNeural", "Locale": "en-GB", "Gender": "Male", "FriendlyName": "Ryan (UK Male)"},
    {"ShortName": "en-GB-SoniaNeural", "Locale": "en-GB", "Gender": "Female", "FriendlyName": "Sonia (UK Female)"},
    {"ShortName": "bn-BD-PradeepNeural", "Locale": "bn-BD", "Gender": "Male", "FriendlyName": "Pradeep (Bangla BD Male)"},
    {"ShortName": "bn-BD-NabanitaNeural", "Locale": "bn-BD", "Gender": "Female", "FriendlyName": "Nabanita (Bangla BD Female)"},
    {"ShortName": "bn-IN-BashkarNeural", "Locale": "bn-IN", "Gender": "Male", "FriendlyName": "Bashkar (Bangla IN Male)"},
    {"ShortName": "bn-IN-TanishaaNeural", "Locale": "bn-IN", "Gender": "Female", "FriendlyName": "Tanishaa (Bangla IN Female)"},
    {"ShortName": "hi-IN-MadhurNeural", "Locale": "hi-IN", "Gender": "Male", "FriendlyName": "Madhur (Hindi Male)"},
    {"ShortName": "hi-IN-SwaraNeural", "Locale": "hi-IN", "Gender": "Female", "FriendlyName": "Swara (Hindi Female)"},
]


def flush_gpu_memory():
    global _WARM_VOXCPM_MODEL
    if _WARM_VOXCPM_MODEL is not None:
        try:
            del _WARM_VOXCPM_MODEL
        except Exception:
            pass
        _WARM_VOXCPM_MODEL = None
    gc.collect()
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            with torch.cuda.device(i):
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()


def _detect_model_runtime_info(model) -> str:
    """Reports the REAL torch device & allocated VRAM of a loaded model."""
    dev = "unknown"
    try:
        tts_mod = getattr(model, "tts_model", None) or model
        if hasattr(tts_mod, "parameters"):
            p = next(tts_mod.parameters(), None)
            if p is not None:
                dev = f"{p.device} ({p.dtype})"
    except Exception:
        pass
    vram_txt = ""
    if torch.cuda.is_available():
        try:
            alloc = torch.cuda.memory_allocated(0) / (1024 ** 3)
            vram_txt = f" | VRAM: {alloc:.2f} GB"
        except Exception:
            pass
    return f"{dev}{vram_txt}"


def _resolve_generate_params(model) -> Tuple[set, bool]:
    """
    CRITICAL v3 FIX for: `VoxCPM._generate() missing 1 required positional argument: 'text'`
    VoxCPM.generate wraps self._generate(*args, **kwargs). Calling inspect.signature(model.generate)
    alone returns only (*args, **kwargs), causing v2 to strip EVERY argument including 'text'!
    """
    params = set()
    has_var_kw = False
    for fn_name in ("generate", "_generate"):
        fn = getattr(model, fn_name, None)
        if not callable(fn):
            continue
        try:
            sig = inspect.signature(fn)
            for pname, p in sig.parameters.items():
                if p.kind == inspect.Parameter.VAR_KEYWORD:
                    has_var_kw = True
                elif p.kind != inspect.Parameter.VAR_POSITIONAL and pname != "self":
                    params.add(pname)
        except Exception:
            continue
    return params, has_var_kw


# ============================================================
# EDGE TTS OFFICIAL VOICE ACTOR AUTO-FETCH (FREE & ZERO GPU)
# ============================================================
def _run_async(coro):
    try:
        return asyncio.run(coro)
    except RuntimeError:
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(coro)
        finally:
            loop.close()


def fetch_edge_tts_voices(force_refresh: bool = False) -> List[Dict[str, str]]:
    global _EDGE_VOICES_CACHE
    if _EDGE_VOICES_CACHE and not force_refresh:
        return _EDGE_VOICES_CACHE
    if not force_refresh and os.path.exists(EDGE_VOICES_CACHE_FILE):
        try:
            with open(EDGE_VOICES_CACHE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list) and len(data) >= 10:
                _EDGE_VOICES_CACHE = data
                return data
        except Exception:
            pass
    try:
        import edge_tts
        raw_voices = _run_async(edge_tts.list_voices())
        cleaned = []
        for v in raw_voices:
            sn = v.get("ShortName", "")
            loc = v.get("Locale", "")
            gen = v.get("Gender", "")
            fn = v.get("FriendlyName") or sn
            if sn:
                cleaned.append({"ShortName": sn, "Locale": loc, "Gender": gen, "FriendlyName": fn})
        if cleaned:
            _EDGE_VOICES_CACHE = cleaned
            with open(EDGE_VOICES_CACHE_FILE, "w", encoding="utf-8") as f:
                json.dump(cleaned, f, ensure_ascii=False)
            return cleaned
    except Exception:
        pass
    _EDGE_VOICES_CACHE = list(FALLBACK_EDGE_VOICES)
    return _EDGE_VOICES_CACHE


def get_voice_actor_choices(tts_engine: str, target_lang: str) -> List[str]:
    saved = [f"Saved Profile: {n}" for n in list_saved_voice_profiles()]
    if "Edge TTS" in (tts_engine or ""):
        prefix = LANG_TO_EDGE_PREFIX.get(target_lang, "en-")
        all_v = fetch_edge_tts_voices()
        matched = [v for v in all_v if v.get("Locale", "").lower().startswith(prefix.lower())]
        if not matched:
            matched = all_v[:30]
        # Prefer Multilingual voices at the top for natural dubbing
        matched.sort(key=lambda v: (0 if "Multilingual" in v["ShortName"] else 1, v["Locale"], v["ShortName"]))
        return [f"{v['ShortName']} ({v['Gender']}, {v['Locale']})" for v in matched[:60]]
    # VoxCPM2: Saved Voice Lab Profiles + Built-in Presets + Random + Clone
    builtins = [f"AI Preset: {k}" for k in VOXCPM2_BUILTIN_PRESETS.keys()]
    return [
        "Clone from Uploaded Video (Auto Best 11s)",
        "Random AI Voice (Unique Seed Every Time)",
        *saved,
        *builtins,
    ]


# ============================================================
# STUDIO VOICE CLEANER & VOICE PROFILE LIBRARY (CLONE + DESIGN)
# ============================================================
def clean_reference_voice_studio(raw_audio_path: str, out_wav_path: str, apply_studio_polish: bool = True) -> str:
    """
    Studio cleanup + trailing fade-out (prevents VoxCPM2 community bug where tail of
    reference audio leaks as a 'chirp'/click at the start of generated clips!).
    """
    if not raw_audio_path or not os.path.exists(raw_audio_path) or os.path.getsize(raw_audio_path) < 1000:
        return ""
    base_af = (
        "highpass=f=80,lowpass=f=11000,afftdn=nf=-25,"
        "silenceremove=stop_periods=-1:stop_duration=0.4:stop_threshold=-45dB,"
        "loudnorm=I=-16:TP=-1.5:LRA=9"
        if apply_studio_polish
        else "loudnorm=I=-16:TP=-1.5:LRA=9"
    )
    tmp_p = out_wav_path + ".tmp.wav"
    subprocess.check_call([
        "ffmpeg", "-y", "-v", "error", "-i", raw_audio_path,
        "-t", "12", "-af", base_af, "-ac", "1", "-ar", "24000", tmp_p,
    ])
    data, sr = sf.read(tmp_p, dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    # Guard against over-aggressive silence trimming on quiet laptop microphones
    if apply_studio_polish and (len(data) / max(1, sr)) < 1.5:
        try:
            orig_dur = float(sf.info(raw_audio_path).duration)
        except Exception:
            orig_dur = 0.0
        if orig_dur >= 2.0:
            subprocess.check_call([
                "ffmpeg", "-y", "-v", "error", "-i", raw_audio_path,
                "-t", "12", "-af", "highpass=f=80,lowpass=f=11000,loudnorm=I=-16:TP=-1.5:LRA=9",
                "-ac", "1", "-ar", "24000", tmp_p,
            ])
            data, sr = sf.read(tmp_p, dtype="float32")
            if data.ndim > 1:
                data = data.mean(axis=1)
    # Tiny 60ms fade-in/out to kill prefix chirp artifacts
    fade_n = min(int(0.06 * sr), len(data) // 6)
    if fade_n > 1:
        data[:fade_n] *= np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
        data[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)
    sf.write(out_wav_path, data, sr)
    os.remove(tmp_p)
    return out_wav_path


def auto_extract_best_voice_sample(source_wav: str, out_path: str, target_sec: float = 11.0, apply_studio_polish: bool = True) -> Tuple[str, str]:
    data, sr = sf.read(source_wav, dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    total_dur = len(data) / max(1, sr)
    if total_dur < 1.0:
        return "", "Source audio too short for voice extraction."
    if total_dur <= target_sec + 1.0:
        best_start, win_dur = 0.0, max(2.5, total_dur)
    else:
        step = sr
        win_frames = int(target_sec * sr)
        best_score, best_start = -1e9, 0.0
        start_scan = 2 if total_dur > 25 else 0
        max_scan = min(int(total_dur - target_sec), 180)
        for sec in range(start_scan, max(start_scan + 1, max_scan), 1):
            seg = data[sec * step : sec * step + win_frames]
            if len(seg) < sr * 4:
                continue
            sub_n = sr // 2
            sub_rms = [float(np.sqrt(np.mean(seg[j : j + sub_n] ** 2))) for j in range(0, len(seg) - sub_n, sub_n)]
            if not sub_rms:
                continue
            active_ratio = sum(1 for r in sub_rms if r > 0.015) / len(sub_rms)
            mean_rms = float(np.mean(sub_rms))
            peak = float(np.max(np.abs(seg)))
            clip_penalty = 0.5 if peak > 0.98 else 0.0
            score = active_ratio * 2.0 + min(mean_rms * 5.0, 0.8) - clip_penalty
            if score > best_score:
                best_score = score
                best_start = float(sec)
        win_dur = target_sec

    raw_slice = os.path.join(PROJECT_DIR, "auto_ref_raw.wav")
    subprocess.check_call([
        "ffmpeg", "-y", "-v", "error", "-ss", f"{best_start:.2f}", "-t", f"{win_dur:.2f}",
        "-i", source_wav, "-ac", "1", "-ar", "24000", raw_slice,
    ])
    clean_reference_voice_studio(raw_slice, out_path, apply_studio_polish=apply_studio_polish)
    return out_path, f"Auto-extracted cleanest `{win_dur:.1f}s` sample from `{best_start:.1f}s–{best_start+win_dur:.1f}s`"


def _voice_profile_roots() -> List[str]:
    roots = [VOICE_PROFILES_DIR]
    if os.path.exists("/kaggle/input"):
        for meta_f in glob.glob("/kaggle/input/**/voice_profile.json", recursive=True):
            roots.append(os.path.dirname(os.path.dirname(meta_f)))
    return roots


def list_saved_voice_profiles() -> List[str]:
    profiles, seen = [], set()
    for root in _voice_profile_roots():
        if not os.path.isdir(root):
            continue
        for entry in sorted(os.listdir(root)):
            pdir = os.path.join(root, entry)
            mf = os.path.join(pdir, "voice_profile.json")
            if os.path.isfile(mf) and entry not in seen:
                seen.add(entry)
                profiles.append(entry)
    return profiles


def resolve_voice_profile(profile_name: str) -> Optional[Dict[str, Any]]:
    if not profile_name:
        return None
    candidates = [os.path.join(VOICE_PROFILES_DIR, profile_name)]
    if os.path.exists("/kaggle/input"):
        for meta_f in glob.glob(f"/kaggle/input/**/{profile_name}/voice_profile.json", recursive=True):
            candidates.append(os.path.dirname(meta_f))
    for pdir in candidates:
        mf = os.path.join(pdir, "voice_profile.json")
        if os.path.isfile(mf):
            with open(mf, "r", encoding="utf-8") as f:
                meta = json.load(f)
            wf = os.path.join(pdir, "reference.wav")
            meta["wav_path"] = wf if os.path.isfile(wf) else ""
            meta.setdefault("mode", "clone" if meta["wav_path"] else "design")
            return meta
    return None


def save_voice_profile(
    profile_name: str,
    mode: str = "clone",
    ref_wav_path: str = "",
    design_prompt: str = "",
    base_seed: int = 42,
    cfg_value: float = 2.0,
    pro_boost: bool = True,
) -> Tuple[str, str]:
    safe_name = re.sub(r"[^a-zA-Z0-9_\-]", "_", (profile_name or "My_Pro_Voice").strip()) or "My_Pro_Voice"
    pdir = os.path.join(VOICE_PROFILES_DIR, safe_name)
    os.makedirs(pdir, exist_ok=True)
    has_ref = False
    dst_wav = os.path.join(pdir, "reference.wav")
    if mode == "clone" and ref_wav_path and os.path.exists(ref_wav_path):
        clean_reference_voice_studio(ref_wav_path, dst_wav, apply_studio_polish=True)
        has_ref = os.path.isfile(dst_wav)
    meta = {
        "name": safe_name,
        "mode": "clone" if has_ref else "design",
        "design_prompt": (design_prompt or "").strip(),
        "base_seed": int(base_seed),
        "cfg_value": float(cfg_value),
        "pro_delivery_boost": bool(pro_boost),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    meta_path = os.path.join(pdir, "voice_profile.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    pack_zip = os.path.join(EXPORTS_DIR, f"{safe_name}.voicepack.zip")
    with zipfile.ZipFile(pack_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(meta_path, arcname="voice_profile.json")
        if has_ref:
            zf.write(dst_wav, arcname="reference.wav")
    return safe_name, pack_zip


def delete_voice_profile(profile_name: str) -> bool:
    pdir = os.path.join(VOICE_PROFILES_DIR, re.sub(r"[^a-zA-Z0-9_\-]", "_", profile_name or ""))
    if os.path.isdir(pdir):
        shutil.rmtree(pdir, ignore_errors=True)
        return True
    return False


def export_all_voices_backup_zip() -> str:
    backup_zip = os.path.join(EXPORTS_DIR, "StudioDub_All_Voices_Backup.zip")
    count = 0
    with zipfile.ZipFile(backup_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in list_saved_voice_profiles():
            prof = resolve_voice_profile(name)
            if not prof:
                continue
            meta_copy = {k: v for k, v in prof.items() if k != "wav_path"}
            zf.writestr(f"{name}/voice_profile.json", json.dumps(meta_copy, indent=2))
            if prof.get("wav_path") and os.path.isfile(prof["wav_path"]):
                zf.write(prof["wav_path"], arcname=f"{name}/reference.wav")
            count += 1
    return backup_zip if count > 0 else ""


def import_voice_profile_zip(zip_file_path: str) -> Tuple[List[str], str]:
    """Hardened zip importer (guards against path traversal & oversized bombs)."""
    imported = []
    max_single_bytes = 25 * 1024 * 1024
    with zipfile.ZipFile(zip_file_path, "r") as zf:
        infos = zf.infolist()
        for info in infos:
            if info.file_size > max_single_bytes:
                raise ValueError(f"Zip entry too large: {info.filename}")
            norm = info.filename.replace("\\", "/")
            if norm.startswith("/") or ".." in norm.split("/"):
                raise ValueError(f"Unsafe zip path blocked: {info.filename}")
        names = [i.filename.replace("\\", "/") for i in infos]
        if "voice_profile.json" in names:
            meta = json.loads(zf.read("voice_profile.json").decode("utf-8"))
            safe_name = re.sub(r"[^a-zA-Z0-9_\-]", "_", meta.get("name", "Imported_Voice")) or "Imported_Voice"
            pdir = os.path.join(VOICE_PROFILES_DIR, safe_name)
            os.makedirs(pdir, exist_ok=True)
            with open(os.path.join(pdir, "voice_profile.json"), "w", encoding="utf-8") as mf:
                json.dump(meta, mf, indent=2)
            if "reference.wav" in names:
                with open(os.path.join(pdir, "reference.wav"), "wb") as wf:
                    wf.write(zf.read("reference.wav"))
            imported.append(safe_name)
        else:
            # Backup bundle containing <name>/voice_profile.json
            for n in names:
                if n.endswith("/voice_profile.json"):
                    folder = n.rsplit("/", 1)[0]
                    meta = json.loads(zf.read(n).decode("utf-8"))
                    safe_name = re.sub(r"[^a-zA-Z0-9_\-]", "_", meta.get("name") or folder) or "Imported_Voice"
                    pdir = os.path.join(VOICE_PROFILES_DIR, safe_name)
                    os.makedirs(pdir, exist_ok=True)
                    with open(os.path.join(pdir, "voice_profile.json"), "w", encoding="utf-8") as mf:
                        json.dump(meta, mf, indent=2)
                    wav_member = f"{folder}/reference.wav"
                    if wav_member in names:
                        with open(os.path.join(pdir, "reference.wav"), "wb") as wf:
                            wf.write(zf.read(wav_member))
                    imported.append(safe_name)
    if not imported:
        raise ValueError("No valid voice_profile.json found inside ZIP.")
    return imported, f"✅ Imported **{len(imported)} voice(s)**: `{', '.join(imported)}`"


# ============================================================
# VOXCPM2 MODEL LOADER & FIXED DUAL-GPU ENGINE
# ============================================================
_HF_STATE = {"token": None, "checked": False, "note": ""}


def _hf_get_token() -> Optional[str]:
    """Finds a Hugging Face token so model downloads are authenticated (no rate-limit error).

    Order: HF_TOKEN environment variable, then Kaggle Secret named HF_TOKEN.
    Add the secret once: Notebook menu -> Add-ons -> Secrets -> HF_TOKEN.
    """
    if _HF_STATE["checked"]:
        return _HF_STATE["token"]
    _HF_STATE["checked"] = True
    tok = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    if not tok:
        try:
            from kaggle_secrets import UserSecretsClient
            _us = UserSecretsClient()
            for key in ("HF_TOKEN", "HUGGINGFACE_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_KEY"):
                try:
                    val = (_us.get_secret(key) or "").strip()
                except Exception:
                    val = ""
                if val:
                    tok = val
                    break
        except Exception:
            pass
    if tok:
        os.environ["HF_TOKEN"] = tok
        os.environ["HUGGING_FACE_HUB_TOKEN"] = tok
        try:
            from huggingface_hub import login as _hf_login
            _hf_login(token=tok, add_to_git_credential=False)
        except Exception:
            pass
        _HF_STATE["note"] = "auth"
        print("\U0001f511 Hugging Face token found (Kaggle Secret) - model download is authenticated.")
    else:
        _HF_STATE["note"] = "anon"
        print("\u2139\ufe0f No HF token found. Anonymous download works but can hit a rate limit.")
    _HF_STATE["token"] = tok or None
    return _HF_STATE["token"]


def _snapshot_download_retry(repo_id: str, local_dir: str, tries: int = 4) -> str:
    """Downloads a HF repo with a token and automatic retries on rate-limit / network errors."""
    last_err = None
    token = _hf_get_token()
    for attempt in range(1, tries + 1):
        try:
            print(f"\u2b07\ufe0f Downloading {repo_id} (attempt {attempt}/{tries})...")
            return snapshot_download(repo_id=repo_id, local_dir=local_dir, token=token, max_workers=8)
        except TypeError:
            return snapshot_download(repo_id=repo_id, local_dir=local_dir)
        except Exception as e:
            last_err = e
            wait_s = min(60, 8 * attempt)
            print(f"⚠️ HF download attempt {attempt}/{tries} failed: {str(e)[:140]}")
            if attempt < tries:
                print(f"   Retrying in {wait_s}s...")
                time.sleep(wait_s)
    raise RuntimeError(
        "Hugging Face download failed. If this is a rate limit, add your token once: "
        "notebook menu -> Add-ons -> Secrets -> name HF_TOKEN, value = your HF read token. "
        f"Last error: {last_err}"
    )


def find_or_download_voxcpm2(custom_dir: str = "") -> str:
    """Thread-safe: if background prefetch is already downloading VoxCPM2, waits cleanly instead of double-downloading."""
    with _MODEL_DOWNLOAD_LOCK:
        candidates = []
        if custom_dir and os.path.isdir(custom_dir):
            candidates.append(custom_dir)
        if os.path.exists("/kaggle/input"):
            for cfg in glob.glob("/kaggle/input/**/config.json", recursive=True):
                parent = os.path.dirname(cfg)
                if "voxcpm" in parent.lower():
                    candidates.append(parent)
        source_dir = next((c for c in candidates if os.path.exists(os.path.join(c, "config.json"))), None)

        if source_dir and os.path.abspath(source_dir) != os.path.abspath(MODEL_CACHE_DIR):
            os.makedirs(MODEL_CACHE_DIR, exist_ok=True)
            for fname in os.listdir(source_dir):
                src_f = os.path.join(source_dir, fname)
                dst_f = os.path.join(MODEL_CACHE_DIR, fname)
                if fname == "config.json":
                    shutil.copy2(src_f, dst_f)
                elif not os.path.exists(dst_f):
                    try:
                        os.symlink(src_f, dst_f)
                    except Exception:
                        (shutil.copytree(src_f, dst_f, dirs_exist_ok=True) if os.path.isdir(src_f) else shutil.copy2(src_f, dst_f))
        elif not os.path.exists(os.path.join(MODEL_CACHE_DIR, "config.json")):
            _snapshot_download_retry("openbmb/VoxCPM2", MODEL_CACHE_DIR)

        # T4 Turing float16 patch (prevents bfloat16 mid-generate crash!)
        if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] < 8:
            cfg_path = os.path.join(MODEL_CACHE_DIR, "config.json")
            if os.path.exists(cfg_path):
                with open(cfg_path, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
                if cfg.get("dtype") != "float16":
                    shutil.copy2(cfg_path, cfg_path + ".orig") if not os.path.exists(cfg_path + ".orig") else None
                    cfg["dtype"] = "float16"
                    with open(cfg_path, "w", encoding="utf-8") as f:
                        json.dump(cfg, f, indent=2)
        return MODEL_CACHE_DIR


def start_background_model_prefetch():
    """Downloads VoxCPM2 + caches Edge TTS actor list in a daemon thread right when the notebook launches."""
    if _PREFETCH_STATE.get("started"):
        return
    _PREFETCH_STATE["started"] = True
    if os.path.exists(os.path.join(MODEL_CACHE_DIR, "config.json")):
        _PREFETCH_STATE["status"] = "ready"
        _PREFETCH_STATE["note"] = "VoxCPM2 Ready (cached)"
    else:
        _PREFETCH_STATE["status"] = "downloading"
        _PREFETCH_STATE["note"] = "Downloading VoxCPM2 in background..."

    def _worker():
        try:
            # 1) Cache official Edge TTS voice actors (takes ~1s)
            try:
                fetch_edge_tts_voices()
            except Exception:
                pass
            # 2) Download / prepare VoxCPM2 model silently (thread-locked)
            find_or_download_voxcpm2("")
            _PREFETCH_STATE["status"] = "ready"
            _PREFETCH_STATE["note"] = "VoxCPM2 Ready"
            print("✅ [Background Prefetch] VoxCPM2 & Edge TTS voices are ready!")
        except Exception as e:
            _PREFETCH_STATE["status"] = "error"
            _PREFETCH_STATE["note"] = f"Download retry on first use ({str(e)[:40]})"
            print(f"⚠️ [Background Prefetch] Notice: {e}")

    threading.Thread(target=_worker, daemon=True, name="StudioDubPrefetch").start()


def get_prefetch_badge_html() -> str:
    st = _PREFETCH_STATE.get("status", "idle")
    if st == "ready" or os.path.exists(os.path.join(MODEL_CACHE_DIR, "config.json")):
        return '<span class="hw-pill-ok">● VoxCPM2 Ready</span>'
    if st == "downloading":
        return '<span class="hw-pill-warn">↓ Downloading VoxCPM2...</span>'
    if st == "error":
        return '<span class="hw-pill-bad">! Model Retry Pending</span>'
    return '<span class="hw-pill-warn">● Checking Model...</span>'


def _safe_load_voxcpm(model_dir: str, preferred_device: str = "auto"):
    from voxcpm import VoxCPM
    sig = inspect.signature(VoxCPM.from_pretrained)
    kwargs = {}
    if preferred_device == "auto":
        target_dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    else:
        target_dev = preferred_device
    if "device" in sig.parameters:
        kwargs["device"] = target_dev
    if "load_denoiser" in sig.parameters:
        kwargs["load_denoiser"] = False
    if "optimize" in sig.parameters:
        is_ampere_plus = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
        kwargs["optimize"] = bool(is_ampere_plus)
    if "local_files_only" in sig.parameters:
        kwargs["local_files_only"] = True
    model = VoxCPM.from_pretrained(model_dir, **kwargs)
    return model, _detect_model_runtime_info(model)


def _validate_wav_quality(wav: np.ndarray, sr: int, text: str) -> Tuple[bool, str]:
    """Catches known VoxCPM2 community bugs: NaN/Inf, silent 0.16s WAV, pure static, or EOS runaway."""
    if wav.size < int(0.12 * sr):
        return False, "Audio too short / blank"
    if not np.isfinite(wav).all():
        return False, "NaN/Inf audio detected"
    rms = float(np.sqrt(np.mean(wav ** 2)))
    if rms < 0.002:
        return False, "Silent audio generated"
    dur = wav.size / sr
    n_words = max(1, len(text.split()))
    max_sane_dur = max(10.0, n_words * 1.4 + 4.0)
    if dur > max_sane_dur:
        return False, f"Runaway EOS duration ({dur:.1f}s > {max_sane_dur:.1f}s)"
    return True, ""


def _safe_generate_clip(
    model,
    text: str,
    emotion: str,
    design_prompt: str,
    ref_wav_path: str,
    ref_text: str,
    use_controllable_mode: bool,
    pro_delivery_boost: bool,
    cfg_value: float,
    inference_timesteps: int,
    seed: int,
    out_wav_path: str,
    speed: float = 1.0,
) -> float:
    clean_text = (text or "").strip()
    if not clean_text:
        raise ValueError("Empty text")

    valid_params, _ = _resolve_generate_params(model)
    sr = int(getattr(getattr(model, "tts_model", None), "sample_rate", 48000))
    emo_clean = (emotion or "clear, natural, conversational tone").strip().strip("()")
    if design_prompt and not (ref_wav_path and os.path.exists(ref_wav_path)):
        style_tag = f"{design_prompt.strip()}, {emo_clean}"
        final_text = f"({style_tag}){clean_text}"
    elif use_controllable_mode:
        style_tag = (
            f"clear confident fluent studio delivery, {emo_clean}"
            if (pro_delivery_boost and "confident" not in emo_clean.lower() and "studio" not in emo_clean.lower())
            else emo_clean
        )
        final_text = f"({style_tag}){clean_text}"
    else:
        final_text = clean_text

    last_err = ""
    for attempt in range(2):
        cur_seed = int(seed) + attempt * 137
        torch.manual_seed(cur_seed)
        np.random.seed(cur_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(cur_seed)

        kwargs: Dict[str, Any] = {
            "text": final_text,
            "cfg_value": float(cfg_value),
            "inference_timesteps": int(inference_timesteps),
        }
        if "seed" in valid_params:
            kwargs["seed"] = cur_seed
        if "retry_badcase" in valid_params:
            kwargs["retry_badcase"] = True

        if ref_wav_path and os.path.exists(ref_wav_path) and os.path.getsize(ref_wav_path) > 1000:
            if use_controllable_mode or not (ref_text and ref_text.strip()):
                if "reference_wav_path" in valid_params:
                    kwargs["reference_wav_path"] = ref_wav_path
                elif "prompt_wav_path" in valid_params:
                    kwargs["prompt_wav_path"] = ref_wav_path
            else:
                # Isolated clean ultimate cloning (avoid conflicting dual params if not needed)
                if "prompt_wav_path" in valid_params:
                    kwargs["prompt_wav_path"] = ref_wav_path
                if "prompt_text" in valid_params:
                    kwargs["prompt_text"] = ref_text.strip()

        # ALWAYS preserve required 'text' parameter even if signature inspection fails!
        if valid_params:
            kwargs = {k: v for k, v in kwargs.items() if (k in valid_params or k == "text")}

        wav = model.generate(**kwargs)
        if hasattr(wav, "detach"):
            wav = wav.detach().cpu().numpy()
        wav = np.asarray(wav, dtype=np.float32).squeeze()

        ok, reason = _validate_wav_quality(wav, sr, clean_text)
        if ok:
            raw_tmp = out_wav_path + ".raw.wav"
            sf.write(raw_tmp, wav, sr)
            spd = float(speed or 1.0)
            if abs(spd - 1.0) > 0.01:
                spd = max(0.75, min(1.30, spd))
                subprocess.check_call([
                    "ffmpeg", "-y", "-v", "error", "-i", raw_tmp,
                    "-filter:a", f"atempo={spd:.3f}", "-ar", str(sr), out_wav_path,
                ])
                os.remove(raw_tmp)
            else:
                os.replace(raw_tmp, out_wav_path)
            return round(float(sf.info(out_wav_path).duration), 3)
        last_err = reason
    raise RuntimeError(f"Generated clip failed quality check after retry: {last_err}")


WORKER_SCRIPT_PATH = os.path.join(WORK_DIR, "voxcpm_gpu_worker_v3.py")
WORKER_SCRIPT_CONTENT = textwrap.dedent('''\
    import os, sys, json, inspect, subprocess
    import numpy as np
    import soundfile as sf
    import torch
    from voxcpm import VoxCPM

    job_file = sys.argv[1]
    with open(job_file, "r", encoding="utf-8") as f:
        job = json.load(f)

    model_dir = job["model_dir"]
    tasks = job["tasks"]
    progress_file = job["progress_file"]
    ref_wav = job.get("ref_wav", "")
    ref_text = job.get("ref_text", "")
    design_prompt = job.get("design_prompt", "")
    use_controllable = bool(job.get("use_controllable", True))
    pro_delivery_boost = bool(job.get("pro_delivery_boost", True))
    cfg_value = float(job.get("cfg_value", 2.0))
    steps = int(job.get("steps", 10))

    has_cuda = torch.cuda.is_available()
    target_device = "cuda:0" if has_cuda else "cpu"

    sig_load = inspect.signature(VoxCPM.from_pretrained)
    load_kw = {}
    if "device" in sig_load.parameters:
        load_kw["device"] = target_device
    if "load_denoiser" in sig_load.parameters:
        load_kw["load_denoiser"] = False
    if "optimize" in sig_load.parameters:
        is_ampere = has_cuda and torch.cuda.get_device_capability(0)[0] >= 8
        load_kw["optimize"] = bool(is_ampere)
    if "local_files_only" in sig_load.parameters:
        load_kw["local_files_only"] = True

    model = VoxCPM.from_pretrained(model_dir, **load_kw)

    # Detect REAL runtime device + VRAM
    logical_gpu = job.get("logical_gpu_id", 0)
    actual_dev = f"cuda:{logical_gpu}" if has_cuda else "cpu"
    try:
        tts_mod = getattr(model, "tts_model", None) or model
        p = next(tts_mod.parameters(), None)
        if p is not None:
            dev_str = f"cuda:{logical_gpu}" if (has_cuda and str(p.device).startswith("cuda")) else str(p.device)
            actual_dev = f"{dev_str} ({p.dtype})"
    except Exception:
        pass
    vram_gb = (torch.cuda.memory_allocated(0) / (1024 ** 3)) if has_cuda else 0.0

    # FIXED signature inspection: inspect BOTH generate AND _generate!
    valid_params = set()
    for fn_name in ("generate", "_generate"):
        fn = getattr(model, fn_name, None)
        if callable(fn):
            try:
                for pname, p in inspect.signature(fn).parameters.items():
                    if p.kind not in (inspect.Parameter.VAR_KEYWORD, inspect.Parameter.VAR_POSITIONAL) and pname != "self":
                        valid_params.add(pname)
            except Exception:
                pass

    sr = int(getattr(getattr(model, "tts_model", None), "sample_rate", 48000))
    results = {}
    done = 0

    for t in tasks:
        cid = t["id"]
        text = (t.get("translated") or "").strip()
        out_path = t["out_path"]
        if not text:
            results[str(cid)] = {"ok": False, "error": "Empty text", "duration": 0.0}
            done += 1
            continue
        try:
            emo = (t.get("emotion") or "clear, natural, conversational tone").strip().strip("()")
            if design_prompt and not (ref_wav and os.path.exists(ref_wav)):
                final_text = f"({design_prompt}, {emo}){text}"
            elif use_controllable:
                style_tag = f"clear confident fluent studio delivery, {emo}" if (pro_delivery_boost and "confident" not in emo.lower() and "studio" not in emo.lower()) else emo
                final_text = f"({style_tag}){text}"
            else:
                final_text = text

            last_err = ""
            saved_ok = False
            dur = 0.0
            for attempt in range(2):
                seed = int(t.get("seed", 42)) + attempt * 137
                torch.manual_seed(seed)
                np.random.seed(seed)
                if has_cuda:
                    torch.cuda.manual_seed_all(seed)

                kw = {"text": final_text, "cfg_value": cfg_value, "inference_timesteps": steps}
                if "seed" in valid_params:
                    kw["seed"] = seed
                if "retry_badcase" in valid_params:
                    kw["retry_badcase"] = True

                if ref_wav and os.path.exists(ref_wav) and os.path.getsize(ref_wav) > 1000:
                    if use_controllable or not (ref_text and ref_text.strip()):
                        if "reference_wav_path" in valid_params:
                            kw["reference_wav_path"] = ref_wav
                        elif "prompt_wav_path" in valid_params:
                            kw["prompt_wav_path"] = ref_wav
                    else:
                        if "prompt_wav_path" in valid_params:
                            kw["prompt_wav_path"] = ref_wav
                        if "prompt_text" in valid_params:
                            kw["prompt_text"] = ref_text.strip()

                if valid_params:
                    kw = {k: v for k, v in kw.items() if (k in valid_params or k == "text")}

                wav = model.generate(**kw)
                if hasattr(wav, "detach"):
                    wav = wav.detach().cpu().numpy()
                wav = np.asarray(wav, dtype=np.float32).squeeze()

                max_sane = max(10.0, max(1, len(text.split())) * 1.4 + 4.0)
                if wav.size < int(0.12 * sr):
                    last_err = "Blank audio"
                    continue
                if not np.isfinite(wav).all():
                    last_err = "NaN/Inf audio"
                    continue
                if float(np.sqrt(np.mean(wav ** 2))) < 0.002:
                    last_err = "Silent audio"
                    continue
                if (wav.size / sr) > max_sane:
                    last_err = f"Runaway EOS ({wav.size / sr:.1f}s)"
                    continue

                raw_tmp = out_path + ".raw.wav"
                sf.write(raw_tmp, wav, sr)
                spd = float(t.get("speed", 1.0) or 1.0)
                if abs(spd - 1.0) > 0.01:
                    spd = max(0.75, min(1.30, spd))
                    subprocess.check_call(["ffmpeg", "-y", "-v", "error", "-i", raw_tmp, "-filter:a", f"atempo={spd:.3f}", "-ar", str(sr), out_path])
                    os.remove(raw_tmp)
                else:
                    os.replace(raw_tmp, out_path)
                dur = round(float(sf.info(out_path).duration), 3)
                saved_ok = True
                break

            if saved_ok:
                results[str(cid)] = {"ok": True, "duration": dur, "path": out_path}
            else:
                results[str(cid)] = {"ok": False, "error": last_err, "duration": 0.0}
        except Exception as e:
            results[str(cid)] = {"ok": False, "error": str(e)[:220], "duration": 0.0}

        done += 1
        with open(progress_file, "w", encoding="utf-8") as pf:
            json.dump({"done": done, "total": len(tasks), "device": actual_dev, "vram_gb": round(vram_gb, 2), "results": results}, pf)

    with open(progress_file, "w", encoding="utf-8") as pf:
        json.dump({"done": len(tasks), "total": len(tasks), "finished": True, "device": actual_dev, "vram_gb": round(vram_gb, 2), "results": results}, pf)
''')

with open(WORKER_SCRIPT_PATH, "w", encoding="utf-8") as _wf:
    _wf.write(WORKER_SCRIPT_CONTENT)


def dub_all_clips_voxcpm(
    segments: list,
    ref_wav_path: str = "",
    ref_text: str = "",
    design_prompt: str = "",
    use_controllable: bool = True,
    pro_delivery_boost: bool = True,
    studio_clean_ref: bool = True,
    base_seed: int = 42,
    cfg_value: float = 2.0,
    steps: int = 10,
    use_dual_gpu: bool = True,
    custom_model_dir: str = "",
    progress_cb=None,
) -> Tuple[list, str]:
    flush_gpu_memory()
    model_dir = find_or_download_voxcpm2(custom_model_dir)
    os.makedirs(CLIPS_DIR, exist_ok=True)
    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    num_workers = 2 if (use_dual_gpu and gpu_count >= 2 and len(segments) >= 2) else 1

    clean_ref = ""
    if ref_wav_path and os.path.exists(ref_wav_path) and os.path.getsize(ref_wav_path) > 1000:
        clean_ref = os.path.join(PROJECT_DIR, "reference_voice_active.wav")
        clean_reference_voice_studio(ref_wav_path, clean_ref, apply_studio_polish=studio_clean_ref)

    worker_tasks = [[] for _ in range(num_workers)]
    for idx, seg in enumerate(segments):
        ver = int(seg.get("version", 1))
        out_path = os.path.join(CLIPS_DIR, f"clip_{int(seg['id']):04d}_v{ver}.wav")
        worker_tasks[idx % num_workers].append({
            "id": int(seg["id"]),
            "translated": seg.get("translated", ""),
            "emotion": seg.get("emotion", VOXCPM2_OFFICIAL_EMOTIONS[0]),
            "seed": int(seg.get("seed", base_seed)),
            "speed": float(seg.get("speed", 1.0)),
            "out_path": out_path,
        })

    procs, prog_files, log_files = [], [], []
    for w_i in range(num_workers):
        job_path = os.path.join(PROJECT_DIR, f"worker_job_{w_i}.json")
        prog_path = os.path.join(PROJECT_DIR, f"worker_prog_{w_i}.json")
        log_path = os.path.join(PROJECT_DIR, f"worker_log_{w_i}.txt")
        if os.path.exists(prog_path):
            os.remove(prog_path)
        with open(job_path, "w", encoding="utf-8") as jf:
            json.dump({
                "model_dir": model_dir,
                "tasks": worker_tasks[w_i],
                "progress_file": prog_path,
                "ref_wav": clean_ref,
                "ref_text": ref_text or "",
                "design_prompt": design_prompt or "",
                "use_controllable": bool(use_controllable),
                "pro_delivery_boost": bool(pro_delivery_boost),
                "cfg_value": float(cfg_value),
                "steps": int(steps),
                "logical_gpu_id": int(w_i),
            }, jf, ensure_ascii=False)
        env = os.environ.copy()
        if gpu_count > 0:
            env["CUDA_VISIBLE_DEVICES"] = str(w_i)
        lf = open(log_path, "w", encoding="utf-8")
        p = subprocess.Popen([sys.executable, WORKER_SCRIPT_PATH, job_path], env=env, stdout=lf, stderr=subprocess.STDOUT)
        procs.append(p)
        prog_files.append(prog_path)
        log_files.append((lf, log_path))

    total = len(segments)
    t0 = time.time()
    hw_label = f"{num_workers}× GPU" if gpu_count > 0 else "CPU ONLY"
    while True:
        done_sum = 0
        for pf in prog_files:
            if os.path.exists(pf):
                try:
                    with open(pf, "r", encoding="utf-8") as f:
                        done_sum += int(json.load(f).get("done", 0))
                except Exception:
                    pass
        alive = any(p.poll() is None for p in procs)
        elapsed = time.time() - t0
        if progress_cb:
            progress_cb(min(0.99, done_sum / max(1, total)), f"VoxCPM2 dubbing {done_sum}/{total} clips on {hw_label} ({elapsed:.0f}s)...")
        if not alive:
            break
        time.sleep(0.8)

    for lf, _ in log_files:
        lf.close()

    merged_results, errors, dev_reports = {}, [], []
    for idx, (p, pf, (_, lp)) in enumerate(zip(procs, prog_files, log_files)):
        if p.returncode != 0:
            with open(lp, "r", encoding="utf-8", errors="ignore") as f:
                tail = f.read()[-500:]
            errors.append(f"Worker {idx} exit {p.returncode}:\n{tail}")
        if os.path.exists(pf):
            with open(pf, "r", encoding="utf-8") as f:
                pdata = json.load(f)
            merged_results.update(pdata.get("results", {}))
            dev_reports.append(f"W{idx}: {pdata.get('device', '?')} ({pdata.get('vram_gb', 0)} GB)")

    ok_count = 0
    for seg in segments:
        r = merged_results.get(str(int(seg["id"])))
        if r and r.get("ok"):
            seg["clip_path"] = r["path"]
            seg["dub_duration"] = r["duration"]
            ok_count += 1
        elif r and not r.get("ok"):
            errors.append(f"Clip #{seg['id']}: {r.get('error')}")

    # AUTO OOM RECOVERY: if parallel 2-GPU workers hit exit -9 / OOM leaving missing clips,
    # flush RAM/VRAM and retry ONLY the missing clips sequentially on 1 GPU worker!
    if ok_count < total and len(procs) > 1:
        missing_segs = [s for s in segments if not (s.get("clip_path") and os.path.exists(s.get("clip_path", "")))]
        if missing_segs:
            flush_gpu_memory()
            if progress_cb:
                progress_cb(0.55, f"OOM safety: retrying {len(missing_segs)} clips on 1 GPU...")
            errors.append(f"Auto-fallback: retrying {len(missing_segs)}/{total} clips sequentially on 1 GPU (low-RAM mode).")
            job_r = os.path.join(PROJECT_DIR, "worker_job_retry.json")
            prog_r = os.path.join(PROJECT_DIR, "worker_prog_retry.json")
            log_r = os.path.join(PROJECT_DIR, "worker_log_retry.txt")
            if os.path.exists(prog_r):
                os.remove(prog_r)
            retry_tasks = []
            for _s in missing_segs:
                _ver = int(_s.get("version", 1))
                retry_tasks.append({
                    "id": int(_s["id"]),
                    "translated": _s.get("translated", ""),
                    "emotion": _s.get("emotion", VOXCPM2_OFFICIAL_EMOTIONS[0]),
                    "seed": int(_s.get("seed", base_seed)),
                    "speed": float(_s.get("speed", 1.0)),
                    "out_path": os.path.join(CLIPS_DIR, f"clip_{int(_s['id']):04d}_v{_ver}.wav"),
                })
            with open(job_r, "w", encoding="utf-8") as jf:
                json.dump({
                    "model_dir": model_dir,
                    "tasks": retry_tasks,
                    "progress_file": prog_r,
                    "ref_wav": clean_ref,
                    "ref_text": ref_text or "",
                    "design_prompt": design_prompt or "",
                    "use_controllable": bool(use_controllable),
                    "pro_delivery_boost": bool(pro_delivery_boost),
                    "cfg_value": float(cfg_value),
                    "steps": int(steps),
                    "logical_gpu_id": 0,
                }, jf, ensure_ascii=False)
            env_r = os.environ.copy()
            if gpu_count > 0:
                env_r["CUDA_VISIBLE_DEVICES"] = "0"
            env_r["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
            with open(log_r, "w", encoding="utf-8") as lf:
                pr = subprocess.run([sys.executable, WORKER_SCRIPT_PATH, job_r], stdout=lf, stderr=subprocess.STDOUT, env=env_r)
            if os.path.exists(prog_r):
                try:
                    with open(prog_r, "r", encoding="utf-8") as rf:
                        rmap = json.load(rf)
                    rres = rmap.get("results", {})
                    for seg in segments:
                        r = rres.get(str(int(seg["id"])))
                        if r and r.get("ok"):
                            seg["clip_path"] = r["path"]
                            seg["dub_duration"] = r["duration"]
                            ok_count += 1
                    dev_reports.append(f"Retry-W0: {rmap.get('device', '?')} ({rmap.get('vram_gb', 0)} GB)")
                except Exception as ex:
                    errors.append(f"Retry parse warning: {ex}")
            if pr.returncode != 0:
                with open(log_r, "r", encoding="utf-8", errors="ignore") as f:
                    errors.append(f"Single-GPU retry exit {pr.returncode}:\n{f.read()[-400:]}")
            ok_count = sum(1 for _s in segments if _s.get("clip_path") and os.path.exists(_s.get("clip_path", "")))

    real_hw = ", ".join(dev_reports) if dev_reports else hw_label
    msg = f"✅ Dubbed **{ok_count}/{total} clips** in **{time.time() - t0:.1f}s** on **`{real_hw}`**."
    if errors:
        msg += "\n⚠️ Warnings/Errors:\n" + "\n".join(errors[:4])
    return segments, msg


def dub_all_clips_edge_tts(segments: list, voice_short_name: str, progress_cb=None) -> Tuple[list, str]:
    import edge_tts
    os.makedirs(CLIPS_DIR, exist_ok=True)
    t0 = time.time()
    ok_count, errors = 0, []

    async def _gen_one(seg):
        txt = (seg.get("translated") or seg.get("bangla") or "").strip()
        if not txt:
            return False, "Empty text"
        ver = int(seg.get("version", 1))
        spd = float(seg.get("speed", 1.0) or 1.0)
        rate_pct = int(round((max(0.75, min(1.30, spd)) - 1.0) * 100))
        rate_str = f"{rate_pct:+d}%"
        mp3_tmp = os.path.join(CLIPS_DIR, f"clip_{int(seg['id']):04d}_v{ver}.mp3")
        wav_out = os.path.join(CLIPS_DIR, f"clip_{int(seg['id']):04d}_v{ver}.wav")
        comm = edge_tts.Communicate(text=txt, voice=voice_short_name, rate=rate_str)
        await comm.save(mp3_tmp)
        subprocess.check_call(["ffmpeg", "-y", "-v", "error", "-i", mp3_tmp, "-ac", "1", "-ar", "48000", wav_out])
        os.remove(mp3_tmp)
        seg["clip_path"] = wav_out
        seg["dub_duration"] = round(float(sf.info(wav_out).duration), 3)
        return True, ""

    for idx, seg in enumerate(segments):
        if progress_cb:
            progress_cb(idx / max(1, len(segments)), f"Edge TTS generating {idx+1}/{len(segments)}...")
        try:
            ok, err = _run_async(_gen_one(seg))
            if ok:
                ok_count += 1
            else:
                errors.append(f"Clip #{seg['id']}: {err}")
        except Exception as e:
            errors.append(f"Clip #{seg['id']}: {str(e)[:120]}")

    msg = f"✅ Dubbed **{ok_count}/{len(segments)} clips** in **{time.time() - t0:.1f}s** using **Edge TTS (`{voice_short_name}`)**."
    if errors:
        msg += "\n⚠️ Errors:\n" + "\n".join(errors[:4])
    return segments, msg


def remake_single_clip_instant(
    seg: dict,
    tts_engine: str,
    edge_voice_name: str,
    ref_wav_path: str,
    ref_text: str,
    design_prompt: str,
    use_controllable: bool,
    pro_delivery_boost: bool,
    studio_clean_ref: bool,
    cfg_value: float,
    steps: int,
    custom_model_dir: str = "",
) -> Tuple[dict, str]:
    global _WARM_VOXCPM_MODEL, _WARM_MODEL_DIR, _WARM_DEVICE_STR
    ver = int(seg.get("version", 1)) + 1
    seg["version"] = ver
    t0 = time.time()

    if "Edge TTS" in (tts_engine or ""):
        _, msg = dub_all_clips_edge_tts([seg], edge_voice_name)
        return seg, f"✅ Clip **#{seg['id']} (v{ver})** remade via Edge TTS in **{time.time() - t0:.1f}s**."

    model_dir = find_or_download_voxcpm2(custom_model_dir)
    if _WARM_VOXCPM_MODEL is None or _WARM_MODEL_DIR != model_dir:
        flush_gpu_memory()
        _WARM_VOXCPM_MODEL, _WARM_DEVICE_STR = _safe_load_voxcpm(model_dir)
        _WARM_MODEL_DIR = model_dir

    clean_ref = ""
    if ref_wav_path and os.path.exists(ref_wav_path) and os.path.getsize(ref_wav_path) > 1000:
        clean_ref = os.path.join(PROJECT_DIR, "reference_voice_active.wav")
        clean_reference_voice_studio(ref_wav_path, clean_ref, apply_studio_polish=studio_clean_ref)

    out_path = os.path.join(CLIPS_DIR, f"clip_{int(seg['id']):04d}_v{ver}.wav")
    dur = _safe_generate_clip(
        model=_WARM_VOXCPM_MODEL,
        text=seg.get("translated", ""),
        emotion=seg.get("emotion", ""),
        design_prompt=design_prompt,
        ref_wav_path=clean_ref,
        ref_text=ref_text,
        use_controllable_mode=use_controllable,
        pro_delivery_boost=pro_delivery_boost,
        cfg_value=cfg_value,
        inference_timesteps=steps,
        seed=int(seg.get("seed", 42)),
        out_wav_path=out_path,
        speed=float(seg.get("speed", 1.0)),
    )
    seg["clip_path"] = out_path
    seg["dub_duration"] = dur
    return seg, f"✅ Clip **#{seg['id']} (v{ver})** remade in **{time.time() - t0:.1f}s** on `{_WARM_DEVICE_STR}` (`{dur:.2f}s`)."


def generate_voice_lab_preview(
    text: str,
    mode: str,
    design_prompt: str,
    ref_wav_path: str,
    seed: int,
    cfg_value: float = 2.0,
) -> Tuple[Optional[str], str]:
    global _WARM_VOXCPM_MODEL, _WARM_MODEL_DIR, _WARM_DEVICE_STR
    model_dir = find_or_download_voxcpm2("")
    if _WARM_VOXCPM_MODEL is None or _WARM_MODEL_DIR != model_dir:
        flush_gpu_memory()
        _WARM_VOXCPM_MODEL, _WARM_DEVICE_STR = _safe_load_voxcpm(model_dir)
        _WARM_MODEL_DIR = model_dir
    out_p = os.path.join(PROJECT_DIR, f"voicelab_preview_{int(time.time())}.wav")
    clean_ref = ""
    if mode == "clone" and ref_wav_path and os.path.exists(ref_wav_path):
        clean_ref = os.path.join(PROJECT_DIR, "voicelab_clean_ref.wav")
        clean_reference_voice_studio(ref_wav_path, clean_ref, apply_studio_polish=True)
    dur = _safe_generate_clip(
        model=_WARM_VOXCPM_MODEL,
        text=text or "Hello! Welcome to AI Dub Studio Pro. This is a natural studio voice preview.",
        emotion=VOXCPM2_OFFICIAL_EMOTIONS[0],
        design_prompt="" if clean_ref else design_prompt,
        ref_wav_path=clean_ref,
        ref_text="",
        use_controllable_mode=True,
        pro_delivery_boost=True,
        cfg_value=cfg_value,
        inference_timesteps=10,
        seed=int(seed),
        out_wav_path=out_p,
        speed=1.0,
    )
    return out_p, f"✅ Preview generated in `{dur:.2f}s` on **`{_WARM_DEVICE_STR}`** (Seed: `{seed}`)"


# ============================================================
# T4-SAFE FASTER-WHISPER (CUDA12-SAFE + ANTI-HALLUCINATION + WORD TIMESTAMPS)
# ============================================================
def _preload_ct2_cuda12_libs():
    try:
        if "_setup_ctranslate2_cuda12_libs" in globals():
            _setup_ctranslate2_cuda12_libs(install_if_missing=False)
    except Exception:
        pass


def transcribe_offline_whisper(
    audio_path: str,
    model_size: str = "large-v3",
    source_lang: str = "Bengali (Bangla)",
    custom_vocab: Optional[List[str]] = None,
) -> Tuple[list, str]:
    flush_gpu_memory()
    _preload_ct2_cuda12_libs()
    from faster_whisper import WhisperModel
    lang_code = LANG_TO_WHISPER_CODE.get(source_lang)
    prompt_txt = f"Tech terms and exact spellings: {', '.join(custom_vocab[:80])}." if custom_vocab else None

    # Decode via FFmpeg -> 16kHz mono float32 numpy array!
    # This 100% bypasses PyAV `av.open(..., metadata_errors="ignore")` crash on PyAV 19+!
    tmp_16k = os.path.join(PROJECT_DIR, "_whisper_input_16k.wav")
    subprocess.check_call([
        "ffmpeg", "-y", "-v", "error", "-i", audio_path,
        "-vn", "-ac", "1", "-ar", "16000", "-acodec", "pcm_s16le", tmp_16k,
    ])
    audio_np, _ = sf.read(tmp_16k, dtype="float32")
    if audio_np.ndim > 1:
        audio_np = audio_np.mean(axis=1)
    try:
        os.remove(tmp_16k)
    except Exception:
        pass

    if audio_np.size < 1600:
        return [], "⚠️ Audio is too short (<0.1s) for Whisper transcription."

    # Build device/compute candidates: try GPU first, safely fall back to CPU EVEN IF
    # the CUDA crash (e.g. missing libcublas.so.12 / libcudnn) happens INSIDE generator iteration!
    attempts: List[Tuple[str, str]] = []
    if torch.cuda.is_available():
        # SPEED: float16 first. It is faster than int8_float16 on T4 and keeps accuracy.
        attempts.extend([("cuda", "float16"), ("cuda", "int8_float16")])
    attempts.append(("cpu", "int8"))

    raw_segs = None
    used_hw = "cpu (int8)"
    cuda_notes: List[str] = []
    last_err: Optional[Exception] = None

    for dev, ctype in attempts:
        model = None
        try:
            model = WhisperModel(model_size, device=dev, compute_type=ctype)
            segs_iter, info = model.transcribe(
                audio_np,
                language=lang_code,
                initial_prompt=prompt_txt,
                word_timestamps=True,
                condition_on_previous_text=False,
                repetition_penalty=1.2,
                no_repeat_ngram_size=3,
                vad_filter=True,
                # SPEECH DETECTION BOOST: laptop/phone recordings have soft speech and
                # room noise. A lower gate plus longer padding keeps quiet words.
                vad_parameters=dict(
                    threshold=0.30,
                    min_speech_duration_ms=100,
                    min_silence_duration_ms=350,
                    speech_pad_ms=260,
                ),
                beam_size=5,
            )
            # Materialize INSIDE try/except so lazy CUDA/cuBLAS/cuDNN errors trigger clean fallback!
            raw_segs = list(segs_iter)
            used_hw = f"{dev} ({ctype})" if dev == "cuda" else "cpu (int8 fallback)"
            break
        except Exception as we:
            last_err = we
            cuda_notes.append(f"{dev}/{ctype}: {str(we)[:110]}")
            print(f"⚠️ faster-whisper {dev} ({ctype}) failed: {we}")
        finally:
            if model is not None:
                try:
                    del model
                except Exception:
                    pass
            gc.collect()
            if torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass

    if raw_segs is None:
        raise RuntimeError(f"Offline Whisper failed on all backends. Last error: {last_err}")

    segments = []
    for i, s in enumerate(raw_segs, start=1):
        txt = (s.text or "").strip()
        if not txt:
            continue
        # TIMING FIX: the VAD pads every segment, so raw starts can be early and the
        # dub then plays before the speaker. Use exact word timestamps when present.
        seg_start = float(s.start)
        seg_end = float(s.end)
        words = list(getattr(s, "words", None) or [])
        w_starts = [float(w.start) for w in words if getattr(w, "start", None) is not None]
        w_ends = [float(w.end) for w in words if getattr(w, "end", None) is not None]
        if w_starts and w_ends and max(w_ends) > min(w_starts):
            seg_start = max(float(s.start) - 0.35, min(w_starts))
            seg_end = min(float(s.end) + 0.35, max(w_ends))
        seg_start = max(0.0, seg_start)
        seg_end = max(seg_start + 0.25, seg_end)
        segments.append({
            "id": i,
            "start": round(seg_start, 3),
            "end": round(seg_end, 3),
            "duration": round(max(0.25, seg_end - seg_start), 2),
            "bangla": txt,
            "translated": "",
            "emotion": VOXCPM2_OFFICIAL_EMOTIONS[0],
            "speed": 1.0,
            "seed": 42,
            "version": 1,
            "clip_path": "",
            "dub_duration": 0.0,
            "generated_by_model": f"faster-whisper-{str(model_size).split('/')[-1]}",
        })
    if "clean_and_normalize_segments" in globals():
        segments = clean_and_normalize_segments(segments, max_seg_sec=12.0)
    flush_gpu_memory()
    fb_note = f" (after CUDA fallback: `{cuda_notes[0]}`)" if (used_hw.startswith("cpu") and cuda_notes) else ""
    return segments, f"✅ Whisper **`{str(model_size).split('/')[-1]}`** transcribed **{len(segments)} lines** on **`{used_hw}`**{fb_note}."


# ============================================================
# BANGLA-FIRST SPEECH DETECTION (local Kaggle GPU, no API limit)
# Model: OmiKhan/bangla-asr-whisper-medium-ct2  (Apache-2.0)
# A Whisper-medium fine-tuned on ~300 h of Bangla (media speech, Kathbath,
# Common Voice, FLEURS). Published WER ~11-12 on Bangla test sets. Runs on one T4.
# The CTranslate2 build works with faster-whisper, so word timestamps still work.
# ============================================================
BANGLA_ASR_MODEL = "OmiKhan/bangla-asr-whisper-medium-ct2"
BANGLA_ASR_FALLBACK_MODEL = "large-v3"


def transcribe_bangla_first(
    audio_path: str,
    source_lang: str = "Bengali (Bangla)",
    custom_vocab: Optional[List[str]] = None,
) -> Tuple[list, str]:
    """Bangla fine-tuned model first (local GPU). Falls back to Whisper large-v3."""
    lang = (source_lang or "").lower()
    is_bangla = ("beng" in lang) or ("bangla" in lang)
    if is_bangla:
        try:
            segs, msg = transcribe_offline_whisper(
                audio_path, model_size=BANGLA_ASR_MODEL, source_lang=source_lang, custom_vocab=custom_vocab
            )
            if segs:
                return segs, msg + " · Bangla fine-tuned model, local GPU, no API limit."
            print("⚠️ Bangla ASR model returned no lines; trying Whisper large-v3.")
        except Exception as e:
            print(f"⚠️ Bangla ASR model failed ({str(e)[:160]}); trying Whisper large-v3.")
    segs, msg = transcribe_offline_whisper(
        audio_path, model_size=BANGLA_ASR_FALLBACK_MODEL, source_lang=source_lang, custom_vocab=custom_vocab
    )
    extra = "" if is_bangla else " (source is not Bangla — Whisper large-v3 was used)"
    if is_bangla:
        extra = " (Bangla model failed — used Whisper large-v3)"
    return segs, msg + extra


# ============================================================
# MEDIA UTILS, SMART GAP-STEALING RENDERER & SAVE-AS-ZIP BUNDLE
# ============================================================
def probe_media(media_path: str) -> Dict[str, Any]:
    data = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", media_path
    ]).decode())
    streams = data.get("streams", [])
    has_video = any(s.get("codec_type") == "video" for s in streams)
    dur = float(data.get("format", {}).get("duration", 0.0) or 0.0)
    if dur <= 0:
        dur = max([float(s.get("duration", 0.0) or 0.0) for s in streams] + [0.0])
    # TIMING FIX: some MP4/MOV files start the audio stream later (or earlier) than the
    # video stream. Whisper then gives times measured from the audio start. Without this
    # offset the dub plays too early (or too late) against the picture.
    v_start = next((float(s.get("start_time", 0.0) or 0.0) for s in streams if s.get("codec_type") == "video"), 0.0)
    a_start = next((float(s.get("start_time", 0.0) or 0.0) for s in streams if s.get("codec_type") == "audio"), v_start)
    return {
        "has_video": has_video,
        "duration": dur,
        "video_start": round(v_start, 3),
        "audio_start": round(a_start, 3),
        "av_offset": round(a_start - v_start, 3),
    }


def extract_source_audio(media_path: str) -> Tuple[str, Dict[str, Any]]:
    meta = probe_media(media_path)
    out_wav = os.path.join(PROJECT_DIR, "source_audio_48k.wav")
    subprocess.check_call([
        "ffmpeg", "-y", "-v", "error", "-i", media_path,
        "-vn", "-ac", "1", "-ar", "48000", out_wav,
    ])
    return out_wav, meta


def slice_original_clip(source_wav: str, start: float, end: float, clip_id: int) -> Optional[str]:
    if not source_wav or not os.path.exists(source_wav):
        return None
    out_p = os.path.join(PROJECT_DIR, f"orig_preview_{clip_id}_{int(start*100)}.wav")
    dur = max(0.3, end - start)
    subprocess.check_call([
        "ffmpeg", "-y", "-v", "error", "-ss", f"{max(0.0, start):.3f}", "-t", f"{dur:.3f}",
        "-i", source_wav, out_p,
    ])
    return out_p


def format_srt_ts(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    hrs, mins = int(seconds // 3600), int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    ms = int(round((seconds - int(seconds)) * 1000))
    if ms >= 1000:
        secs += 1
        ms -= 1000
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def format_zip_segment_mp3_name(serial_number: int, dialogue: str, max_chars: int = 120) -> str:
    """Matches AI Dub Studio Pro Save-as-ZIP naming: `1. <dialogue>.mp3`."""
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', " ", (dialogue or "").strip())
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    if not cleaned:
        cleaned = f"Clip {serial_number}"
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rstrip(" .")
    return f"{serial_number}. {cleaned}.mp3"


def render_final_exports(
    source_media_path: str,
    source_wav_path: str,
    media_meta: dict,
    segments: list,
    bg_volume_pct: float = 0.0,
    auto_fit_overlap: bool = True,
    normalize_lufs: bool = True,
) -> Dict[str, Any]:
    sr = 48000
    ordered = sorted(segments, key=lambda s: float(s["start"]))
    total_dur = float(media_meta.get("duration", 0.0))
    max_end = max([total_dur] + [float(s["start"]) + (float(s.get("dub_duration", 0.0)) or float(s.get("duration", 1.0))) + 0.5 for s in ordered])
    canvas = np.zeros(int(math.ceil(max(1.0, max_end) * sr)), dtype=np.float32)

    if bg_volume_pct > 0 and source_wav_path and os.path.exists(source_wav_path):
        bg_data, bg_sr = sf.read(source_wav_path, dtype="float32")
        if bg_data.ndim > 1:
            bg_data = bg_data.mean(axis=1)
        if bg_sr != sr:
            tmp_bg = source_wav_path + ".48k.wav"
            subprocess.check_call(["ffmpeg", "-y", "-v", "error", "-i", source_wav_path, "-ac", "1", "-ar", str(sr), tmp_bg])
            bg_data, _ = sf.read(tmp_bg, dtype="float32")
            os.remove(tmp_bg)
        n_copy = min(len(canvas), len(bg_data))
        canvas[:n_copy] += bg_data[:n_copy] * (float(bg_volume_pct) / 100.0)

    # TIMING FIX: shift every clip by the audio/video start difference of the source file.
    av_skew = float(media_meta.get("av_offset", 0.0) or 0.0)
    if abs(av_skew) > 0.001:
        print(f"\U0001f3af A/V start offset in source: {av_skew:+.3f}s (auto-corrected).")
    srt_lines, srt_idx = [], 1
    cursor_end_idx = 0
    for i, seg in enumerate(ordered):
        cpath = seg.get("clip_path", "")
        if not cpath or not os.path.exists(cpath):
            continue
        start_sec = max(0.0, float(seg["start"]) - av_skew)
        next_start = float(ordered[i + 1]["start"]) if (i + 1 < len(ordered)) else None
        clip_data, clip_sr = sf.read(cpath, dtype="float32")
        if clip_data.ndim > 1:
            clip_data = clip_data.mean(axis=1)
        if clip_sr != sr:
            tmp_rs = cpath + ".48k.wav"
            subprocess.check_call(["ffmpeg", "-y", "-v", "error", "-i", cpath, "-ac", "1", "-ar", str(sr), tmp_rs])
            clip_data, _ = sf.read(tmp_rs, dtype="float32")
            os.remove(tmp_rs)

        clip_dur = len(clip_data) / sr
        # Compute actual placement start FIRST so late previous clips never cause cascading drift
        s_idx = int(round(start_sec * sr))
        if s_idx < cursor_end_idx:
            s_idx = cursor_end_idx + int(0.04 * sr)
        actual_start_sec = s_idx / sr

        # SMART GAP-STEALING: use available silence before the next clip before touching speed!
        if auto_fit_overlap and next_start is not None:
            avail_gap = max(0.30, next_start - actual_start_sec - 0.06)
            if clip_dur > avail_gap:
                # Pitch-preserving gentle atempo (prevents drift without sounding robotic)
                factor = min(1.40, clip_dur / avail_gap)
                if factor > 1.02:
                    tmp_fit = cpath + ".fit.wav"
                    subprocess.check_call([
                        "ffmpeg", "-y", "-v", "error", "-i", cpath,
                        "-filter:a", f"atempo={factor:.3f}", "-ac", "1", "-ar", str(sr), tmp_fit,
                    ])
                    clip_data, _ = sf.read(tmp_fit, dtype="float32")
                    os.remove(tmp_fit)
                    clip_dur = len(clip_data) / sr

        fade_n = min(int(0.01 * sr), len(clip_data) // 4)
        if fade_n > 1:
            clip_data[:fade_n] *= np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
            clip_data[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)
        actual_start_sec = s_idx / sr
        e_idx = s_idx + len(clip_data)
        if e_idx > len(canvas):
            canvas = np.pad(canvas, (0, e_idx - len(canvas)))
        canvas[s_idx:e_idx] += clip_data
        cursor_end_idx = e_idx

        txt = (seg.get("translated") or seg.get("bangla") or "").strip()
        if txt:
            srt_lines.append(f"{srt_idx}\n{format_srt_ts(actual_start_sec)} --> {format_srt_ts(actual_start_sec + clip_dur)}\n{txt}\n")
            srt_idx += 1

    peak = float(np.max(np.abs(canvas))) if len(canvas) else 0.0
    if peak > 0.98:
        canvas = canvas * (0.95 / peak)

    raw_master_wav = os.path.join(EXPORTS_DIR, "dubbed_master_raw.wav")
    master_wav = os.path.join(EXPORTS_DIR, "StudioDub_Master_48kHz.wav")
    master_mp3 = os.path.join(EXPORTS_DIR, "StudioDub_Master_320k.mp3")
    srt_path = os.path.join(EXPORTS_DIR, "StudioDub_Subtitles.srt")
    mp4_path = os.path.join(EXPORTS_DIR, "StudioDub_Final_Lossless.mp4")

    sf.write(raw_master_wav, canvas, sr)
    if normalize_lufs:
        subprocess.check_call([
            "ffmpeg", "-y", "-v", "error", "-i", raw_master_wav,
            "-af", "loudnorm=I=-14:TP=-1.5:LRA=11", "-ar", str(sr), master_wav,
        ])
    else:
        shutil.copy2(raw_master_wav, master_wav)

    subprocess.check_call(["ffmpeg", "-y", "-v", "error", "-i", master_wav, "-b:a", "320k", master_mp3])
    with open(srt_path, "w", encoding="utf-8") as sf_out:
        sf_out.write("\n".join(srt_lines))

    final_mp4 = None
    if media_meta.get("has_video") and source_media_path and os.path.exists(source_media_path):
        try:
            subprocess.check_call([
                "ffmpeg", "-y", "-v", "error", "-i", source_media_path, "-i", master_wav,
                "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "320k",
                "-movflags", "+faststart", mp4_path,
            ])
        except Exception:
            # Safe fallback if non-MP4 codec rejects stream copy
            subprocess.check_call([
                "ffmpeg", "-y", "-v", "error", "-i", source_media_path, "-i", master_wav,
                "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264", "-preset", "fast", "-crf", "20",
                "-c:a", "aac", "-b:a", "320k", "-movflags", "+faststart", mp4_path,
            ])
        final_mp4 = mp4_path

    return {"mp4": final_mp4, "wav": master_wav, "mp3": master_mp3, "srt": srt_path}


def audit_final_render(
    master_audio_path: str,
    segments: list,
    target_lang: str = "English",
    min_similarity: float = 0.42,
    max_drift_sec: float = 0.60,
) -> Dict[str, Any]:
    """FINAL DOUBLE CHECK (check 1 of 2).

    Listen to the rendered mix with local faster-whisper large-v3 and compare every
    expected line with what is really audible at that time. Returns a report and a
    small list of start-time nudges that the caller may apply once.
    """
    import difflib

    if not master_audio_path or not os.path.exists(master_audio_path):
        return {"ok": None, "items": [], "fixes": [], "md": "⚠️ Final check skipped: rendered audio not found."}

    try:
        heard, w_msg = transcribe_offline_whisper(
            master_audio_path, model_size="large-v3", source_lang=target_lang, custom_vocab=None
        )
    except Exception as exc:
        return {"ok": None, "items": [], "fixes": [], "md": f"⚠️ Final Whisper check could not run: {str(exc)[:140]}"}

    def _norm(text: str) -> str:
        return " ".join(re.sub(r"[^\w\s]", " ", (text or "").lower()).split())

    items: List[Dict[str, Any]] = []
    fixes: List[Dict[str, Any]] = []
    bad = 0
    for seg in sorted(segments, key=lambda s: float(s.get("start", 0.0))):
        if not seg.get("clip_path") or not os.path.exists(str(seg.get("clip_path"))):
            continue
        exp_txt = (seg.get("translated") or seg.get("bangla") or "").strip()
        if not exp_txt:
            continue
        s_start = float(seg.get("start", 0.0))
        s_dur = float(seg.get("dub_duration", 0.0) or seg.get("duration", 1.0))
        s_end = s_start + max(0.3, s_dur)
        win_s, win_e = max(0.0, s_start - 0.15), s_end + 0.25
        hits = [h for h in heard if float(h.get("end", 0.0)) > win_s and float(h.get("start", 0.0)) < win_e]
        heard_txt = " ".join(str(h.get("bangla", "")).strip() for h in hits).strip()
        sim = 0.0
        if heard_txt:
            sim = round(difflib.SequenceMatcher(None, _norm(exp_txt), _norm(heard_txt)).ratio(), 3)
        drift = round(min(float(h.get("start", 0.0)) for h in hits) - s_start, 3) if hits else None

        problem = ""
        if not heard_txt or sim < 0.25:
            problem = "voice not heard in this slot"
        elif sim < min_similarity:
            problem = "heard words do not match the script"
        elif drift is not None and abs(drift) > max_drift_sec:
            problem = f"voice starts {drift:+.2f}s off the timeline"

        items.append({
            "id": int(seg.get("id", 0) or 0),
            "start": round(s_start, 2),
            "expected": exp_txt[:160],
            "heard": heard_txt[:160],
            "similarity": sim,
            "drift_sec": drift,
            "problem": problem,
        })
        if problem:
            bad += 1
            if drift is not None and problem.startswith("voice starts"):
                fixes.append({
                    "id": int(seg.get("id", 0) or 0),
                    "new_start": round(max(0.0, s_start - drift), 3),
                })

    total = len(items)
    ok = (bad == 0) if total else None
    if total == 0:
        md = "⚠️ Final check: no audible dubbed clips found to measure."
    elif ok:
        md = f"✅ Final Whisper check: **{total}/{total}** lines heard where they should be (no timing or word errors)."
    else:
        md = f"⚠️ Final Whisper check: **{total - bad}/{total}** lines clean, **{bad}** need attention."
    if bad:
        worst = [i for i in items if i["problem"]][:5]
        md += "\n" + "\n".join(
            f"   • line {i['id']} @ {i['start']:.2f}s — {i['problem']} (match {int(i['similarity'] * 100)}%)" for i in worst
        )
    return {"ok": ok, "items": items, "fixes": fixes, "md": md}


def export_bundle_as_zip(source_media_path: str, segments: list, project_name: str = "StudioDub_Project") -> str:
    """
    EXACT AI Dub Studio Pro Save-as-ZIP format:
      - Original source video/media file
      - Serial numbered MP3 clips: `1. <dialogue>.mp3`, `2. <dialogue>.mp3`, ...
      - project_state.json
    """
    ordered = sorted(segments, key=lambda s: float(s["start"]))
    safe_proj = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", (project_name or "StudioDub_Project").strip()) or "StudioDub_Project"
    zip_path = os.path.join(EXPORTS_DIR, f"{safe_proj}_Bundle.zip")
    mp3_tmp_dir = os.path.join(PROJECT_DIR, "zip_mp3_tmp")
    shutil.rmtree(mp3_tmp_dir, ignore_errors=True)
    os.makedirs(mp3_tmp_dir, exist_ok=True)

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as zf:
        if source_media_path and os.path.exists(source_media_path):
            zf.write(source_media_path, arcname=os.path.basename(source_media_path))
        for serial, seg in enumerate(ordered, start=1):
            cp = seg.get("clip_path", "")
            if not cp or not os.path.exists(cp):
                continue
            dialogue = seg.get("translated") or seg.get("bangla") or f"Clip {serial}"
            arc_mp3 = format_zip_segment_mp3_name(serial, dialogue)
            tmp_mp3 = os.path.join(mp3_tmp_dir, f"seg_{serial:04d}.mp3")
            subprocess.check_call(["ffmpeg", "-y", "-v", "error", "-i", cp, "-b:a", "192k", tmp_mp3])
            zf.write(tmp_mp3, arcname=arc_mp3)
        state_path = os.path.join(mp3_tmp_dir, "project_state.json")
        with open(state_path, "w", encoding="utf-8") as pj:
            json.dump(ordered, pj, ensure_ascii=False, indent=2)
        zf.write(state_path, arcname="project_state.json")
    shutil.rmtree(mp3_tmp_dir, ignore_errors=True)
    return zip_path


# ============================================================
# PROJECT HISTORY MANAGER (HOME DASHBOARD CARDS)
# ============================================================
def save_project_snapshot(name: str, source_media: str, source_wav: str, media_meta: dict, segments: list, source_lang: str, target_lang: str, tts_engine: str, voice_actor: str):
    safe = re.sub(r"[^a-zA-Z0-9_\-]", "_", (name or "Project").strip()) or "Project"
    pfile = os.path.join(PROJECTS_DIR, f"{safe}.json")
    payload = {
        "name": name or safe,
        "updated_at": time.strftime("%Y-%m-%d %H:%M"),
        "source_media": source_media,
        "source_wav": source_wav,
        "media_meta": media_meta,
        "source_lang": source_lang,
        "target_lang": target_lang,
        "tts_engine": tts_engine,
        "voice_actor": voice_actor,
        "segments": segments,
    }
    with open(pfile, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return pfile


def list_saved_projects() -> List[Dict[str, Any]]:
    items = []
    if not os.path.isdir(PROJECTS_DIR):
        return items
    for fname in sorted(os.listdir(PROJECTS_DIR), reverse=True):
        if not fname.endswith(".json"):
            continue
        fp = os.path.join(PROJECTS_DIR, fname)
        try:
            with open(fp, "r", encoding="utf-8") as f:
                data = json.load(f)
            items.append({
                "file": fname,
                "name": data.get("name", fname[:-5]),
                "updated_at": data.get("updated_at", ""),
                "lines": len(data.get("segments", [])),
                "langs": f"{data.get('source_lang', '?')} → {data.get('target_lang', '?')}",
                "engine": data.get("tts_engine", ""),
            })
        except Exception:
            continue
    return items


def load_project_snapshot(filename: str) -> Optional[Dict[str, Any]]:
    fp = os.path.join(PROJECTS_DIR, os.path.basename(filename or ""))
    if os.path.isfile(fp):
        with open(fp, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


print("✅ Cell 4 Ready: Fixed Dual-GPU VoxCPM2 + Built-In Presets + Edge TTS Auto-Fetch + T4 Whisper + Save-as-ZIP!")
