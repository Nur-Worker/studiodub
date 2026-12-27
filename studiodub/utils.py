
# ---------------------------------------------------------------------------
# Namespace bridge.  This app used to live in one notebook.  The code below is
# unchanged and still uses the names that the earlier files defined, so we copy
# those names into this module first.
# ---------------------------------------------------------------------------
import studiodub.config as _prev_config
globals().update({_k: _v for _k, _v in vars(_prev_config).items() if not _k.startswith('__')})

# @title 🧠 Cell 3: Auto-Save Settings, Smart Gemini/Groq Engine & 3-Layer Hybrid Whisper + Keyframe Verifier
import os
import re
import json
import time
import math
import shutil
import subprocess
import urllib.request
import urllib.error
import concurrent.futures
from typing import List, Dict, Any, Optional, Tuple
from google import genai
from google.genai import types

# ============================================================
# LANGUAGES, PRESETS & VOXCPM2 BROADCAST STYLE TAGS
# ============================================================
SOURCE_LANGUAGES = [
    "Auto Detect",
    "Bengali (Bangla)",
    "English",
    "Hindi",
    "Urdu",
    "Arabic",
    "Spanish",
    "French",
    "German",
    "Japanese",
    "Portuguese",
    "Russian",
]

TARGET_LANGUAGES = [
    "English",
    "Bengali",
    "Hindi",
    "Spanish",
    "French",
    "German",
    "Arabic",
    "Japanese",
    "Portuguese",
    "Russian",
    "Urdu",
]

LANG_TO_WHISPER_CODE = {
    "Auto Detect": None,
    "Bengali (Bangla)": "bn",
    "Bengali": "bn",
    "English": "en",
    "Hindi": "hi",
    "Urdu": "ur",
    "Arabic": "ar",
    "Spanish": "es",
    "French": "fr",
    "German": "de",
    "Japanese": "ja",
    "Portuguese": "pt",
    "Russian": "ru",
}

VOXCPM2_OFFICIAL_EMOTIONS = [
    "clear, natural, conversational tone, moderate pace",
    "warm, friendly, welcoming tone, smooth pace",
    "confident, clear, engaging pace, crisp delivery",
    "upbeat, enthusiastic, slightly faster, bright tone",
    "curious, intrigued, expressive, moderate pace",
    "calm, thoughtful, steady pace, clear articulation",
    "serious, focused, slightly slower, emphatic tone",
    "reassuring, warm, steady pace, gentle delivery",
    "excited, energetic, clear voice, upbeat pace",
    "emphatic, authoritative, deliberate pace, crisp",
]

# Live-only model health (NO hardcoded pre-seeded working models!)
# All models are fetched & tested directly from the Gemini API using the exact same scan_working_models() pipeline.
DEFAULT_MODEL_PRIORITY = [
    "gemini-3.5-flash-lite",
    "gemini-3-flash-preview",
    "gemini-3.1-flash-lite",
    "gemini-3.1-flash-lite-preview",
    "gemini-flash-lite-latest",
    "gemini-3.5-flash",
    "gemini-3.6-flash",
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
]

NON_TEXT_OR_PAID_BLOCKLIST = (
    "argon", "carbon", "neon", "ultra",
    "nano", "banana", "imagen", "veo", "lyria",
    "embedding", "aqa", "bison", "gecko", "learnlm",
    "tts", "image", "live", "decision", "genie",
    "native-audio", "omni", "transcribe",
    "deep-research", "robotics", "computer-use", "vision",
    "gemini-1.0", "gemini-1.5", "gemini-2.0",
    "gemini-3.1-pro", "gemini-3-pro", "gemini-2.5-pro",
)

# ============================================================
# INSTANT AUTO-SAVE SETTINGS MANAGER (NO SAVE/CANCEL BUTTONS)
# ============================================================
DEFAULT_SETTINGS = {
    "gemini_api_key": "",
    "groq_api_key": "",
    "whisper_model": "large-v3",
    "verify_chunk_sec": 25,
    "keyframe_count": 2,
    "default_source_lang": "Bengali (Bangla)",
    "default_target_lang": "English",
    "default_style": "YouTube Pro — Confident & Natural",
    "default_custom_vocab": "Antigravity, VoxCPM, Gemini, Kaggle, Groq, YouTube, AI Dub Studio",
    "studio_clean_ref": True,
    "pro_delivery_boost": True,
    "auto_failover": True,
    "timeout_sec": 45,
    "normalize_lufs": True,
    "bg_volume_pct": 0.0,
    "pause_to_review": True,
    "model_priority_order": list(DEFAULT_MODEL_PRIORITY),
}


class SettingsManager:
    def __init__(self, path: str = SETTINGS_FILE):
        self.path = path
        self.data = dict(DEFAULT_SETTINGS)
        self.load()
        # Inject secrets if saved settings are blank
        if not self.data.get("gemini_api_key") and DEFAULT_GEMINI_API_KEY:
            self.data["gemini_api_key"] = DEFAULT_GEMINI_API_KEY
        if not self.data.get("groq_api_key") and DEFAULT_GROQ_API_KEY:
            self.data["groq_api_key"] = DEFAULT_GROQ_API_KEY

    def load(self):
        if os.path.exists(self.path):
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    for k, v in loaded.items():
                        self.data[k] = v
            except Exception:
                pass

    def save(self):
        try:
            # Never persist raw secrets unexpectedly if user cleared them
            with open(self.path, "w", encoding="utf-8") as f:
                json.dump(self.data, f, indent=2, ensure_ascii=False)
        except Exception:
            pass

    def get(self, key: str, default=None):
        return self.data.get(key, default)

    def set(self, key: str, value):
        self.data[key] = value
        self.save()

    def update(self, **kwargs):
        self.data.update(kwargs)
        self.save()


SETTINGS_MGR = SettingsManager()


def _normalize_model_id(name: str) -> str:
    if not name:
        return ""
    name = name.strip()
    if name.startswith("models/"):
        name = name[len("models/"):]
    return name


def _is_candidate_text_model(model_id: str) -> bool:
    low = model_id.lower()
    if not (low.startswith("gemini-") or low.startswith("gemma-")):
        return False
    if "transcribe" in low:
        return False
    for bad in NON_TEXT_OR_PAID_BLOCKLIST:
        if bad in low:
            return False
    return True


def _model_capability_score(model_id: str) -> Tuple[int, int, str]:
    """Ranks newer non-lite Gemini Flash models highest for dubbing quality."""
    low = model_id.lower()
    m = re.search(r"gemini-(\d+(?:\.\d+)?)", low)
    ver = float(m.group(1)) if m else 0.0
    if "lite" in low:
        tier = 1
    elif "flash" in low:
        tier = 3
    elif "hydrogen" in low:
        tier = 2
    else:
        tier = 0
    # Slight penalty for unstable experimental/preview suffixes when equal version
    stable_bonus = 0 if ("preview" in low or "exp" in low) else 1
    return (int(ver * 10), tier * 10 + stable_bonus, model_id)



# ============================================================
# SEGMENT OVERLAP & SENTENCE-SPLIT NORMALIZER (CRITICAL v3.1 FIX!)
# Fixes faster-whisper / Groq overlapping giant spans that cause double voices!
# ============================================================
def _split_long_segment_sentences(seg: Dict[str, Any], max_dur: float = 12.0) -> List[Dict[str, Any]]:
    st = float(seg.get("start", 0.0))
    en = float(seg.get("end", st + 1.0))
    dur = max(0.3, en - st)
    txt = str(seg.get("bangla") or seg.get("text") or "").strip()
    if not txt or dur <= max_dur:
        return [dict(seg)]
    # Split on Bangla danda (।), English period, ?, !
    pieces = [p.strip() for p in re.split(r"(?<=[।.?!])\s+", txt) if p.strip()]
    if len(pieces) <= 1:
        # Fallback: split on commas if very long
        pieces = [p.strip() for p in re.split(r"(?<=[,;])\s+", txt) if p.strip()]
    if len(pieces) <= 1:
        return [dict(seg)]
    # Group tiny pieces so each chunk is natural (~3-10 words)
    grouped = []
    cur = ""
    for p in pieces:
        if cur and (len(cur.split()) + len(p.split()) > 18 or len(cur) + len(p) > 110):
            grouped.append(cur)
            cur = p
        else:
            cur = f"{cur} {p}".strip()
    if cur:
        grouped.append(cur)
    if len(grouped) <= 1:
        # Even short Bangla sentences spanning >max_dur should split at sentence punctuation
        if len(pieces) >= 2 and dur > max_dur:
            grouped = pieces
        else:
            return [dict(seg)]
    total_chars = max(1, sum(len(g) for g in grouped))
    out = []
    cursor = st
    for gi, g in enumerate(grouped):
        share = dur * (len(g) / total_chars)
        g_end = en if gi == len(grouped) - 1 else min(en, cursor + max(0.6, share))
        ns = dict(seg)
        ns["start"] = round(cursor, 3)
        ns["end"] = round(max(cursor + 0.35, g_end), 3)
        ns["duration"] = round(ns["end"] - ns["start"], 2)
        ns["bangla"] = g
        out.append(ns)
        cursor = ns["end"] + 0.04
    return out


def clean_and_normalize_segments(segments: List[Dict[str, Any]], max_seg_sec: float = 12.0) -> List[Dict[str, Any]]:
    if not segments:
        return []
    # Keep non-empty segments sorted by (start, end)
    valid = []
    for s in segments:
        txt = str(s.get("bangla") or s.get("text") or "").strip()
        if not txt:
            continue
        sc = dict(s)
        sc["bangla"] = txt
        sc["start"] = round(max(0.0, float(sc.get("start", 0.0))), 3)
        sc["end"] = round(max(sc["start"] + 0.25, float(sc.get("end", sc["start"] + 0.5))), 3)
        valid.append(sc)
    if not valid:
        return []

    # Step 1: Identify giant overlapping spans that wrap shorter normal segments inside them
    # (exact faster-whisper bug: e.g. #15 [20.89 -> 50.87] wrapping #10-#14 [22.61 -> 32.93])
    short_segs = [s for s in valid if (s["end"] - s["start"]) <= 10.0]
    fixed_spans = []
    for s in valid:
        sc = dict(s)
        if (sc["end"] - sc["start"]) > 10.0:
            enclosed = [o for o in short_segs if o is not s and o["start"] >= sc["start"] - 0.1 and o["end"] < sc["end"] - 1.0]
            if enclosed:
                max_enclosed_end = max(o["end"] for o in enclosed)
                if sc["end"] - max_enclosed_end >= 0.8:
                    sc["start"] = round(max_enclosed_end + 0.06, 3)
        fixed_spans.append(sc)

    # Step 2: Sort strictly by (start, end)
    fixed_spans.sort(key=lambda x: (float(x["start"]), float(x["end"])))

    # Step 3: Split overly long segments (> max_seg_sec) cleanly at punctuation
    expanded = []
    for s in fixed_spans:
        expanded.extend(_split_long_segment_sentences(s, max_dur=max_seg_sec))

    # Step 4: Hard non-overlap sweep + sequential ID re-numbering
    expanded.sort(key=lambda x: (float(x["start"]), float(x["end"])))
    final_segs = []
    prev_end = -0.1
    for s in expanded:
        st = float(s["start"])
        en = float(s["end"])
        if st < prev_end + 0.02:
            st = prev_end + 0.03
        if en - st < 0.25:
            # Skip tiny subsumed duplicate fragments
            if final_segs and s["bangla"].strip().lower() in final_segs[-1]["bangla"].lower():
                continue
            en = st + 0.30
        s["start"] = round(st, 3)
        s["end"] = round(en, 3)
        s["duration"] = round(en - st, 2)
        s["id"] = len(final_segs) + 1
        final_segs.append(s)
        prev_end = en
    return final_segs


def _parse_time_to_seconds(val: Any) -> Optional[float]:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, dict):
        sec = float(val.get("seconds", 0) or 0)
        nanos = float(val.get("nanos", 0) or 0)
        return sec + nanos / 1e9
    s = str(val).strip()
    if not s:
        return None
    if s.endswith("s"):
        try:
            return float(s[:-1])
        except ValueError:
            pass
    if ":" in s:
        parts = s.replace(",", ".").split(":")
        try:
            parts = [float(p) for p in parts]
            if len(parts) == 3:
                return parts[0] * 3600 + parts[1] * 60 + parts[2]
            if len(parts) == 2:
                return parts[0] * 60 + parts[1]
        except ValueError:
            pass
    try:
        return float(s)
    except ValueError:
        return None


def _run_with_hard_timeout(fn, timeout_sec: float):
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
        fut = ex.submit(fn)
        try:
            return fut.result(timeout=timeout_sec)
        except concurrent.futures.TimeoutError:
            raise TimeoutError(f"Request timed out after {timeout_sec:.0f}s")


def _classify_api_error(err_str: str) -> str:
    low = err_str.lower()
    if "limit: 0" in low or ("quota exceeded" in low and ("free_tier" in low or "perday" in low)):
        return "ZERO_QUOTA"
    if "429" in low or "resource_exhausted" in low or "rate limit" in low:
        return "RATE_LIMIT"
    if "503" in low or "unavailable" in low or "overloaded" in low:
        return "HIGH_DEMAND"
    if "404" in low or "not found" in low or "deprecated" in low:
        return "UNAVAILABLE"
    if "403" in low or "permission" in low or "billing" in low or "paid" in low:
        return "PAID_OR_FORBIDDEN"
    if "timed out" in low or "timeout" in low:
        return "TIMEOUT"
    return "ERROR"


# ============================================================
# SMART GEMINI CLIENT (3-TIER HEALTH + PRIORITY ORDER + KEYFRAME VERIFY)
# ============================================================
class GeminiSmartClient:
    def __init__(self, api_key: str = "", health_file: str = MODEL_HEALTH_FILE):
        self.api_key: str = (api_key or "").strip()
        self.health_file: str = health_file
        self.client: Optional[genai.Client] = None
        self.endpoint_mode: str = "Not Verified"
        self.is_vertex: bool = False
        self.stats: Dict[str, Dict[str, Any]] = {}
        self.working_models: List[str] = []
        self.last_status_md: str = "Ready — add your **Gemini API Key** or click **Test Working Models** to scan live."
        self._load_health_cache()

    def _key_fingerprint(self) -> str:
        k = self.api_key
        return f"{k[:6]}..{k[-4:]}" if len(k) > 12 else "empty"

    def _load_health_cache(self):
        if not os.path.exists(self.health_file):
            return
        try:
            with open(self.health_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            if data.get("key_fp") == self._key_fingerprint():
                if data.get("stats"):
                    self.stats = data["stats"]
                if data.get("working_models"):
                    self.working_models = data["working_models"]
                self.endpoint_mode = data.get("endpoint_mode", "Not Verified")
                self.is_vertex = bool(data.get("is_vertex", False))
        except Exception:
            pass

    def _save_health_cache(self):
        try:
            with open(self.health_file, "w", encoding="utf-8") as f:
                json.dump({
                    "key_fp": self._key_fingerprint(),
                    "updated_at": time.time(),
                    "endpoint_mode": self.endpoint_mode,
                    "is_vertex": self.is_vertex,
                    "working_models": self.working_models,
                    "stats": self.stats,
                }, f, indent=2)
        except Exception:
            pass

    def _build_client(self, api_key: str, vertexai: bool = False, timeout_ms: int = 45000) -> genai.Client:
        if vertexai:
            return genai.Client(vertexai=True, api_key=api_key, http_options={"timeout": timeout_ms})
        return genai.Client(api_key=api_key, http_options={"api_version": "v1beta", "timeout": timeout_ms})

    def ensure_ready(self, api_key: Optional[str] = None):
        if api_key is not None and api_key.strip() != self.api_key:
            self.api_key = api_key.strip()
            self.client = None
        if not self.api_key:
            self.api_key = (SETTINGS_MGR.get("gemini_api_key", "") or "").strip()
        if not self.api_key:
            raise ValueError("Gemini API Key not set. Add it in Settings or Kaggle Secrets (GEMINI_API_KEY).")
        if self.client is None:
            self.client = self._build_client(self.api_key, vertexai=self.is_vertex, timeout_ms=45000)

    def _record_result(self, model_id: str, ok: bool, latency_sec: float = 0.0, err_kind: str = "", err_msg: str = ""):
        now = time.time()
        st = self.stats.setdefault(model_id, {
            "tier": "YELLOW",
            "success": 0,
            "fail": 0,
            "avg_latency": 0.0,
            "last_status": "unknown",
            "cooldown_until": 0.0,
        })
        if ok:
            prev_n = int(st.get("success", 0))
            st["success"] = prev_n + 1
            prev_lat = float(st.get("avg_latency", 0.0))
            st["avg_latency"] = round((prev_lat * prev_n + latency_sec) / (prev_n + 1), 2)
            st["tier"] = "GREEN"
            st["last_status"] = f"OK ({latency_sec:.1f}s)"
            st["cooldown_until"] = 0.0
            if model_id not in self.working_models:
                self.working_models.append(model_id)
        else:
            st["fail"] = int(st.get("fail", 0)) + 1
            st["last_status"] = f"{err_kind}: {err_msg[:60]}"
            if err_kind in ("ZERO_QUOTA", "PAID_OR_FORBIDDEN", "UNAVAILABLE"):
                st["cooldown_until"] = now + 12 * 3600
                # Auto-exclude dead models after repeated or definitive failures
                if err_kind in ("UNAVAILABLE", "PAID_OR_FORBIDDEN") or st["fail"] >= 3:
                    st["tier"] = "RED"
                else:
                    st["tier"] = "YELLOW"
            elif err_kind in ("RATE_LIMIT", "HIGH_DEMAND"):
                st["tier"] = "YELLOW"
                st["cooldown_until"] = now + 90
            else:
                st["tier"] = "YELLOW"
                st["cooldown_until"] = now + 240
        self._save_health_cache()

    def get_active_ordered_models(self) -> List[str]:
        """Returns non-RED models ordered by user priority -> GREEN first -> YELLOW second."""
        now = time.time()
        user_order = SETTINGS_MGR.get("model_priority_order") or list(DEFAULT_MODEL_PRIORITY)
        pool = list(dict.fromkeys([*user_order, *self.working_models, *self.stats.keys()]))
        active = []
        for mid in pool:
            st = self.stats.get(mid, {})
            if st.get("tier") == "RED":
                continue
            active.append(mid)

        def _sort_key(mid: str):
            st = self.stats.get(mid, {})
            tier = st.get("tier", "YELLOW")
            tier_rank = 0 if tier == "GREEN" else 1
            on_cd = 1 if float(st.get("cooldown_until", 0.0)) > now else 0
            u_idx = user_order.index(mid) if mid in user_order else 999
            return (on_cd, tier_rank, u_idx, mid)

        active.sort(key=_sort_key)
        return active if active else list(DEFAULT_MODEL_PRIORITY)

    def get_priority_list_for_ui(self) -> List[str]:
        user_order = SETTINGS_MGR.get("model_priority_order") or list(DEFAULT_MODEL_PRIORITY)
        active = [m for m in user_order if self.stats.get(m, {}).get("tier") != "RED"]
        for m in self.working_models:
            if m not in active and self.stats.get(m, {}).get("tier") != "RED":
                active.append(m)
        return active

    def move_model_priority(self, model_id: str, direction: int) -> List[str]:
        order = list(SETTINGS_MGR.get("model_priority_order") or self.get_priority_list_for_ui())
        if model_id not in order:
            order.append(model_id)
        idx = order.index(model_id)
        new_idx = max(0, min(len(order) - 1, idx + direction))
        order[idx], order[new_idx] = order[new_idx], order[idx]
        SETTINGS_MGR.set("model_priority_order", order)
        return order

    def get_health_table_rows(self) -> List[List[Any]]:
        now = time.time()
        rows = []
        ordered = self.get_active_ordered_models()
        red_models = [m for m, st in self.stats.items() if st.get("tier") == "RED"]
        all_m = ordered + red_models
        for rank, mid in enumerate(all_m, start=1):
            st = self.stats.get(mid, {})
            tier = st.get("tier", "YELLOW")
            on_cd = float(st.get("cooldown_until", 0.0)) > now
            if tier == "GREEN":
                badge = "🟢 Working" + (" (cooldown)" if on_cd else "")
            elif tier == "RED":
                badge = "🔴 Excluded"
            else:
                badge = "🟡 Standby / Rate-Limited"
            rows.append([
                rank if tier != "RED" else "—",
                mid,
                badge,
                int(st.get("success", 0)),
                int(st.get("fail", 0)),
                f"{float(st.get('avg_latency', 0.0)):.1f}s" if st.get("avg_latency") else "—",
                str(st.get("last_status", ""))[:48],
            ])
        return rows

    def _probe_single_model(self, client: genai.Client, model_id: str, timeout_sec: float = 10.0) -> Tuple[bool, float, str, str]:
        t0 = time.time()
        try:
            def _call():
                return client.models.generate_content(
                    model=model_id,
                    contents="Reply strictly with OK",
                    config=types.GenerateContentConfig(max_output_tokens=64, temperature=0.0),
                )
            resp = _run_with_hard_timeout(_call, timeout_sec=timeout_sec)
            txt = (getattr(resp, "text", "") or "").strip()
            if txt or getattr(resp, "candidates", None):
                return True, time.time() - t0, "OK", ""
            return False, time.time() - t0, "ERROR", "Empty probe response"
        except Exception as e:
            err_s = str(e)
            return False, time.time() - t0, _classify_api_error(err_s), err_s

    def scan_working_models(self, api_key: str, progress_cb=None) -> Dict[str, Any]:
        api_key = (api_key or "").strip()
        if not api_key:
            self.last_status_md = "⚠️ Enter a **Gemini API Key** first."
            return {"ok": False, "status_md": self.last_status_md, "rows": self.get_health_table_rows()}

        self.api_key = api_key
        SETTINGS_MGR.set("gemini_api_key", api_key)
        endpoints = [("Google AI Studio (v1beta)", False), ("Vertex AI Express", True)]
        passed_total: List[str] = []
        notes: List[str] = []

        for label, is_vtx in endpoints:
            if progress_cb:
                progress_cb(0.08, f"Checking endpoint: {label}...")
            try:
                probe_c = self._build_client(api_key, vertexai=is_vtx, timeout_ms=12000)
                listed: List[str] = []
                try:
                    def _list():
                        return [_normalize_model_id(getattr(m, "name", "")) for m in probe_c.models.list()]
                    listed = [m for m in _run_with_hard_timeout(_list, timeout_sec=10.0) if m]
                except Exception as le:
                    notes.append(f"{label} list note: {str(le)[:70]}")

                # Collect ALL clean text candidates (NO [:8] cap so newer models are never missed!)
                candidates: List[str] = list(DEFAULT_MODEL_PRIORITY)
                for mid in listed:
                    if _is_candidate_text_model(mid) and mid not in candidates:
                        low = mid.lower()
                        if any(k in low for k in ("flash", "lite", "hydrogen")):
                            candidates.append(mid)

                candidates.sort(key=_model_capability_score, reverse=True)
                passed_here: List[str] = []
                if progress_cb:
                    progress_cb(0.20, f"Testing {len(candidates)} candidate models in parallel...")
                def _run_probe(_m):
                    return (_m, *self._probe_single_model(probe_c, _m, timeout_sec=10.0))
                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as _ex:
                    for idx, (mid, ok, lat, kind, emsg) in enumerate(_ex.map(_run_probe, candidates)):
                        if progress_cb:
                            progress_cb(0.20 + 0.75 * ((idx + 1) / max(1, len(candidates))), f"Tested {mid} ({idx+1}/{len(candidates)})")
                        if ok:
                            passed_here.append(mid)
                            self._record_result(mid, True, latency_sec=lat)
                        else:
                            self._record_result(mid, False, latency_sec=lat, err_kind=kind, err_msg=emsg)

                if passed_here:
                    passed_here.sort(key=_model_capability_score, reverse=True)
                    self.client = self._build_client(api_key, vertexai=is_vtx, timeout_ms=45000)
                    self.endpoint_mode = label
                    self.is_vertex = is_vtx
                    self.working_models = passed_here
                    SETTINGS_MGR.set("model_priority_order", passed_here)
                    passed_total = passed_here
                    break
                else:
                    notes.append(f"{label}: 0 working models")
            except Exception as e:
                notes.append(f"{label}: {str(e)[:80]}")

        self._save_health_cache()
        if passed_total:
            self.last_status_md = (
                f"✅ **{len(passed_total)} Working Models Verified** via **{self.endpoint_mode}**  \n"
                f"Priority Order: `{', '.join(passed_total[:5])}`"
            )
            return {"ok": True, "status_md": self.last_status_md, "rows": self.get_health_table_rows()}

        self.last_status_md = "❌ No working models responded on this key.\n" + "\n".join(f"- {n}" for n in notes)
        return {"ok": False, "status_md": self.last_status_md, "rows": self.get_health_table_rows()}

    # ------------------------------------------------------------
    # LAYER 2 + LAYER 3: VERIFY WHISPER CHUNK WITH AUDIO + KEYFRAMES + GLOSSARY
    # ------------------------------------------------------------
    def _extract_keyframes(self, video_path: str, start_sec: float, dur_sec: float, count: int = 2) -> List[bytes]:
        if not video_path or not os.path.exists(video_path) or count <= 0:
            return []
        frames = []
        os.makedirs(KEYFRAMES_DIR, exist_ok=True)
        for fi in range(count):
            t_pos = start_sec + dur_sec * ((fi + 1) / (count + 1))
            out_jpg = os.path.join(KEYFRAMES_DIR, f"kf_{int(start_sec*10)}_{fi}.jpg")
            try:
                subprocess.check_call([
                    "ffmpeg", "-y", "-v", "error", "-ss", f"{t_pos:.2f}",
                    "-i", video_path, "-frames:v", "1", "-vf", "scale=768:-2", "-q:v", "5", out_jpg
                ])
                if os.path.exists(out_jpg) and os.path.getsize(out_jpg) > 500:
                    with open(out_jpg, "rb") as f:
                        frames.append(f.read())
            except Exception:
                continue
        return frames

    def verify_chunk_multimodal(
        self,
        chunk_audio_path: str,
        draft_segments: List[Dict[str, Any]],
        keyframes: List[bytes],
        source_lang: str,
        custom_vocab: List[str],
        glossary: Dict[str, str],
        timeout_sec: float = 45.0,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, str], str]:
        self.ensure_ready()
        with open(chunk_audio_path, "rb") as f:
            audio_bytes = f.read()

        vocab_txt = ", ".join(custom_vocab[:100]) if custom_vocab else "None"
        gloss_txt = ", ".join(f"{k}->{v}" for k, v in list(glossary.items())[:40]) if glossary else "None"
        draft_payload = [{"id": s["id"], "start": s["start"], "end": s["end"], "text": s["bangla"]} for s in draft_segments]

        prompt = (
            f"You are an expert speech proofreader for {source_lang} videos (with English tech/brand code-switching).\n"
            "You are given:\n"
            "1) Short audio clip of these exact lines\n"
            "2) Video screenshot frame(s) showing on-screen tool names, UI labels, or URLs (if available)\n"
            "3) Whisper draft transcript with accurate timestamps\n\n"
            f"Known Custom Vocabulary: {vocab_txt}\n"
            f"Verified Glossary from earlier chunks: {gloss_txt}\n\n"
            "RULES:\n"
            "1. Keep exact `id`, `start`, and `end` timestamps untouched.\n"
            "2. Fix ONLY misheard words, broken punctuation, brand/tool names, software names, and website URLs "
            "(for example, 'Integrity' when the speaker said 'AntiGravity' or shown on screen!).\n"
            "3. Never summarize or delete spoken content.\n"
            "4. Return JSON object: {\"segments\": [{\"id\": 1, \"text\": \"corrected...\"}], \"glossary\": {\"wrong\": \"CorrectSpelling\"}}\n\n"
            f"DRAFT SEGMENTS:\n{json.dumps(draft_payload, ensure_ascii=False)}"
        )

        parts = [types.Part.from_bytes(data=audio_bytes, mime_type="audio/mp3")]
        for kb in keyframes:
            parts.append(types.Part.from_bytes(data=kb, mime_type="image/jpeg"))
        parts.append(prompt)

        candidates = self.get_active_ordered_models()
        last_err = ""
        for mid in candidates:
            t0 = time.time()
            try:
                def _call():
                    return self.client.models.generate_content(
                        model=mid,
                        contents=parts,
                        config=types.GenerateContentConfig(response_mime_type="application/json"),
                    )
                resp = _run_with_hard_timeout(_call, timeout_sec=timeout_sec)
                raw = re.sub(r"^```(?:json)?|```$", "", (getattr(resp, "text", "") or "").strip(), flags=re.MULTILINE).strip()
                parsed = json.loads(raw)
                items = parsed.get("segments", []) if isinstance(parsed, dict) else parsed
                new_gloss = parsed.get("glossary", {}) if isinstance(parsed, dict) else {}
                by_id = {int(x["id"]): str(x.get("text", "")).strip() for x in items if isinstance(x, dict) and "id" in x}
                updated = []
                for s in draft_segments:
                    sc = dict(s)
                    fixed = by_id.get(int(s["id"]))
                    if fixed:
                        sc["bangla"] = fixed
                    sc["verified_by_model"] = mid
                    updated.append(sc)
                self._record_result(mid, True, latency_sec=time.time() - t0)
                return updated, (new_gloss if isinstance(new_gloss, dict) else {}), mid
            except Exception as e:
                kind = _classify_api_error(str(e))
                self._record_result(mid, False, latency_sec=time.time() - t0, err_kind=kind, err_msg=str(e))
                last_err = f"{mid} ({kind}): {str(e)[:100]}"
                continue
        raise RuntimeError(f"All Gemini models failed during chunk verification: {last_err}")

    def verify_segments_with_audio_and_keyframes(
        self,
        segments: List[Dict[str, Any]],
        source_wav_path: str,
        source_video_path: str,
        source_lang: str,
        custom_vocab: List[str],
        chunk_sec: int = 25,
        keyframe_count: int = 2,
        timeout_sec: float = 45.0,
        progress_cb=None,
    ) -> Tuple[List[Dict[str, Any]], str]:
        if not segments:
            return segments, "No segments to verify."
        self.ensure_ready()

        # Group segments into ~25s windows
        windows: List[List[Dict[str, Any]]] = []
        cur_win: List[Dict[str, Any]] = []
        win_start = float(segments[0]["start"])
        for s in segments:
            if cur_win and (float(s["end"]) - win_start > chunk_sec):
                windows.append(cur_win)
                cur_win = [s]
                win_start = float(s["start"])
            else:
                cur_win.append(s)
        if cur_win:
            windows.append(cur_win)

        verified_all: List[Dict[str, Any]] = []
        glossary: Dict[str, str] = {}
        used_models = set()
        failed_windows = 0
        tmp_dir = os.path.join(PROJECT_DIR, "verify_chunks")
        os.makedirs(tmp_dir, exist_ok=True)
        has_vid = bool(source_video_path and os.path.exists(source_video_path) and os.path.splitext(source_video_path)[1].lower() in (".mp4", ".mov", ".mkv", ".webm", ".avi"))

        for wi, win in enumerate(windows):
            if progress_cb:
                progress_cb(wi / max(1, len(windows)), f"Gemini checking chunk {wi+1}/{len(windows)} (audio + {keyframe_count if has_vid else 0} frames)...")
            w_s = max(0.0, float(win[0]["start"]) - 0.15)
            w_e = float(win[-1]["end"]) + 0.15
            w_d = max(0.5, w_e - w_s)
            c_mp3 = os.path.join(tmp_dir, f"vchunk_{wi:03d}.mp3")
            subprocess.check_call([
                "ffmpeg", "-y", "-v", "error", "-ss", f"{w_s:.2f}", "-t", f"{w_d:.2f}",
                "-i", source_wav_path, "-ac", "1", "-ar", "16000", "-b:a", "48k", c_mp3
            ])
            kfs = self._extract_keyframes(source_video_path, w_s, w_d, keyframe_count) if has_vid else []
            try:
                upd, new_g, mid = self.verify_chunk_multimodal(
                    c_mp3, win, kfs, source_lang, custom_vocab, glossary, timeout_sec=timeout_sec
                )
                glossary.update({str(k): str(v) for k, v in new_g.items() if k and v})
                used_models.add(mid)
                verified_all.extend(upd)
            except Exception:
                failed_windows += 1
                verified_all.extend(win)

        verified_all = clean_and_normalize_segments(verified_all, max_seg_sec=12.0)
        models_txt = ", ".join(sorted(used_models)) or "Whisper draft kept"
        gloss_note = f" | Glossary locked: **{len(glossary)} terms**" if glossary else ""
        fail_note = f" | ({failed_windows} chunks kept Whisper draft)" if failed_windows else ""
        return verified_all, f"✅ Verified **{len(verified_all)} lines** via **`{models_txt}`** (25s audio + keyframes){gloss_note}{fail_note}."

    def transcribe_direct_gemini(
        self,
        audio_path: str,
        source_lang: str,
        custom_vocab: List[str],
        chunk_sec: int = 30,
        timeout_sec: float = 60.0,
        progress_cb=None,
    ) -> Tuple[List[Dict[str, Any]], str]:
        self.ensure_ready()
        total_dur = float(subprocess.check_output([
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", audio_path
        ]).decode().strip())
        num_chunks = max(1, math.ceil(total_dur / chunk_sec))
        tmp_dir = os.path.join(PROJECT_DIR, "direct_asr_chunks")
        os.makedirs(tmp_dir, exist_ok=True)
        vocab_note = f"Exact tool/brand spellings: {', '.join(custom_vocab[:100])}." if custom_vocab else ""

        all_segs: List[Dict[str, Any]] = []
        used_models = set()
        for ci in range(num_chunks):
            c_start = ci * chunk_sec
            c_dur = min(chunk_sec, total_dur - c_start)
            c_path = os.path.join(tmp_dir, f"dchunk_{ci:03d}.mp3")
            subprocess.check_call([
                "ffmpeg", "-y", "-v", "error", "-ss", str(c_start), "-t", str(c_dur),
                "-i", audio_path, "-ac", "1", "-ar", "16000", "-b:a", "48k", c_path
            ])
            if progress_cb:
                progress_cb(ci / num_chunks, f"Gemini direct transcribing chunk {ci+1}/{num_chunks}...")
            with open(c_path, "rb") as f:
                ab = f.read()
            prompt = (
                f"Transcribe ALL spoken {source_lang} speech verbatim (preserving English tech words/URLs). "
                f"Audio duration: {c_dur:.2f}s. {vocab_note}\n"
                'Return ONLY JSON array: [{"start": 0.4, "end": 3.2, "text": "..."}]'
            )
            ok = False
            last_err = ""
            for mid in self.get_active_ordered_models():
                t0 = time.time()
                try:
                    def _call():
                        return self.client.models.generate_content(
                            model=mid,
                            contents=[types.Part.from_bytes(data=ab, mime_type="audio/mp3"), prompt],
                            config=types.GenerateContentConfig(response_mime_type="application/json"),
                        )
                    resp = _run_with_hard_timeout(_call, timeout_sec=timeout_sec)
                    raw = re.sub(r"^```(?:json)?|```$", "", (getattr(resp, "text", "") or "").strip(), flags=re.MULTILINE).strip()
                    items = json.loads(raw)
                    if isinstance(items, dict):
                        items = items.get("segments") or items.get("transcript") or []
                    for item in items:
                        s = _parse_time_to_seconds(item.get("start"))
                        e = _parse_time_to_seconds(item.get("end"))
                        txt = str(item.get("text") or item.get("bangla") or "").strip()
                        if txt and s is not None and e is not None:
                            s = max(0.0, min(s, c_dur))
                            e = max(s + 0.3, min(e, c_dur))
                            all_segs.append({
                                "start": round(s + c_start, 3),
                                "end": round(e + c_start, 3),
                                "bangla": txt,
                                "generated_by_model": mid,
                            })
                    self._record_result(mid, True, latency_sec=time.time() - t0)
                    used_models.add(mid)
                    ok = True
                    break
                except Exception as e:
                    self._record_result(mid, False, latency_sec=time.time() - t0, err_kind=_classify_api_error(str(e)), err_msg=str(e))
                    last_err = f"{mid}: {str(e)[:100]}"
            if not ok:
                raise RuntimeError(f"All Gemini models failed on chunk {ci+1}: {last_err}")

        all_segs = clean_and_normalize_segments(all_segs, max_seg_sec=12.0)
        for s in all_segs:
            s.setdefault("translated", "")
            s.setdefault("emotion", VOXCPM2_OFFICIAL_EMOTIONS[0])
            s.setdefault("speed", 1.0)
            s.setdefault("seed", 42)
            s.setdefault("version", 1)
            s.setdefault("clip_path", "")
            s.setdefault("dub_duration", 0.0)
        return all_segs, f"✅ Transcribed **{len(all_segs)} lines** via **`{', '.join(sorted(used_models))}`**."

    # ------------------------------------------------------------
    # TIMING-AWARE TRANSLATION & OFFICIAL VOXCPM2 EMOTIONS
    # ------------------------------------------------------------
    def translate_segments_auto(
        self,
        segments: List[Dict[str, Any]],
        source_lang: str = "Bengali (Bangla)",
        target_lang: str = "English",
        style_preset: str = "YouTube Pro — Confident & Natural",
        auto_failover: bool = True,
        timeout_sec: float = 45.0,
        batch_size: int = 30,
        custom_vocab: Optional[List[str]] = None,
        progress_cb=None,
    ) -> Tuple[List[Dict[str, Any]], str]:
        self.ensure_ready()
        if not segments:
            raise ValueError("No segments found to translate.")

        lang_wps = 2.45 if target_lang == "English" else 2.65
        allowed_tags_str = "\n".join(f"  - {t}" for t in VOXCPM2_OFFICIAL_EMOTIONS)
        total_batches = max(1, math.ceil(len(segments) / batch_size))
        used_models = set()
        notes = []
        prev_context = ""

        for b_idx in range(total_batches):
            if b_idx > 0:
                time.sleep(1.0)
            batch = segments[b_idx * batch_size : (b_idx + 1) * batch_size]
            payload = [
                {
                    "id": s["id"],
                    "duration_sec": round(max(0.4, float(s["end"]) - float(s["start"])), 2),
                    "max_words": max(2, int(round(max(0.6, float(s["end"]) - float(s["start"])) * lang_wps))),
                    "source": s.get("bangla", ""),
                }
                for s in batch
            ]
            vocab_hint = ", ".join((custom_vocab or [])[:80])
            prompt = (
                f"You are an expert dubbing scriptwriter translating from {source_lang} into natural, fluent spoken {target_lang}.\n"
                f"Delivery Style: {style_preset}\n"
                + (f"Known Tool/Brand Vocabulary (EXACT spellings): {vocab_hint}\n" if vocab_hint else "")
                + (f"Previous lines for continuity: {prev_context}\n" if prev_context else "")
                + "\nOFFICIAL VOXCPM2 STYLE TAGS (pick ONLY subtle natural tags from this list):\n"
                f"{allowed_tags_str}\n\n"
                "RULES:\n"
                "1. Preserve every exact `id`. Never skip or merge lines.\n"
                "2. Keep proper nouns, tool names, and URLs EXACTLY spelled (e.g., AntiGravity, VoxCPM, Kaggle, Groq, Gemini).\n"
                "3. Never mistranslate phonetically similar tech names (e.g. Bengali 'ইন্টিগ্রাভিটি' / 'এন্টি গ্রাবটি' in a coding context means 'AntiGravity', NOT 'integrity'!).\n"
                "4. Target `max_words` so voiceover sounds calm and natural — never rushed.\n"
                "5. Return ONLY a JSON array: [{\"id\": 1, \"translated\": \"...\", \"emotion\": \"...\"}]\n\n"
                f"INPUT JSON:\n{json.dumps(payload, ensure_ascii=False)}"
            )

            candidates = self.get_active_ordered_models()
            if not auto_failover:
                candidates = candidates[:1]
            batch_ok = False
            last_err = ""
            for mid in candidates:
                if progress_cb:
                    progress_cb(b_idx / total_batches, f"Translating batch {b_idx+1}/{total_batches} via {mid}...")
                t0 = time.time()
                try:
                    def _call():
                        return self.client.models.generate_content(
                            model=mid,
                            contents=prompt,
                            config=types.GenerateContentConfig(response_mime_type="application/json"),
                        )
                    resp = _run_with_hard_timeout(_call, timeout_sec=timeout_sec)
                    raw = re.sub(r"^```(?:json)?|```$", "", (getattr(resp, "text", "") or "").strip(), flags=re.MULTILINE).strip()
                    parsed = json.loads(raw)
                    if isinstance(parsed, dict):
                        parsed = parsed.get("items") or parsed.get("segments") or parsed.get("translations") or []
                    by_id = {int(x["id"]): x for x in parsed if isinstance(x, dict) and "id" in x}
                    matched = 0
                    for s in batch:
                        hit = by_id.get(int(s["id"]))
                        if hit and str(hit.get("translated", "")).strip():
                            s["translated"] = str(hit["translated"]).strip()
                            emo = str(hit.get("emotion", VOXCPM2_OFFICIAL_EMOTIONS[0])).strip().strip("()")
                            s["emotion"] = emo or VOXCPM2_OFFICIAL_EMOTIONS[0]
                            s["generated_by_model"] = mid
                            matched += 1
                    if matched == 0:
                        raise ValueError("0 valid translated IDs")
                    self._record_result(mid, True, latency_sec=time.time() - t0)
                    prev_context = " | ".join(t["translated"] for t in batch[-3:] if t.get("translated"))[:320]
                    used_models.add(mid)
                    batch_ok = True
                    break
                except Exception as e:
                    kind = _classify_api_error(str(e))
                    self._record_result(mid, False, latency_sec=time.time() - t0, err_kind=kind, err_msg=str(e))
                    last_err = f"{mid} ({kind}): {str(e)[:110]}"
                    notes.append(f"↪ Batch {b_idx+1}: `{mid}` ({kind}) → shifted")
            if not batch_ok:
                raise RuntimeError(f"All working models failed on batch {b_idx+1}. Last error: {last_err}")

        summary = f"✅ Translated **{len(segments)} lines** into **{target_lang}** using **`{', '.join(sorted(used_models))}`**."
        if notes:
            summary += "\n" + "\n".join(notes[:3])
        return segments, summary


    # ------------------------------------------------------------
    # FINAL TIMING REVIEW (check 2 of 2) — Gemini reads the Whisper audit report
    # ------------------------------------------------------------
    def review_dub_timing(
        self,
        audit_items: List[Dict[str, Any]],
        target_lang: str = "English",
        timeout_sec: float = 60.0,
    ) -> Tuple[Optional[bool], str]:
        if not audit_items:
            return None, "No timing report to review."
        self.ensure_ready()
        # Keep the prompt small: only lines that the Whisper check flagged, plus a few clean ones.
        flagged = [i for i in audit_items if i.get("problem")]
        sample = [i for i in audit_items if not i.get("problem")][:5]
        payload = flagged[:25] + sample
        prompt = (
            f"You are the quality checker of an automated dubbing pipeline. Target language: {target_lang}.\n"
            "A local Whisper large-v3 pass listened to the final dubbed mix. Each item compares the scripted line "
            "with the words actually heard at that time on the timeline.\n"
            "Decide if the dub is safe to publish, or if a line needs a timing fix.\n"
            "RULES:\n"
            "1. A line is fine when the heard words clearly match the script, even with small spelling differences.\n"
            "2. A line needs a timing fix only if the voice is missing, cut off, or far from its slot (more than 0.6s).\n"
            "3. Never ask to change the meaning of a line. Only timing.\n"
            'Return ONLY JSON: {"ok": true/false, "issues": [{"id": 3, "problem": "..."}], "summary": "one sentence"}\n\n'
            f"INPUT JSON:\n{json.dumps(payload, ensure_ascii=False)}"
        )
        last_err = ""
        for mid in self.get_active_ordered_models():
            t0 = time.time()
            try:
                def _call():
                    return self.client.models.generate_content(
                        model=mid,
                        contents=prompt,
                        config=types.GenerateContentConfig(response_mime_type="application/json"),
                    )
                resp = _run_with_hard_timeout(_call, timeout_sec=timeout_sec)
                raw = re.sub(r"^```(?:json)?|```$", "", (getattr(resp, "text", "") or "").strip(), flags=re.MULTILINE).strip()
                data = json.loads(raw)
                ok = bool(data.get("ok", False))
                issues = data.get("issues") or []
                summary = str(data.get("summary") or "").strip()
                self._record_result(mid, True, latency_sec=time.time() - t0)
                lines = [f"✅ Gemini final review: {summary or 'no problems found'}"] if ok else [f"⚠️ Gemini final review: {summary or 'fixes suggested'}"]
                for it in issues[:6]:
                    lines.append(f"   • line {it.get('id')} — {str(it.get('problem'))[:120]}")
                return ok, "\n".join(lines) + f"  _(model: `{mid}`)_"
            except Exception as e:
                self._record_result(mid, False, latency_sec=time.time() - t0, err_kind=_classify_api_error(str(e)), err_msg=str(e))
                last_err = f"{mid}: {str(e)[:100]}"
        return None, f"⚠️ Gemini final review skipped ({last_err[:120]}) — the Whisper check above is the result to trust."


# ============================================================
# GROQ WHISPER ENGINE (FIXED HTTP 403/1010 USER-AGENT + CHUNKING + FALLBACK)
# ============================================================
_GROQ_USER_AGENT = "StudioDubAI/3.0 (Mozilla/5.0 compatible)"


def test_groq_api_key(groq_api_key: str = "") -> Tuple[bool, str]:
    key = (groq_api_key or SETTINGS_MGR.get("groq_api_key", "") or DEFAULT_GROQ_API_KEY).strip()
    if not key:
        return False, "⚠️ Enter a Groq API Key first."
    req = urllib.request.Request(
        "https://api.groq.com/openai/v1/models",
        headers={
            "Authorization": f"Bearer {key}",
            "User-Agent": _GROQ_USER_AGENT,
            "Accept": "application/json",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        w_models = sorted([m["id"] for m in data.get("data", []) if "whisper" in str(m.get("id", "")).lower()])
        if w_models:
            return True, f"✅ Groq Connected! Whisper models: `{', '.join(w_models)}`"
        return True, "✅ Groq Connected (no Whisper model IDs listed)."
    except urllib.error.HTTPError as e:
        err_body = ""
        try:
            err_body = e.read().decode("utf-8", errors="ignore")[:200]
        except Exception:
            pass
        return False, f"❌ Groq HTTP {e.code}: `{err_body or e.reason}`"
    except Exception as e:
        return False, f"❌ Groq Connection Error: `{str(e)[:180]}`"


def _groq_transcribe_single_file(mp3_path: str, model_id: str, lang_code: Optional[str], custom_vocab: List[str], key: str) -> Dict[str, Any]:
    boundary = "----StudioDubGroqBoundary"
    parts = []
    def _add_field(name: str, val: str):
        parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{val}\r\n".encode("utf-8"))
    _add_field("model", model_id)
    _add_field("response_format", "verbose_json")
    _add_field("temperature", "0")
    if lang_code:
        _add_field("language", lang_code)
    if custom_vocab:
        _add_field("prompt", ", ".join(custom_vocab[:60]))
    with open(mp3_path, "rb") as f:
        fdata = f.read()
    parts.append(
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"audio.mp3\"\r\nContent-Type: audio/mpeg\r\n\r\n".encode("utf-8")
        + fdata
        + f"\r\n--{boundary}--\r\n".encode("utf-8")
    )
    body = b"".join(parts)
    req = urllib.request.Request(
        "https://api.groq.com/openai/v1/audio/transcriptions",
        data=body,
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "User-Agent": _GROQ_USER_AGENT,
            "Accept": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        err_body = ""
        try:
            err_body = e.read().decode("utf-8", errors="ignore")[:300]
        except Exception:
            pass
        raise RuntimeError(f"Groq HTTP {e.code}: {err_body or e.reason}")


def transcribe_groq_whisper_backup(audio_path: str, source_lang: str, custom_vocab: List[str], groq_api_key: str) -> Tuple[List[Dict[str, Any]], str]:
    key = (groq_api_key or SETTINGS_MGR.get("groq_api_key", "") or DEFAULT_GROQ_API_KEY).strip()
    if not key:
        raise ValueError("Groq API Key not configured.")
    lang_code = LANG_TO_WHISPER_CODE.get(source_lang)

    # Probe duration and chunk if > 10 minutes (keeps every upload well below Groq's 25MB limit!)
    try:
        total_dur = float(subprocess.check_output([
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", audio_path
        ]).decode().strip())
    except Exception:
        total_dur = 0.0

    chunk_sec = 600.0
    if total_dur > chunk_sec:
        n_chunks = int(math.ceil(total_dur / chunk_sec))
    else:
        n_chunks = 1

    tmp_dir = os.path.join(PROJECT_DIR, "groq_chunks")
    os.makedirs(tmp_dir, exist_ok=True)
    segments: List[Dict[str, Any]] = []
    used_models = set()
    # Heavy model only. The light turbo model was removed on purpose: slower but safer
    # recognition on noisy laptop/phone recordings.
    groq_models = ["whisper-large-v3"]

    for ci in range(n_chunks):
        c_start = ci * chunk_sec
        c_mp3 = os.path.join(tmp_dir, f"groq_{ci:03d}.mp3")
        cmd = ["ffmpeg", "-y", "-v", "error"]
        if n_chunks > 1:
            cmd += ["-ss", f"{c_start:.2f}", "-t", f"{chunk_sec:.2f}"]
        cmd += ["-i", audio_path, "-vn", "-ac", "1", "-ar", "16000", "-b:a", "48k", c_mp3]
        subprocess.check_call(cmd)

        data = None
        last_err = ""
        used_m = groq_models[0]
        for gm in groq_models:
            try:
                data = _groq_transcribe_single_file(c_mp3, gm, lang_code, custom_vocab, key)
                used_m = gm
                used_models.add(gm)
                break
            except Exception as ge:
                last_err = f"{gm}: {str(ge)[:180]}"
        if data is None:
            raise RuntimeError(f"Groq Whisper failed on chunk {ci+1}/{n_chunks}: {last_err}")

        raw_segs = data.get("segments") or []
        if not raw_segs and str(data.get("text", "")).strip():
            raw_segs = [{"start": 0.0, "end": max(1.0, min(chunk_sec, total_dur - c_start) if total_dur else 5.0), "text": data["text"]}]

        for s in raw_segs:
            txt = str(s.get("text", "")).strip()
            if not txt:
                continue
            st = round(float(s.get("start", 0.0)) + c_start, 3)
            en = round(max(st + 0.3, float(s.get("end", float(s.get("start", 0.0)) + 1.0)) + c_start), 3)
            segments.append({
                "id": len(segments) + 1,
                "start": st,
                "end": en,
                "duration": round(en - st, 2),
                "bangla": txt,
                "translated": "",
                "emotion": VOXCPM2_OFFICIAL_EMOTIONS[0],
                "speed": 1.0,
                "seed": 42,
                "version": 1,
                "clip_path": "",
                "dub_duration": 0.0,
                "generated_by_model": f"groq/{used_m}",
            })

    segments = clean_and_normalize_segments(segments, max_seg_sec=12.0)
    models_label = ", ".join(sorted(used_models)) or "whisper-large-v3"
    return segments, f"✅ Transcribed **{len(segments)} lines** via **`groq/{models_label}`**."


GEMINI_MGR = GeminiSmartClient(SETTINGS_MGR.get("gemini_api_key", ""))
if GEMINI_MGR.api_key and not GEMINI_MGR.working_models:
    print("🧠 Scanning ALL eligible Gemini models live via API (same check as 'Test Working Models')...")
    _scan = GEMINI_MGR.scan_working_models(GEMINI_MGR.api_key)
    print(_scan["status_md"])
elif GEMINI_MGR.working_models:
    print(f"🧠 Loaded {len(GEMINI_MGR.working_models)} live-verified Gemini models from cache: {GEMINI_MGR.working_models[:6]}")
else:
    print("🧠 Gemini Manager Ready — add your GEMINI_API_KEY in Kaggle Secrets or Settings to scan all working models live.")

if SETTINGS_MGR.get("groq_api_key"):
    _g_ok, _g_msg = test_groq_api_key(SETTINGS_MGR.get("groq_api_key", ""))
    print(_g_msg)
