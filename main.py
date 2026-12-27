"""StudioDub AI — single entry point.

Run:  python main.py

Order: settings and GPU check -> pip installs -> app code -> Gradio launch.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import studiodub.config    # noqa: E402,F401  (dirs, secrets, GPU self-test)
import studiodub.envsetup  # noqa: E402,F401  (pip installs, CUDA 12 libs)
import studiodub.utils     # noqa: E402,F401
import studiodub.engine    # noqa: E402,F401  (VoxCPM, Whisper, render)
from studiodub import ui as _ui  # noqa: E402

globals().update({_k: _v for _k, _v in vars(_ui).items() if not _k.startswith("__")})

# ---------------------------------------------------------------------------
# Launch
# ---------------------------------------------------------------------------
_launch_sig = inspect.signature(demo.launch)
_launch_kw = {"share": True, "debug": False, "show_error": True, "allowed_paths": [WORK_DIR]}
if "theme" not in _blocks_sig.parameters and "theme" in _launch_sig.parameters:
    _launch_kw["theme"] = _studio_theme
if "css" not in _blocks_sig.parameters and "css" in _launch_sig.parameters:
    _launch_kw["css"] = CUSTOM_CSS
if "head" in _launch_sig.parameters:
    _launch_kw["head"] = _VIEWPORT_HEAD
if "js" in _launch_sig.parameters:
    _launch_kw["js"] = _NLE_JS_FN

# Start non-blocking background download of VoxCPM2 + Edge TTS voices right away!
start_background_model_prefetch()

print("🚀 Launching AI Dub Studio Pro v3 — open the public gradio.live link below (VoxCPM2 pre-downloads in background!)")
with demo:
    demo.load(fn=None, js=_NLE_JS_FN)
try:
    demo.queue().launch(**_launch_kw)
except Exception as _launch_err:
    print(f"⚠️ Public share link failed ({str(_launch_err)[:160]}). Retrying without share...")
    _launch_kw["share"] = False
    demo.queue().launch(**_launch_kw)
