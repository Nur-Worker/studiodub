# StudioDub AI — source repo

This repo holds the app code. The Kaggle notebook only downloads this repo and
runs `main.py`, so the notebook stays small and the code is easy to change.

## Files

| File | What it does |
|---|---|
| `main.py` | Entry point. Loads every part in order, then starts Gradio and prints the `gradio.live` link. |
| `studiodub/config.py` | Folders, secrets (Kaggle Secrets / env), GPU self-test. |
| `studiodub/envsetup.py` | `pip install` of the packages, CUDA 12 libraries for Whisper, library checks. |
| `studiodub/utils.py` | Settings, Gemini/Groq clients, transcript utilities, ZIP export, final render. |
| `studiodub/engine.py` | VoxCPM2, Edge TTS, faster-whisper, voice cloning, GPU worker. |
| `studiodub/ui.py` | The Gradio pages and all button handlers. |

## Run

On Kaggle (GPU T4 x2, Internet On):

```bash
git clone --depth 1 https://github.com/<your-name>/studiodub.git /kaggle/temp/studiodub-src
cd /kaggle/temp/studiodub-src
python -u main.py
```

Locally on a machine with a GPU it works the same way.

## Keys — never in this repo

No API key is stored here. The Kaggle notebook sets `GEMINI_API_KEY` and
`GROQ_API_KEY` as environment variables before it starts `main.py`. The app reads
them in this order:

1. Kaggle Secrets: `GEMINI_API_KEY`, `GROQ_API_KEY`, `HF_TOKEN`
2. Environment variables with the same names (this is what the notebook uses)
3. The Settings page inside the app (saved to `/kaggle/working/studiodub/settings.json`)

Keep the repo **public** if you have no wish for tokens. If the repo is private,
add a `GITHUB_TOKEN` secret in Kaggle (a GitHub token with read access).

## Change the code

1. Edit a file here (or ask for the change).
2. Commit and push.
3. In Kaggle, run the notebook again. It clones the newest version.

## Speech engine order

1. **Bangla Whisper medium** — default. Local GPU, no API, no request limit.
   Model: `OmiKhan/bangla-asr-whisper-medium-ct2` (Apache-2.0). It is a Whisper-medium
   fine-tuned on ~300 h of Bangla media speech, Kathbath, Common Voice and FLEURS.
   Its card reports about 11–12 % WER on Bangla test sets. Runs on one T4 in float16.
   If it fails, the app falls back to Whisper `large-v3` by itself.
2. **Whisper `large-v3`** — local GPU, for other languages or as a second opinion.
3. **Groq** — still there, but off by default: its free tier allows only ~10 requests
   per minute, so a long video needs many waits.
4. Optional Gemini audio + keyframe check after that, and the final timing check.

The light `large-v3-turbo` model is removed on purpose. Only heavy models are used.
Speech detection runs with a lower voice gate and longer padding, so soft speech in
laptop/phone recordings is kept. Both GPUs stay free for the dubbing voice model.

## Final double check

After **Render Final Video**:

1. Local Whisper `large-v3` listens to the dubbed mix and compares each line with its time slot.
2. Lines that start too far from their slot are moved once and the video is rendered again.
3. Whisper listens again, then Gemini reviews the timing report.

## Note about the `# Namespace bridge` blocks

`utils.py`, `engine.py` and `ui.py` start with a small block that copies the
names of the earlier files into the module. The app was one notebook before, so
the code below that block uses those names unchanged. New code can use normal
`from studiodub.x import y` imports.
