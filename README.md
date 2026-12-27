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

No API key is stored here. The app reads them in this order:

1. Kaggle Secrets: `GEMINI_API_KEY`, `GROQ_API_KEY`, `HF_TOKEN`
2. Environment variables with the same names
3. The Settings page inside the app (saved to `/kaggle/working/studiodub/settings.json`)

Keep the repo **public** if you have no wish for tokens. If the repo is private,
add a `GITHUB_TOKEN` secret in Kaggle (a GitHub token with read access).

## Change the code

1. Edit a file here (or ask for the change).
2. Commit and push.
3. In Kaggle, run the notebook again. It clones the newest version.

## Note about the `# Namespace bridge` blocks

`utils.py`, `engine.py` and `ui.py` start with a small block that copies the
names of the earlier files into the module. The app was one notebook before, so
the code below that block uses those names unchanged. New code can use normal
`from studiodub.x import y` imports.
