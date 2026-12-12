# AI Writing Assistant

A Python app that writes **blog posts, emails, code explanations, and social
media posts** using the **OpenAI** or **Google Gemini** API — with prompt
templates per task, temperature/top-p controls, and multi-format output
(Markdown, plain text, HTML, JSON).

It also runs **with no API key at all**: the built-in offline *Demo (Mock)*
provider generates sample output, so you can explore the whole UI for free.

```
AI-Writing-Assistant/
├── app.py               # Streamlit web UI
├── cli.py               # Command-line interface
├── assistant/
│   ├── templates.py     # Prompt templates (blog / email / code / social)
│   ├── providers.py     # OpenAI, Gemini, Demo providers
│   ├── formatter.py     # Markdown / plain / HTML / JSON output
│   └── core.py          # Orchestration (template + provider + settings)
├── tests/
│   └── test_assistant.py
├── requirements.txt
├── .env.example         # Copy to .env and add your keys
└── run.bat              # Windows double-click launcher
```

## Quick start

### 1. Install

```powershell
cd "AI-Writing-Assistant"
py -m pip install -r requirements.txt
```

(Python 3.10+ recommended; `py` is the Windows launcher — use `python3` on
macOS/Linux.)

### 2a. Run the web UI

```powershell
streamlit run app.py
# ...or just double-click run.bat on Windows
```

Then open the URL Streamlit prints (usually http://localhost:8501).

### 2b. Or use the CLI

```powershell
python cli.py --list-templates
python cli.py --template blog --field topic="Benefits of morning exercise"
python cli.py --template code --field code=@my_snippet.py --field level=Beginner
python cli.py --template social --format html --output post.html --field message="We shipped v2!" --field platform=LinkedIn
```

Run `python cli.py --help` for all options. Any template field can be set
with `--field key=value` (repeatable); `--field code=@file.py` reads from a file.

## API keys (for live output)

| Provider | Where to get a key | Env var | Default model |
|---|---|---|---|
| OpenAI | https://platform.openai.com/api-keys | `OPENAI_API_KEY` | `gpt-4o-mini` |
| Google Gemini | https://aistudio.google.com/apikey | `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) | `gemini-2.0-flash` |

Copy `.env.example` to `.env` and fill in a key, **or** paste a key into the
sidebar (sidebar keys never leave your machine / are never saved). With
provider set to **Auto**, the app picks OpenAI if its key is present, else
Gemini, else Demo.

## Features

### Prompt templates

| Template | Fields include | Suggested temp |
|---|---|---|
| **Blog Writing** | topic, audience, tone, length, SEO keywords, outline toggle | 0.7 |
| **Email Drafting** | type (professional/follow-up/apology/…), recipient, subject, key points, tone, sign-off | 0.4 |
| **Code Explanation** | language, code snippet, reader level, focus (explain / debug / simplify), example toggle | 0.2 |
| **Social Media Posts** | platform (X / LinkedIn / Instagram / Facebook), message, tone, hashtags toggle, call to action | 1.0 |

Each template has a dedicated system prompt (role + rules) and builds a
structured user prompt from your inputs. The UI form is generated from the
template definition, so adding a field in `templates.py` updates both the
web UI and `--list-templates` automatically.

### Temperature controls

- **Temperature slider (0.0–2.0)** in the sidebar, plus one-click presets:
  **Precise 0.2 · Balanced 0.7 · Creative 1.2**.
- Each template ships a sensible default (low for code/email accuracy, high
  for social/blog creativity); your slider value overrides it.
- **Top P** slider (0–1, default 0.9) and **Max tokens** slider (128–4096).
  Rule of thumb: adjust temperature *or* top-p, not both aggressively.
- CLI equivalents: `--temperature`, `--top-p`, `--max-tokens`.
  Out-of-range temperatures are clamped to 0.0–2.0 rather than erroring.

### Output formatting

Pick a format in the sidebar (`--format` on the CLI):

- **Markdown** — rendered preview in the UI, ready to paste into a blog/CMS.
- **Plain text** — `.txt`, markup stripped.
- **HTML** — clean `<article>` snippet (headings, lists, bold, code blocks).
- **JSON** — `{template, format, content, plain_text, metadata}` for use in
  other apps/scripts.

Results also show **Preview / Formatted source / Prompts used** tabs, a
**Download** button, and a per-session **History**.

## Using it as a library

```python
from assistant import WritingAssistant

assistant = WritingAssistant(
    provider_name="auto",      # auto | openai | gemini | mock
    temperature=0.7,           # optional; None = template default
    output_format="markdown",  # markdown | plain | html | json
)
result = assistant.generate("blog", {"topic": "Learning Japanese daily"})
print(result.formatted_text)
print(result.user_prompt)      # inspect exactly what was sent to the model
```

## Tests

```powershell
py -m pytest tests/ -q
```

Tests cover template prompts, required-field validation, temperature
defaults/clamping, all four output formats, the provider factory, and a
full mock end-to-end run for every template — no network or keys needed.

## Notes

- The Demo provider never calls the network; its output is a realistic stub
  so the app (and tests) work offline. Switch to OpenAI/Gemini for real text.
- Real-provider errors (missing key/SDK, API failures) are shown as clear
  messages in the UI/CLI instead of stack traces.
- Model names are editable in the sidebar / `--model`, so new models work
  without code changes.
