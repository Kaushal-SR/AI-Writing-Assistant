"""Model providers: OpenAI, Google Gemini, and an offline Demo (Mock).

All providers share one interface:

    generate(system, user, *, temperature, top_p, max_tokens,
             template_id=None, values=None) -> str

Real providers ignore ``template_id``/``values``; the mock uses them to
produce plausible, template-aware output so the app is fully usable
(and testable) without any API key or network.
"""

from __future__ import annotations

import os
from typing import Any, Protocol


class ProviderError(Exception):
    """Raised when a real provider cannot be used (no SDK / no key / API error)."""


class Provider(Protocol):
    name: str
    model: str

    def generate(self, system: str, user: str, *, temperature: float,
                 top_p: float, max_tokens: int,
                 template_id: str | None = None,
                 values: dict[str, Any] | None = None) -> str: ...


def _creativity_note(temperature: float) -> str:
    if temperature <= 0.3:
        return "precise and factual"
    if temperature <= 0.8:
        return "balanced"
    if temperature <= 1.3:
        return "creative"
    return "highly inventive"


# ---------------------------------------------------------------------------
# Demo / Mock provider (no key, no network)
# ---------------------------------------------------------------------------

class MockProvider:
    name = "Demo (Mock)"
    model = "mock-offline"

    def generate(self, system, user, *, temperature=0.7, top_p=0.9,
                 max_tokens=800, template_id=None, values=None) -> str:
        v = values or {}
        handler = {
            "blog": self._blog,
            "email": self._email,
            "code": self._code,
            "social": self._social,
        }.get(template_id or "")
        if handler:
            return handler(v)
        return (f"# Demo output\n\nThis is offline demo text generated without an "
                f"API key (creativity: {_creativity_note(temperature)}).\n\n"
                f"Prompt received:\n\n{user[:600]}")

    # -- per-template demo output ---------------------------------------
    @staticmethod
    def _blog(v: dict[str, Any]) -> str:
        topic = v.get("topic") or "your topic"
        outline = ""
        if v.get("include_outline", True):
            outline = ("## Outline\n\n- Why it matters\n- The essentials, step by step\n"
                       "- Common mistakes to avoid\n- Getting started today\n\n")
        keywords = v.get("keywords") or ""
        kw_line = f" It draws on {keywords}." if keywords else ""
        return (
            f"# {topic.title()}: A Practical Guide\n\n"
            f"{outline}"
            f"## Introduction\n\n"
            f"{topic} is easier to approach than it first looks. In this "
            f"{(v.get('tone') or 'friendly').lower()} guide for "
            f"{(v.get('audience') or 'general readers').lower()}, we break it "
            f"down into simple, repeatable steps.{kw_line}\n\n"
            f"## Why It Matters\n\n"
            f"Small, consistent progress beats occasional bursts of effort. "
            f"Start with one clear goal, give it a fixed place in your day, "
            f"and review your progress weekly.\n\n"
            f"## The Essentials, Step by Step\n\n"
            f"- **Pick one starting point** and define what 'done' looks like.\n"
            f"- **Keep sessions short but daily** - consistency builds momentum.\n"
            f"- **Track what works** and adjust every week.\n\n"
            f"## Common Mistakes to Avoid\n\n"
            f"Trying to do everything at once is the fastest way to stall. "
            f"Choose the smallest useful step, finish it, then move on.\n\n"
            f"## Conclusion\n\n"
            f"You do not need perfect conditions to begin - you need a first "
            f"step you can repeat tomorrow. Pick yours today and take it.\n"
        )

    @staticmethod
    def _email(v: dict[str, Any]) -> str:
        recipient = v.get("recipient_name") or "there"
        subject = v.get("subject") or "Update"
        points_raw = str(v.get("key_points") or "").strip()
        bullets = "\n".join(
            f"- {p.lstrip('- ').strip()}" for p in points_raw.splitlines() if p.strip()
        ) or "- Please let me know if this works for you."
        sender = v.get("sender_name") or "[Your Name]"
        tone_openings = {
            "Formal": "Dear",
            "Apologetic": "Dear",
        }
        opening_word = tone_openings.get(v.get("tone", ""), "Hi")
        apologies = ("\nI sincerely apologize for any inconvenience this may "
                     "cause, and I appreciate your understanding.\n" if (v.get("tone") == "Apologetic" or v.get("email_type") == "Apology") else "")
        return (
            f"Subject: {subject}\n\n"
            f"{opening_word} {recipient},\n\n"
            f"I hope you are well. I am writing regarding: {subject.lower()}.{apologies}\n\n"
            f"{bullets}\n\n"
            f"Please let me know if you have any questions or if anything "
            f"needs adjusting. I look forward to hearing from you.\n\n"
            f"Best regards,\n{sender}\n"
        )

    @staticmethod
    def _code(v: dict[str, Any]) -> str:
        lang = v.get("language") or "Python"
        code = str(v.get("code") or "").strip()
        level = (v.get("level") or "Beginner").lower()
        first_lines = "\n".join(code.splitlines()[:3])
        example = ("\n## Example usage\n\nRun the snippet as-is, then try "
                   "changing the inputs to see how the output changes.\n"
                   if v.get("include_examples", True) else "")
        focus = v.get("focus") or "Explain step-by-step"
        if "bug" in str(focus).lower():
            focus_text = ("No obvious syntax errors stand out. Check edge cases: "
                          "empty input, unexpected types, and boundary values.")
        elif "simplify" in str(focus).lower() or "refactor" in str(focus).lower():
            focus_text = ("The clearest simplification is to name the intermediate "
                          "steps, remove duplication, and keep one responsibility per block.")
        else:
            focus_text = ("Read it top to bottom: each line builds on the last. "
                          "The final line produces the visible result.")
        return (
            f"## Overview\n\n"
            f"This {lang} snippet ({focus.lower()}, for a {level} reader) "
            f"does one clear job. {focus_text}\n\n"
            f"## Step-by-step walkthrough\n\n"
            f"The code starts like this:\n\n"
            f"```{lang.lower()}\n{first_lines}\n```\n\n"
            f"1. **Setup lines** prepare the data or function.\n"
            f"2. **Core logic** transforms or checks that data.\n"
            f"3. **Output line** prints or returns the result.\n\n"
            f"## Key concepts\n\n"
            f"- Inputs and outputs\n- Control flow (order of execution)\n"
            f"- Naming: descriptive names make the purpose obvious\n\n"
            f"## Pitfalls to watch\n\n"
            f"- Off-by-one and empty-input edge cases\n"
            f"- Mutable defaults / shared state (language-dependent)\n"
            f"{example}"
        )

    @staticmethod
    def _social(v: dict[str, Any]) -> str:
        message = (v.get("message") or "Something exciting is happening.").strip()
        platform = v.get("platform") or "LinkedIn"
        cta = v.get("call_to_action") or ""
        hashtags = "\n\n#Learning #Growth #Community" if v.get("include_hashtags", True) else ""
        if platform.startswith("X"):
            post = message
        elif platform == "LinkedIn":
            post = f"{message}\n\nSmall steps, done daily, add up fast.\n"
        elif platform == "Instagram":
            post = f"{message}\n\nSave this for later - and tag someone who needs it.\n"
        else:
            post = f"{message}\n\nThanks for being part of this!\n"
        if cta:
            post = f"{post}\n{cta}\n"
        return post.rstrip() + hashtags + "\n"


# ---------------------------------------------------------------------------
# OpenAI provider
# ---------------------------------------------------------------------------

class OpenAIProvider:
    name = "OpenAI"
    def __init__(self, api_key: str | None = None, model: str = "gpt-4o-mini") -> None:
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.model = model or "gpt-4o-mini"

    def generate(self, system, user, *, temperature=0.7, top_p=0.9,
                 max_tokens=800, template_id=None, values=None) -> str:
        if not self.api_key:
            raise ProviderError(
                "No OpenAI API key found. Set OPENAI_API_KEY (see .env.example) "
                "or paste one in the sidebar, or switch to the Demo provider.")
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ProviderError(
                "The 'openai' package is not installed. Run: pip install openai"
            ) from exc
        try:
            client = OpenAI(api_key=self.api_key)
            resp = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
            )
            return resp.choices[0].message.content.strip()
        except ProviderError:
            raise
        except Exception as exc:  # API / network errors: surface, don't crash silently
            raise ProviderError(f"OpenAI request failed: {exc}") from exc


# ---------------------------------------------------------------------------
# Google Gemini provider (supports both the new and legacy SDKs)
# ---------------------------------------------------------------------------

class GeminiProvider:
    name = "Google Gemini"
    def __init__(self, api_key: str | None = None, model: str = "gemini-2.0-flash") -> None:
        self.api_key = (api_key or os.getenv("GEMINI_API_KEY")
                        or os.getenv("GOOGLE_API_KEY", ""))
        self.model = model or "gemini-2.0-flash"

    def generate(self, system, user, *, temperature=0.7, top_p=0.9,
                 max_tokens=800, template_id=None, values=None) -> str:
        if not self.api_key:
            raise ProviderError(
                "No Gemini API key found. Set GEMINI_API_KEY (see .env.example) "
                "or paste one in the sidebar, or switch to the Demo provider.")
        # Preferred: google-genai (new SDK)
        try:
            from google import genai
            from google.genai import types
        except ImportError:
            return self._generate_legacy(system, user, temperature, top_p, max_tokens)
        try:
            client = genai.Client(api_key=self.api_key)
            resp = client.models.generate_content(
                model=self.model,
                contents=user,
                config=types.GenerateContentConfig(
                    system_instruction=system,
                    temperature=temperature,
                    top_p=top_p,
                    max_output_tokens=max_tokens,
                ),
            )
            return (resp.text or "").strip()
        except Exception as exc:
            raise ProviderError(f"Gemini request failed: {exc}") from exc

    def _generate_legacy(self, system, user, temperature, top_p, max_tokens) -> str:
        try:
            import google.generativeai as legacy_genai
        except ImportError as exc:
            raise ProviderError(
                "Neither 'google-genai' nor 'google-generativeai' is installed. "
                "Run: pip install google-genai") from exc
        try:
            legacy_genai.configure(api_key=self.api_key)
            model = legacy_genai.GenerativeModel(
                model_name=self.model,
                system_instruction=system,
                generation_config={
                    "temperature": temperature,
                    "top_p": top_p,
                    "max_output_tokens": max_tokens,
                },
            )
            resp = model.generate_content(user)
            return (resp.text or "").strip()
        except Exception as exc:
            raise ProviderError(f"Gemini request failed: {exc}") from exc


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def _has_openai_key(explicit: str | None) -> bool:
    return bool(explicit or os.getenv("OPENAI_API_KEY"))

def _has_gemini_key(explicit: str | None) -> bool:
    return bool(explicit or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))


def get_provider(name: str = "auto", *, api_key: str | None = None,
                 model: str | None = None) -> Provider:
    """Create a provider by name: 'openai' | 'gemini' | 'mock'/'demo' | 'auto'.

    'auto' picks OpenAI if its key exists, else Gemini if its key exists,
    else the offline Demo provider - so the app always runs.
    """
    key = (name or "auto").strip().lower()
    if key in ("mock", "demo", "demo (mock)"):
        return MockProvider()
    if key == "openai":
        return OpenAIProvider(api_key=api_key, model=model or "gpt-4o-mini")
    if key in ("gemini", "google", "google gemini"):
        return GeminiProvider(api_key=api_key, model=model or "gemini-2.0-flash")
    if key == "auto":
        if _has_openai_key(api_key):
            return OpenAIProvider(api_key=api_key, model=model or "gpt-4o-mini")
        if _has_gemini_key(api_key):
            return GeminiProvider(api_key=api_key, model=model or "gemini-2.0-flash")
        return MockProvider()
    raise ProviderError(
        f"Unknown provider '{name}'. Choose: auto, openai, gemini, mock.")
