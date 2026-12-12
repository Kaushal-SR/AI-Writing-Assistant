"""Prompt templates for the AI Writing Assistant.

Each template owns:
  * the form fields the UI should render,
  * the system prompt (role / rules for the model),
  * a builder that turns the user's field values into a user prompt,
  * a sensible default temperature (the user can always override it).
"""

from __future__ import annotations

from dataclasses import dataclass, field as dc_field
from typing import Any


@dataclass(frozen=True)
class FieldDef:
    name: str
    label: str
    kind: str = "text"  # text | textarea | select | checkbox
    options: tuple[str, ...] = ()
    default: Any = ""
    placeholder: str = ""
    help: str = ""
    required: bool = False


@dataclass(frozen=True)
class PromptTemplate:
    id: str
    name: str
    description: str
    default_temperature: float
    temperature_hint: str
    fields: tuple[FieldDef, ...]

    def defaults(self) -> dict[str, Any]:
        return {f.name: f.default for f in self.fields}

    def merged_values(self, values: dict[str, Any] | None) -> dict[str, Any]:
        """Field defaults overlaid with user values (unknown keys kept)."""
        merged = self.defaults()
        if values:
            merged.update({k: v for k, v in values.items() if v is not None})
        return merged

    # -- prompt building -------------------------------------------------
    def build_system_prompt(self, values: dict[str, Any]) -> str:
        return _SYSTEM_PROMPTS[self.id]

    def build_user_prompt(self, values: dict[str, Any]) -> str:
        builder = _USER_BUILDERS[self.id]
        return builder(self.merged_values(values))

    def validate(self, values: dict[str, Any]) -> None:
        vals = self.merged_values(values)
        for f in self.fields:
            if f.required:
                val = vals.get(f.name)
                if val is None or (isinstance(val, str) and not val.strip()):
                    raise ValueError(f"'{f.label}' is required for {self.name}.")


# ---------------------------------------------------------------------------
# Field definitions
# ---------------------------------------------------------------------------

BLOG = PromptTemplate(
    id="blog",
    name="Blog Writing",
    description="SEO-friendly articles with structure, headings and a clear CTA.",
    default_temperature=0.7,
    temperature_hint="Balanced creativity works well for most articles.",
    fields=(
        FieldDef("topic", "Topic", default="The future of remote work",
                 placeholder="e.g. How to start learning Japanese in 30 minutes a day",
                 required=True),
        FieldDef("audience", "Target audience", kind="select",
                 options=("General readers", "Beginners", "Professionals",
                          "Students", "Technical audience"),
                 default="General readers"),
        FieldDef("tone", "Tone", kind="select",
                 options=("Professional", "Friendly", "Conversational",
                          "Persuasive", "Educational"),
                 default="Friendly"),
        FieldDef("length", "Length", kind="select",
                 options=("Short (~400 words)", "Medium (~800 words)",
                          "Long (~1200 words)"),
                 default="Medium (~800 words)"),
        FieldDef("keywords", "SEO keywords (comma-separated, optional)",
                 placeholder="e.g. remote work, productivity, async teams"),
        FieldDef("include_outline", "Include a short outline first",
                 kind="checkbox", default=True),
    ),
)

EMAIL = PromptTemplate(
    id="email",
    name="Email Drafting",
    description="Polished emails for professional, follow-up, apology and more.",
    default_temperature=0.4,
    temperature_hint="Lower temperature keeps emails precise and professional.",
    fields=(
        FieldDef("email_type", "Email type", kind="select",
                 options=("Professional", "Follow-up", "Apology",
                          "Introduction", "Reminder", "Thank-you"),
                 default="Professional"),
        FieldDef("recipient_name", "Recipient name",
                 placeholder="e.g. Ms. Tanaka", default=""),
        FieldDef("subject", "Subject line", default="Project update",
                 placeholder="e.g. Project update and next steps", required=True),
        FieldDef("key_points", "Key points to include", kind="textarea",
                 placeholder="One point per line, e.g.\n- The draft is ready for review\n- Deadline moved to Friday",
                 default="The project is on track.\nWe would like your feedback by Friday."),
        FieldDef("tone", "Tone", kind="select",
                 options=("Formal", "Friendly", "Polite", "Urgent", "Apologetic"),
                 default="Polite"),
        FieldDef("sender_name", "Your name (sign-off)", placeholder="e.g. Alex Morgan",
                 default=""),
    ),
)

CODE = PromptTemplate(
    id="code",
    name="Code Explanation",
    description="Step-by-step code explanations tuned to the reader's level.",
    default_temperature=0.2,
    temperature_hint="Low temperature keeps explanations accurate and factual.",
    fields=(
        FieldDef("language", "Language", kind="select",
                 options=("Python", "JavaScript", "TypeScript", "Java",
                          "C++", "Go", "Other"),
                 default="Python"),
        FieldDef("code", "Code snippet", kind="textarea", required=True,
                 placeholder="Paste the code you want explained...",
                 default="def greet(name):\n    return f\"Hello, {name}!\"\n\nprint(greet(\"Sam\"))"),
        FieldDef("level", "Reader level", kind="select",
                 options=("Beginner", "Intermediate", "Advanced"),
                 default="Beginner"),
        FieldDef("focus", "Focus", kind="select",
                 options=("Explain step-by-step", "Explain + mini examples",
                          "Find bugs / issues", "Simplify / refactor suggestions"),
                 default="Explain step-by-step"),
        FieldDef("include_examples", "Include a small usage example",
                 kind="checkbox", default=True),
    ),
)

SOCIAL = PromptTemplate(
    id="social",
    name="Social Media Posts",
    description="Platform-ready posts for X, LinkedIn, Instagram and Facebook.",
    default_temperature=1.0,
    temperature_hint="Higher temperature gives posts more personality and sparkle.",
    fields=(
        FieldDef("platform", "Platform", kind="select",
                 options=("X (Twitter)", "LinkedIn", "Instagram", "Facebook"),
                 default="LinkedIn"),
        FieldDef("message", "Main message / topic", kind="textarea", required=True,
                 placeholder="What should the post say?",
                 default="We just launched a free 7-day study challenge to help learners build a daily habit."),
        FieldDef("tone", "Tone", kind="select",
                 options=("Professional", "Casual", "Witty", "Inspirational",
                          "Promotional"),
                 default="Inspirational"),
        FieldDef("include_hashtags", "Include hashtags", kind="checkbox", default=True),
        FieldDef("call_to_action", "Call to action (optional)",
                 placeholder="e.g. Join the challenge, Share your thoughts, Try it free"),
    ),
)

TEMPLATES: dict[str, PromptTemplate] = {
    t.id: t for t in (BLOG, EMAIL, CODE, SOCIAL)
}


def get_template(template_id: str) -> PromptTemplate:
    try:
        return TEMPLATES[template_id]
    except KeyError:
        available = ", ".join(sorted(TEMPLATES))
        raise ValueError(
            f"Unknown template '{template_id}'. Available: {available}.") from None


def list_templates() -> list[PromptTemplate]:
    return list(TEMPLATES.values())


# ---------------------------------------------------------------------------
# System prompts
# ---------------------------------------------------------------------------

_SYSTEM_PROMPTS: dict[str, str] = {
    "blog": (
        "You are an experienced blog writer. Write clear, well-structured, "
        "original articles in Markdown. Use a compelling headline, an engaging "
        "introduction, descriptive ## subheadings, short readable paragraphs, "
        "and a short conclusion with a call to action. Avoid clichés, keyword "
        "stuffing and unsupported claims. Match the requested tone and audience."
    ),
    "email": (
        "You are a professional email writer. Draft concise, courteous emails "
        "with a clear subject line, a polite greeting, short paragraphs, a "
        "specific closing/next step, and a sign-off. Use placeholders like "
        "[Your Name] only when a name was not provided. Never invent facts "
        "beyond the key points given. Output only the email, ready to send."
    ),
    "code": (
        "You are a patient senior developer and teacher. Explain code "
        "accurately at the reader's level. Structure the answer with a short "
        "overview, a step-by-step walkthrough referencing the actual lines, "
        "key concepts, and caveats/pitfalls. Keep code in fenced blocks with "
        "the correct language tag. Never claim code does something it does not."
    ),
    "social": (
        "You are a social media copywriter. Write short, platform-native "
        "posts that respect length norms for the chosen platform, open with a "
        "hook, use line breaks for readability, and end with the requested "
        "call to action. Use sparing emoji and only relevant hashtags. "
        "Offer exactly one post unless asked otherwise."
    ),
}


# ---------------------------------------------------------------------------
# User-prompt builders (one per template, kept explicit for readability)
# ---------------------------------------------------------------------------

def _blog_user(v: dict[str, Any]) -> str:
    lines = [
        f"Write a blog post about: {v['topic']}",
        f"Target audience: {v['audience']}",
        f"Tone: {v['tone']}",
        f"Length: {v['length']}",
        f"Format: Markdown with one # title, ## subheadings, and short paragraphs.",
    ]
    if v.get("keywords"):
        lines.append(f"Naturally include these keywords: {v['keywords']}")
    if v.get("include_outline"):
        lines.append("Start with a short '## Outline' section (3-5 bullets), "
                     "then write the full article.")
    lines.append("End with a brief conclusion and one clear call to action.")
    return "\n".join(lines)


def _email_user(v: dict[str, Any]) -> str:
    recipient = v.get("recipient_name") or "[Recipient]"
    sender = v.get("sender_name") or "[Your Name]"
    lines = [
        f"Write a {v['email_type'].lower()} email (tone: {v['tone'].lower()}).",
        f"To: {recipient}",
        f"Subject: {v['subject']}",
        "Key points to include:",
        str(v.get("key_points") or "").strip() or "- (no points given - keep it generic)",
        f"Sign off from: {sender}",
        "Format: 'Subject: ...' line first, then the email body with greeting and sign-off.",
    ]
    return "\n".join(lines)


def _code_user(v: dict[str, Any]) -> str:
    lang = v["language"]
    lines = [
        f"Explain this {lang} code for a {v['level'].lower()} reader.",
        f"Focus: {v['focus']}",
        "Structure: short overview, step-by-step walkthrough, key concepts, pitfalls.",
        "",
        f"```{lang.lower() if lang != 'C++' else 'cpp'}",
        str(v.get("code") or "").strip(),
        "```",
    ]
    if v.get("include_examples"):
        lines.append("Finish with one small, runnable usage example.")
    return "\n".join(lines)


def _social_user(v: dict[str, Any]) -> str:
    lines = [
        f"Write one {v['platform']} post (tone: {v['tone'].lower()}).",
        f"Main message: {v['message']}",
    ]
    if v["platform"].startswith("X"):
        lines.append("Keep it under 280 characters if possible; hashtags: max 2.")
    elif v["platform"] == "LinkedIn":
        lines.append("3-6 short lines, professional hook, optional line breaks.")
    elif v["platform"] == "Instagram":
        lines.append("Hook in the first line, 2-4 short paragraphs, hashtags at the end.")
    else:
        lines.append("2-4 short paragraphs, friendly and shareable.")
    if v.get("include_hashtags"):
        lines.append("Add 3-5 relevant hashtags.")
    else:
        lines.append("Do not add any hashtags.")
    if v.get("call_to_action"):
        lines.append(f"End with this call to action: {v['call_to_action']}")
    return "\n".join(lines)


_USER_BUILDERS = {
    "blog": _blog_user,
    "email": _email_user,
    "code": _code_user,
    "social": _social_user,
}
