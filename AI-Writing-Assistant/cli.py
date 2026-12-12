"""Command-line interface for the AI Writing Assistant.

Examples:
  python cli.py --list-templates
  python cli.py --template blog --field topic="Benefits of morning exercise"
  python cli.py --template email --provider openai --temperature 0.4 \
      --field subject="Sprint review" --field recipient_name="Ms. Lee"
  python cli.py --template code --field code=@snippet.py --field level=Beginner
  python cli.py --template social --format html --output post.html \
      --field message="Our app just hit 1M downloads!" --field platform=LinkedIn

Any field from the template can be set with --field key=value (repeatable).
Boolean fields accept true/false/yes/no/1/0. Use key=@path to read from a file.
"""

from __future__ import annotations

import argparse
import sys

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

from assistant import ProviderError, WritingAssistant, list_templates
from assistant.formatter import FORMATS


def _coerce(value: str):
    low = value.strip().lower()
    if low in ("true", "yes", "1"):
        return True
    if low in ("false", "no", "0"):
        return False
    return value


def _parse_fields(pairs: list[str] | None) -> dict:
    values: dict = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise SystemExit(f"--field expects key=value, got: {pair!r}")
        key, _, raw = pair.partition("=")
        raw = raw.strip()
        if raw.startswith("@"):
            with open(raw[1:], encoding="utf-8") as fh:
                raw = fh.read()
        values[key.strip()] = _coerce(raw)
    return values


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="AI Writing Assistant (CLI)",
        epilog=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--list-templates", action="store_true",
                   help="List templates and their fields, then exit.")
    p.add_argument("--template", default="blog",
                   choices=[t.id for t in list_templates()],
                   help="Template to use (default: blog).")
    p.add_argument("--provider", default="auto",
                   choices=["auto", "openai", "gemini", "mock"],
                   help="auto = OpenAI if key set, else Gemini if key set, else Demo.")
    p.add_argument("--model", default=None, help="Model name override (provider default if omitted).")
    p.add_argument("--api-key", default=None, help="API key (or set OPENAI_API_KEY / GEMINI_API_KEY).")
    p.add_argument("--temperature", type=float, default=None,
                   help="0.0-2.0. Default: the template's suggested value.")
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--max-tokens", type=int, default=800)
    p.add_argument("--format", default="markdown", choices=list(FORMATS),
                   help="Output format (default: markdown).")
    p.add_argument("--output", default=None, help="Write result to this file instead of stdout.")
    p.add_argument("--show-prompt", action="store_true",
                   help="Print the system + user prompts to stderr.")
    p.add_argument("--field", action="append", default=[], metavar="KEY=VALUE",
                   help="Template field value; repeatable. @file reads a file.")
    # Friendly shortcuts for the most common fields (override --field if given later)
    p.add_argument("--topic", default=None, help="Shortcut: blog topic")
    p.add_argument("--message", default=None, help="Shortcut: social media message")
    p.add_argument("--subject", default=None, help="Shortcut: email subject")
    p.add_argument("--code", default=None, help="Shortcut: code snippet (or --code=@file via --field)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.list_templates:
        for t in list_templates():
            print(f"{t.id}\n  {t.name} - {t.description}")
            print(f"  suggested temperature: {t.default_temperature} ({t.temperature_hint})")
            for f in t.fields:
                suffix = f" [{', '.join(f.options)}]" if f.options else ""
                print(f"    --field {f.name}=...   {f.label}{suffix}")
            print()
        return 0

    values = _parse_fields(args.field)
    for shortcut, key in (("topic", "topic"), ("message", "message"),
                          ("subject", "subject"), ("code", "code")):
        short_val = getattr(args, shortcut)
        if short_val is not None:
            values[key] = short_val

    assistant = WritingAssistant(
        provider_name=args.provider, api_key=args.api_key, model=args.model,
        temperature=args.temperature, top_p=args.top_p,
        max_tokens=args.max_tokens, output_format=args.format)
    try:
        result = assistant.generate(args.template, values)
    except (ProviderError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.show_prompt:
        print(f"--- system prompt ---\n{result.system_prompt}\n"
              f"--- user prompt ---\n{result.user_prompt}\n"
              f"--- provider: {result.provider_name} | model: {result.model or '(default)'} "
              f"| temperature: {result.temperature} ---\n", file=sys.stderr)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            fh.write(result.formatted_text)
        print(f"Wrote {args.output} ({len(result.formatted_text)} chars, "
              f"provider: {result.provider_name}, temperature: {result.temperature})",
              file=sys.stderr)
    else:
        sys.stdout.write(result.formatted_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
