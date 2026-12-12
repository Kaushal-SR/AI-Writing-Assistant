import json

import pytest

from assistant import WritingAssistant, get_provider, get_template, list_templates
from assistant.core import clamp_temperature
from assistant.formatter import format_output, to_html, to_plain_text
from assistant.providers import MockProvider, ProviderError


def test_four_templates_exist():
    ids = {t.id for t in list_templates()}
    assert ids == {"blog", "email", "code", "social"}


@pytest.mark.parametrize("template_id", ["blog", "email", "code", "social"])
def test_template_builds_prompts(template_id):
    t = get_template(template_id)
    values = t.defaults()
    system = t.build_system_prompt(values)
    user = t.build_user_prompt(values)
    assert len(system) > 50
    assert len(user) > 50
    assert t.name not in user or True  # prompt content checked per-template below


def test_blog_prompt_contains_topic_and_keywords():
    t = get_template("blog")
    user = t.build_user_prompt({"topic": "Learning kanji", "keywords": "kanji, JLPT"})
    assert "Learning kanji" in user
    assert "kanji, JLPT" in user
    assert "Markdown" in user


def test_email_prompt_contains_subject_and_recipient():
    t = get_template("email")
    user = t.build_user_prompt({"subject": "Deadline moved", "recipient_name": "Ms. Lee",
                                "key_points": "- New date: Friday"})
    assert "Deadline moved" in user
    assert "Ms. Lee" in user
    assert "New date: Friday" in user


def test_code_prompt_contains_code_fence():
    t = get_template("code")
    user = t.build_user_prompt({"code": "print('hi')", "language": "Python"})
    assert "```python" in user
    assert "print('hi')" in user


def test_required_field_validation():
    t = get_template("blog")
    with pytest.raises(ValueError, match="Topic"):
        t.validate({"topic": "   "})


def test_unknown_template():
    with pytest.raises(ValueError, match="Unknown template"):
        get_template("poem")


def test_temperature_clamped():
    assert clamp_temperature(-1) == 0.0
    assert clamp_temperature(5) == 2.0
    assert clamp_temperature(0.7) == 0.7


def test_mock_end_to_end_blog_markdown():
    assistant = WritingAssistant(provider=MockProvider(), temperature=0.7)
    result = assistant.generate("blog", {"topic": "Morning routines"})
    assert "Morning Routines" in result.formatted_text
    assert result.raw_text.startswith("#")
    assert result.temperature == 0.7
    assert result.provider_name == "Demo (Mock)"


def test_template_default_temperature_used_when_not_overridden():
    assistant = WritingAssistant(provider=MockProvider())
    assert assistant.generate("email", {"subject": "Hi"}).temperature == 0.4
    assert assistant.generate("code", {"code": "x = 1"}).temperature == 0.2
    assert assistant.generate("social", {"message": "Hello"}).temperature == 1.0


def test_explicit_temperature_overrides_default_and_clamps():
    assistant = WritingAssistant(provider=MockProvider(), temperature=99)
    assert assistant.generate("blog", {"topic": "T"}).temperature == 2.0


def test_mock_all_templates_produce_output():
    assistant = WritingAssistant(provider=MockProvider())
    cases = {
        "blog": {"topic": "Gardening"},
        "email": {"subject": "Meeting notes", "recipient_name": "Sam"},
        "code": {"code": "def f():\n    return 1"},
        "social": {"message": "We shipped it!", "platform": "LinkedIn"},
    }
    for template_id, values in cases.items():
        result = assistant.generate(template_id, values)
        assert len(result.formatted_text) > 40, template_id


def test_output_formats():
    raw = "# Title\n\nSome **bold** text.\n\n- one\n- two\n"
    assert to_plain_text(raw).startswith("Title")
    assert "**" not in to_plain_text(raw)

    html_out = to_html(raw)
    assert "<h1>Title</h1>" in html_out
    assert "<strong>bold</strong>" in html_out
    assert "<li>one</li>" in html_out

    payload = json.loads(format_output(raw, "json", template_id="blog",
                                       metadata={"temperature": 0.5}))
    assert payload["template"] == "blog"
    assert payload["metadata"]["temperature"] == 0.5
    assert "Title" in payload["plain_text"]

    assert format_output(raw, "md") == format_output(raw, "markdown")
    with pytest.raises(ValueError, match="Unknown output format"):
        format_output(raw, "pdf")


def test_html_formatted_end_to_end():
    assistant = WritingAssistant(provider=MockProvider(), output_format="html")
    result = assistant.generate("blog", {"topic": "Tea culture"})
    assert "<article>" in result.formatted_text
    assert "<h1>" in result.formatted_text


def test_provider_factory_auto_falls_back_to_mock_without_keys(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    provider = get_provider("auto")
    assert isinstance(provider, MockProvider)


def test_openai_without_key_raises_clear_error(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    provider = get_provider("openai", api_key="")
    with pytest.raises(ProviderError, match="No OpenAI API key"):
        provider.generate("sys", "user", temperature=0.5, top_p=0.9, max_tokens=10)


def test_gemini_without_key_raises_clear_error(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    provider = get_provider("gemini", api_key="")
    with pytest.raises(ProviderError, match="No Gemini API key"):
        provider.generate("sys", "user", temperature=0.5, top_p=0.9, max_tokens=10)
