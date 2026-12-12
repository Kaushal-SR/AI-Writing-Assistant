"""Orchestration: template + provider + temperature + formatting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .formatter import format_output, normalize_format
from .providers import Provider, get_provider
from .templates import PromptTemplate, get_template, list_templates


def clamp_temperature(value: float) -> float:
    """Both OpenAI and Gemini accept 0.0-2.0; clamp instead of erroring."""
    return max(0.0, min(2.0, float(value)))


@dataclass
class AssistantResult:
    template_id: str
    template_name: str
    provider_name: str
    model: str
    temperature: float
    top_p: float
    max_tokens: int
    output_format: str
    system_prompt: str
    user_prompt: str
    raw_text: str
    formatted_text: str
    values: dict[str, Any]

    def metadata(self) -> dict[str, Any]:
        return {
            "template": self.template_id,
            "provider": self.provider_name,
            "model": self.model,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
        }


class WritingAssistant:
    def __init__(self, provider: Provider | None = None, *,
                 provider_name: str = "auto", api_key: str | None = None,
                 model: str | None = None,
                 temperature: float | None = None, top_p: float = 0.9,
                 max_tokens: int = 800, output_format: str = "markdown") -> None:
        self.provider = provider or get_provider(provider_name, api_key=api_key, model=model)
        self.temperature = temperature  # None -> use the template's default
        self.top_p = max(0.0, min(1.0, float(top_p)))
        self.max_tokens = max(1, int(max_tokens))
        self.output_format = normalize_format(output_format)

    def templates(self) -> list[PromptTemplate]:
        return list_templates()

    def generate(self, template_id: str, values: dict[str, Any] | None = None,
                 *, temperature: float | None = None) -> AssistantResult:
        template = get_template(template_id)
        template.validate(values or {})
        vals = template.merged_values(values)

        temp = clamp_temperature(
            temperature if temperature is not None
            else self.temperature if self.temperature is not None
            else template.default_temperature)

        system = template.build_system_prompt(vals)
        user = template.build_user_prompt(vals)
        raw = self.provider.generate(
            system, user,
            temperature=temp, top_p=self.top_p, max_tokens=self.max_tokens,
            template_id=template.id, values=vals,
        )
        return AssistantResult(
            template_id=template.id,
            template_name=template.name,
            provider_name=getattr(self.provider, "name", "Provider"),
            model=getattr(self.provider, "model", ""),
            temperature=temp,
            top_p=self.top_p,
            max_tokens=self.max_tokens,
            output_format=self.output_format,
            system_prompt=system,
            user_prompt=user,
            raw_text=raw,
            formatted_text=format_output(
                raw, self.output_format,
                template_id=template.id,
                metadata={"provider": getattr(self.provider, "name", ""),
                          "model": getattr(self.provider, "model", ""),
                          "temperature": temp, "top_p": self.top_p,
                          "max_tokens": self.max_tokens, "values": vals}),
            values=vals,
        )
