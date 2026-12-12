"""AI Writing Assistant core package."""

from .core import AssistantResult, WritingAssistant, clamp_temperature
from .formatter import FORMATS, format_output
from .providers import (GeminiProvider, MockProvider, OpenAIProvider,
                        ProviderError, get_provider)
from .templates import (TEMPLATES, PromptTemplate, get_template, list_templates)

__all__ = [
    "AssistantResult", "WritingAssistant", "clamp_temperature",
    "FORMATS", "format_output",
    "GeminiProvider", "MockProvider", "OpenAIProvider", "ProviderError", "get_provider",
    "TEMPLATES", "PromptTemplate", "get_template", "list_templates",
]
