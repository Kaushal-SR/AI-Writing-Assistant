"""Streamlit UI for the AI Writing Assistant.

Run:  streamlit run app.py
Works with no API key (Demo provider) - add a key for live OpenAI/Gemini output.
"""

from __future__ import annotations

import os

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv is optional; env vars still work without it
    pass

import streamlit as st

from assistant import (FORMATS, ProviderError, WritingAssistant, list_templates)
from assistant.formatter import FILE_EXTENSIONS, MIME_TYPES

st.set_page_config(page_title="AI Writing Assistant", page_icon="✍", layout="wide")

PRESETS = {"Precise (0.2)": 0.2, "Balanced (0.7)": 0.7, "Creative (1.2)": 1.2}
PROVIDER_LABELS = {
    "Auto (key if set, else Demo)": "auto",
    "OpenAI": "openai",
    "Google Gemini": "gemini",
    "Demo (Mock, offline)": "mock",
}

# ---------------------------------------------------------------------------
# Sidebar: provider + generation controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Model")
    provider_label = st.selectbox("Provider", list(PROVIDER_LABELS), index=0)
    provider_key = PROVIDER_LABELS[provider_label]

    default_model = "gpt-4o-mini" if provider_key == "openai" else (
        "gemini-2.0-flash" if provider_key == "gemini" else "")
    model_hint = ("gpt-4o-mini, gpt-4o, ..." if provider_key == "openai"
                  else "gemini-2.0-flash, gemini-1.5-flash, ..." if provider_key == "gemini"
                  else "No model needed for Demo")
    model = st.text_input("Model name", value=default_model, placeholder=model_hint,
                          help="Leave blank for the provider default.")

    env_key_name = "OPENAI_API_KEY" if provider_key == "openai" else (
        "GEMINI_API_KEY" if provider_key == "gemini" else "")
    env_key_set = bool(os.getenv(env_key_name)) if env_key_name else False
    api_key = st.text_input(
        "API key (optional)", type="password",
        help=(f"Overrides {env_key_name}." if env_key_name else "Not used by Demo."),
        placeholder=("Key from environment detected" if env_key_set else "Paste your API key"))

    st.header("Creativity controls")
    if "temperature" not in st.session_state:
        st.session_state.temperature = 0.7
    preset_cols = st.columns(3)
    for i, (label, value) in enumerate(PRESETS.items()):
        if preset_cols[i].button(label, use_container_width=True):
            st.session_state.temperature = value
    temperature = st.slider(
        "Temperature", 0.0, 2.0, key="temperature", step=0.05,
        help="0 = precise/factual, 1 = balanced, 2 = very creative/unpredictable.")
    st.caption("Lower for emails & code explanations, higher for social posts & brainstorming.")
    top_p = st.slider("Top P (nucleus sampling)", 0.0, 1.0, 0.9, step=0.05,
                      help="Leave at 0.9 unless you have a reason to change it; "
                           "adjust temperature OR top_p, not both aggressively.")
    max_tokens = st.slider("Max tokens", 128, 4096, 800, step=64)

    st.header("Output")
    output_format = st.radio("Format", FORMATS, index=0,
                             help="Markdown renders nicely below; HTML/JSON are "
                                  "ready to paste into a website or app.")


# ---------------------------------------------------------------------------
# Main: template + dynamic form
# ---------------------------------------------------------------------------
st.title("AI Writing Assistant")
st.write("Pick a task, fill in the details, tune the temperature, and generate.")

templates = list_templates()
template_names = [t.name for t in templates]
chosen_name = st.selectbox("What do you want to write?", template_names)
template = templates[template_names.index(chosen_name)]
st.info(f"{template.description}  ·  Suggested temperature: "
        f"{template.default_temperature} - {template.temperature_hint}", icon="ℹ")

col_form, col_help = st.columns([2, 1])
values: dict = {}
with col_form:
    for f in template.fields:
        key = f"field_{template.id}_{f.name}"
        if f.kind == "textarea":
            values[f.name] = st.text_area(
                f.label, value=str(f.default), height=140, key=key,
                placeholder=f.placeholder, help=f.help or None)
        elif f.kind == "select":
            idx = list(f.options).index(f.default) if f.default in f.options else 0
            values[f.name] = st.selectbox(f.label, list(f.options), index=idx,
                                          key=key, help=f.help or None)
        elif f.kind == "checkbox":
            values[f.name] = st.checkbox(f.label, value=bool(f.default), key=key,
                                         help=f.help or None)
        else:
            values[f.name] = st.text_input(
                f.label, value=str(f.default), key=key,
                placeholder=f.placeholder, help=f.help or None)

with col_help:
    st.subheader("Tips")
    st.markdown(
        "- **No API key?** The Demo provider generates sample text offline.\n"
        "- **Temperature** is already suggested per template; override it in\n"
        "  the sidebar (presets: Precise / Balanced / Creative).\n"
        "- **Preview vs source:** use the tabs under the result to switch\n"
        "  between the rendered view and the raw formatted text.\n"
        "- **Download** saves the result in the format you picked.")

generate_clicked = st.button("Generate", type="primary", use_container_width=True)


def _render_result(result, fmt: str) -> None:
    tab_preview, tab_source, tab_prompt = st.tabs(
        ["Preview", "Formatted source", "Prompts used"])
    with tab_preview:
        if fmt == "markdown":
            st.markdown(result.raw_text)
        elif fmt == "plain":
            st.text(result.formatted_text)
        elif fmt == "html":
            st.markdown(result.formatted_text, unsafe_allow_html=True)
        else:  # json
            try:
                import json

                st.json(json.loads(result.formatted_text))
            except Exception:
                st.text(result.formatted_text)
        st.download_button(
            "Download output",
            data=result.formatted_text,
            file_name=f"{result.template_id}_output.{FILE_EXTENSIONS.get(fmt, 'txt')}",
            mime=MIME_TYPES.get(fmt, "text/plain"))
    with tab_source:
        st.code(result.formatted_text, language=None)
    with tab_prompt:
        st.caption("System prompt")
        st.code(result.system_prompt, language="text")
        st.caption("User prompt")
        st.code(result.user_prompt, language="text")
        st.caption(f"Provider: {result.provider_name} · Model: {result.model or '(default)'} · "
                   f"Temperature: {result.temperature} · Top P: {result.top_p} · "
                   f"Max tokens: {result.max_tokens}")


if generate_clicked:
    assistant = WritingAssistant(
        provider_name=provider_key,
        api_key=api_key or None,
        model=model or None,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        output_format=output_format,
    )
    try:
        with st.spinner(f"Asking {assistant.provider.name} to write..."):
            result = assistant.generate(template.id, values)
    except (ProviderError, ValueError) as exc:
        st.error(str(exc))
    else:
        st.session_state.history = st.session_state.get("history", [])
        st.session_state.history.insert(0, result)
        st.session_state.latest = result

if "latest" in st.session_state:
    st.divider()
    st.subheader(st.session_state.latest.template_name + " - result")
    _render_result(st.session_state.latest, st.session_state.latest.output_format)

history = st.session_state.get("history", [])
if history:
    with st.expander(f"History ({len(history)} generation(s) this session)"):
        for i, item in enumerate(history):
            st.write(f"{i + 1}. **{item.template_name}** via {item.provider_name} "
                     f"(temperature {item.temperature}, format {item.output_format})")
            st.text(item.formatted_text[:500] + ("..." if len(item.formatted_text) > 500 else ""))
