"""Rendering a GGUF's own chat template, the way Transformers would.

The upstream reference passes ``enable_thinking=False`` to
``apply_chat_template``; without it Qwen3.6 spends hundreds of tokens reasoning
before it starts the rewrite. llama-cpp-python's chat formatter has no way to
forward that flag, so the template is taken out of the GGUF metadata and
rendered here, in a sandbox set up like the one Transformers uses.
"""

from __future__ import annotations

import json
import logging
import re

log = logging.getLogger(__name__)

TEMPLATE_KEY = "tokenizer.chat_template"
BOS_KEY = "tokenizer.ggml.bos_token_id"
EOS_KEY = "tokenizer.ggml.eos_token_id"

#: ``{% generation %}`` / ``{% endgeneration %}`` are a Transformers-only
#: extension that marks the assistant span for training. The tags render to
#: nothing and llama.cpp's own chat parser ignores them, but this sandbox has no
#: such statement: a Qwen4 template carrying them fails with "unknown tag
#: 'generation'" before the model is ever touched. They are swapped for a
#: no-op ``if true`` block instead of being deleted so their whitespace-control
#: markers (``-``/``+``) keep trimming exactly what Transformers trims.
GENERATION_TAGS = re.compile(r"\{%([-+]?)\s*(?:(end)?generation)\s*([-+]?)%\}")


def _noop_generation(match) -> str:
    opening, closing = match.group(1), match.group(3)
    keyword = "endif" if match.group(2) else "if true"
    return f"{{%{opening} {keyword} {closing}%}}"


class TemplateError(RuntimeError):
    pass


def _environment():
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(message):
        raise TemplateError(message)

    def tojson(value, indent=None, **_kwargs):
        return json.dumps(value, ensure_ascii=False, indent=indent)

    def strftime_now(fmt):
        # Templates that stamp a date are rare here; a fixed value keeps the
        # rendered prompt deterministic, which the seed contract depends on.
        return ""

    # ``loopcontrols`` is what Transformers enables, and templates rely on it:
    # Qwen3.5's skips the empty system block with ``{% continue %}``, which Jinja
    # rejects as an unknown tag in a plain environment.
    env = ImmutableSandboxedEnvironment(
        trim_blocks=True,
        lstrip_blocks=True,
        extensions=["jinja2.ext.loopcontrols"],
    )
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = strftime_now
    env.filters["tojson"] = tojson
    return env


def _fold_system(messages: list[dict[str, str]]) -> list[dict[str, str]] | None:
    """Move a leading system message into the first user turn.

    Not every chat template accepts a system role -- Gemma's calls
    ``raise_exception`` on one, and it is not alone. Since the guided writers put
    a whole writing guide in that message, dropping it is not an option and
    refusing the model is a poor answer to "run this on anything". Prepending it
    to the first user turn is what those templates' own model cards prescribe.

    Returns ``None`` when there is nothing to fold, so the caller can re-raise
    the original error instead of pretending it tried something.
    """
    if not messages or messages[0].get("role") != "system":
        return None
    system = (messages[0].get("content") or "").strip()
    rest = [dict(message) for message in messages[1:]]
    for message in rest:
        if message.get("role") == "user":
            message["content"] = f"{system}\n\n{message.get('content') or ''}".strip()
            return rest
    return None


def render(
    template: str,
    messages: list[dict[str, str]],
    bos_token: str = "",
    eos_token: str = "",
    add_generation_prompt: bool = True,
    enable_thinking: bool = False,
) -> str:
    if not template:
        raise TemplateError("the model file carries no chat template")
    template = GENERATION_TAGS.sub(_noop_generation, template)

    def attempt(payload):
        return _environment().from_string(template).render(
            messages=payload,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
            bos_token=bos_token,
            eos_token=eos_token,
            # Transformers passes the whole special-token map; templates that
            # test `is defined` on one of the others should see them too.
            unk_token="",
            sep_token="",
            pad_token="",
            cls_token="",
            mask_token="",
            tools=None,
        )

    try:
        return attempt(messages)
    except Exception as error:
        folded = _fold_system(messages)
        if folded is None:
            raise
        log.debug(
            "[minimax_h3_rewriter.chat_template.render] template rejected the system role (%s), "
            "folding it into the first user turn", error,
        )
        try:
            return attempt(folded)
        except Exception:
            raise error


def from_metadata(metadata: dict, messages: list[dict[str, str]], **kwargs) -> str:
    """Render using the ``tokenizer.chat_template`` entry of a GGUF's metadata."""
    template = metadata.get(TEMPLATE_KEY) or metadata.get("chat_template")
    if not template:
        raise TemplateError(
            "this GGUF has no embedded chat template, so the rewriter cannot build its prompt"
        )
    return render(template, messages, **kwargs)
