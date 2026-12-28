"""The planner: reads what the user said and how the hum behaves, and decides how to build the song.

It talks to a local Qwen served by llama.cpp (OpenAI-compatible API).
"""
from __future__ import annotations

import json
import urllib.request

import llm

import compose

# The assistant's address comes from llm.py (the engine starts llama.cpp itself inside the app).
ROLES = ["intro", "verse", "pre-chorus", "chorus", "bridge", "outro", "hook"]

PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "hum_role": {"type": "string", "enum": ROLES},
        "hum_role_reason": {"type": "string"},
        "style_prompt": {"type": "string"},
        "length_seconds": {"type": "integer", "minimum": 32, "maximum": 120},
        "bpm": {"type": "integer", "minimum": 50, "maximum": 180},
        "vocals": {"type": "boolean"},
        "lyrics_theme": {"type": "string"},
        "language": {"type": "string"},
        "requests_we_cannot_do": {"type": "string"},
    },
    "required": ["hum_role", "hum_role_reason", "style_prompt", "length_seconds", "bpm", "vocals",
                 "lyrics_theme", "language", "requests_we_cannot_do"],
    "additionalProperties": False,
}

SYSTEM = """You are the producer inside a music app. A person hummed a melody and may also have spoken instructions \
during the recording. You get the transcript of what they said (it may be empty, and speech recognition can mishear: \
"sung" may appear as "song") and measurements of the hum. Decide how to build a song from the hum.

Rules:
- hum_role: the part of a song the hum fits best. Use the measurements: a high, wide, rising, sustained, \
repeated melody feels like a chorus; a lower, narrow, stepwise, conversational melody with short phrases feels like a verse; \
a short rising phrase that builds feels like a pre-chorus; a contrasting or unusual shape feels like a bridge; \
a short quiet opening phrase feels like an intro; a falling, settling phrase feels like an outro; \
use "hook" when it could serve as both verse and chorus. If the user said which part it is, obey them.
- hum_role_reason: one or two plain sentences naming the measurements that led to your choice.
- style_prompt: a short English description for a music model: genre, mood, instruments, texture. \
Do not mention structure words or lyrics. If the user named a style, use it. Otherwise pick a style that suits the hum.
- length_seconds: what the user asked for. If they did not say, use the default given.
- bpm: what the user asked for. Otherwise choose a tempo that suits the style and how busy the hum is (no tempo is measured).
- vocals: true ONLY if the user clearly asked for singing, words, lyrics or a voice. Otherwise false (instrumental).
- lyrics_theme: the subject the user asked lyrics to be about, or an empty string.
- language: language of the lyrics (default "English").
- requests_we_cannot_do: anything the user asked that this app cannot do (for example generating video, \
or playing a specific copyrighted song). Empty string if none.
Answer with JSON only."""


def _chat(messages: list[dict], schema: dict | None = None, max_tokens: int = 700, temperature: float = 0.3) -> str:
    body = {"messages": messages, "max_tokens": max_tokens, "temperature": temperature,
            "chat_template_kwargs": {"enable_thinking": False}}
    if schema:
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "out", "strict": True, "schema": schema}}
    url, key = llm.endpoint()
    headers = {"Content-Type": "application/json"} | ({"Authorization": f"Bearer {key}"} if key else {})
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)["choices"][0]["message"]["content"]


def make_plan(transcript: str, features: dict, default_length: int = 60) -> dict:
    # The beat tracker is unreliable on a hum, so the model never sees its tempo guess.
    features = {k: v for k, v in features.items() if k != "tempo_guess_bpm"}
    user = (
        f"Default length if not specified: {default_length} seconds.\n\n"
        f"What the person said during the recording:\n{transcript or '(nothing)'}\n\n"
        f"Measurements of the hum:\n{json.dumps(features, indent=1)}"
    )
    text = _chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}], PLAN_SCHEMA)
    plan = json.loads(text)
    plan["length_seconds"] = max(32, min(120, int(plan["length_seconds"])))
    if features.get("key_guess") and features.get("key_confidence", 0) >= 0.6:
        plan["key"] = features["key_guess"]
    plan["vocals"] = bool(plan["vocals"])
    return plan


CLIP_LYRICS_SCHEMA = {
    "type": "object",
    "properties": {"verse": {"type": "array", "items": {"type": "string"}},
                   "chorus": {"type": "array", "items": {"type": "string"}}},
    "required": ["verse", "chorus"], "additionalProperties": False,
}


def write_clip_lyrics(theme: str, style: str, language: str, lines: int) -> str:
    """Lyrics for a short clip: a verse, then a chorus with a repeated hook line, with structure tags."""
    v, c = max(2, lines // 2), max(2, lines - lines // 2)
    prompt = (f"Write lyrics in {language or 'English'} for a short song clip about: {theme or 'a good day'}. "
              f"Music style: {style}. Give exactly {v} verse lines and {c} chorus lines. "
              "Lines of 6 to 9 syllables, simple everyday words, easy to sing. The chorus repeats its hook line.")
    d = json.loads(_chat([{"role": "user", "content": prompt}], CLIP_LYRICS_SCHEMA, max_tokens=600, temperature=0.8))
    return "[Verse]\n" + "\n".join(d["verse"][:v]) + "\n\n[Chorus]\n" + "\n".join(d["chorus"][:c])


def write_phrase_lyrics(theme: str, counts: list[int], language: str = "English", tries: int = 3) -> list[str]:
    """One lyric line per melody phrase, with exactly counts[i] words (one word per sung note).
    Retries when the word counts don't match, and returns the closest attempt."""
    import re
    schema = {"type": "object", "properties": {"lines": {"type": "array", "items": {"type": "string"},
              "minItems": len(counts), "maxItems": len(counts)}}, "required": ["lines"], "additionalProperties": False}
    spec = "\n".join(f"line {i + 1}: exactly {c} words" for i, c in enumerate(counts))
    best, best_err = None, 10 ** 9
    for _ in range(tries):
        prompt = (f"Write song lyrics in {language} about: {theme or 'a good day'}. Each line is sung one word per note, "
                  f"so word counts must be exact:\n{spec}\n"
                  "Use short, everyday, singable words (mostly one syllable). Count contractions like \"I'm\" as one word. "
                  "The lines should read as one small story, and the last line should feel like an ending.")
        lines = json.loads(_chat([{"role": "user", "content": prompt}], schema, max_tokens=500, temperature=0.7))["lines"]
        err = sum(abs(len(re.findall(r"[A-Za-z']+", l)) - c) for l, c in zip(lines, counts))
        if err < best_err:
            best, best_err = lines, err
        if err == 0:
            break
    return best


LYRICS_SCHEMA = {
    "type": "object",
    "properties": {"sections": {"type": "array", "items": {"type": "object", "properties": {
        "index": {"type": "integer"}, "lines": {"type": "array", "items": {"type": "string"}}},
        "required": ["index", "lines"], "additionalProperties": False}}},
    "required": ["sections"], "additionalProperties": False,
}


def write_lyrics(plan: dict) -> dict[int, str]:
    """Lyrics for the sections that carry words. Verses change, choruses repeat word for word."""
    lay = compose.layout(plan["length_seconds"])
    desc = "\n".join(f"{i}: {s['section']} ({s['seconds']} seconds)" for i, s in enumerate(lay))
    prompt = (
        f"Write song lyrics in {plan.get('language') or 'English'} about: {plan.get('lyrics_theme') or 'the mood of the music'}.\n"
        f"Style of the music: {plan['style_prompt']}.\n"
        "Song sections, in order:\n" + desc + "\n\n"
        "Rules: each Verse has the same shape but different words. Every Chorus uses exactly the same lines. "
        "A Pre-Chorus builds toward the chorus. The Bridge offers a new angle. Intro and Outro have no words "
        "(give them an empty list), except an Outro may repeat the chorus hook once. "
        "Lines of 6 to 10 syllables. About 1 line per 3 seconds of a section, at most 6 lines per section. "
        "Return every section index."
    )
    text = _chat([{"role": "user", "content": prompt}], LYRICS_SCHEMA, max_tokens=1500, temperature=0.8)
    out: dict[int, str] = {}
    for sec in json.loads(text)["sections"]:
        lines = [l.strip() for l in sec["lines"] if l.strip()]
        if lines and 0 <= sec["index"] < len(lay):
            out[sec["index"]] = "\n".join(lines)
    return out
