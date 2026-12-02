"""Text normalisation shared by every data step."""
from __future__ import annotations

import html
import re
import unicodedata

_FORMAT_CHARS = re.compile(r"[\u00ad\u200b-\u200f\u2060\ufeff\ufffc]")
_REF_TAG = re.compile(r"<ref[^>]*/>|<ref[^>]*>.*?</ref>", re.S | re.I)
_MARKUP = re.compile(r"<\s*/?\s*[A-Za-z][^>]*>")
_SENTENCE_BREAK = re.compile(r"[.!?][\"')\]]?\s+[A-Z]")
_BR = re.compile(r"\s*<\s*br\s*/?\s*>\s*", re.I)
_URL_TAG = re.compile(r"<\s*((?:https?://|www\.)[^>\s]+)\s*>", re.I)
# pure disfluencies only: "yeah", "well", "so" can carry meaning and stay
_DISFLUENCY = re.compile(r"^(?:(?:uh|um|uhm|hm+|er|ah)\b[\s,.-]*)+", re.I)


def normalise_text(text: str) -> str:
    """NFKC, no invisible format characters (soft hyphens, zero-width spaces),
    whitespace collapsed."""
    text = unicodedata.normalize("NFKC", text)
    text = _FORMAT_CHARS.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def clean_markup(text: str) -> str:
    """HTML entities resolved, Wikipedia <ref> tags removed (MNLI and LingNLI carry
    `&amp;`, ANLI `<ref name=...></ref>`)."""
    text = _REF_TAG.sub("", html.unescape(text))
    return re.sub(r"\s+", " ", text).strip()


def repair(text: str) -> str:
    """The text of a natural pair as every later step sees it: markup becomes text
    (a `<br>` is a sentence break, a URL loses its brackets, other tags go), a
    leading disfluency is dropped, and the result is normalised."""
    text = clean_markup(text)

    def br(m: re.Match) -> str:
        before = text[:m.start()].rstrip()
        return " " if not before or before[-1] in ".!?:;\"'" else ". "

    text = _BR.sub(br, text)
    text = _URL_TAG.sub(r"\1", text)
    text = _MARKUP.sub(" ", text)
    stripped = _DISFLUENCY.sub("", text).strip()
    if stripped and stripped != text.strip():
        text = stripped[0].upper() + stripped[1:]
    return normalise_text(text)


def one_sentence(text: str, max_words: int = 40) -> bool:
    """A single sentence of at most max_words words: what the generators build on."""
    text = text.strip()
    return (0 < len(text.split()) <= max_words and not _SENTENCE_BREAK.search(text)
            and not _MARKUP.search(text))


def pair_key(a: str, b: str) -> tuple[str, str]:
    """Order-free, case- and final-period-insensitive key of a pair."""
    def n(t: str) -> str:
        return normalise_text(t).rstrip(" .").lower()
    return tuple(sorted((n(a), n(b))))
