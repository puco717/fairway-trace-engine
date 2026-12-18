"""Offline speech-to-text + utterance parser for golfer setup.

Golfers say e.g. "I'm player one, my name is Jordan" while facing the camera.
We transcribe with vosk (small en-us) and extract player number, name, and
optional handicap. No menus or tapping.
"""
from __future__ import annotations

import json
import os
import re
import wave
from dataclasses import dataclass
from typing import Optional

# Cardinal words -> int (spoken player numbers)
_CARDINALS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
}
_DIGIT = {str(i): i for i in range(1, 11)}
_NUM_WORD = {
    "zero": 0, "oh": 0, "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
}

DEFAULT_VOSK = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "vosk", "vosk-model-small-en-us-0.15",
)


@dataclass
class ParsedLabel:
    player_num: Optional[int]
    name: Optional[str]
    handicap: Optional[float]
    raw_text: str


def _norm(text: str) -> str:
    t = (text or "").lower().strip()
    t = t.replace(",", " ").replace(".", " ").replace("!", " ")
    t = re.sub(r"\s+", " ", t)
    return t


def _parse_number_phrase(words, i):
    """Parse a number starting at words[i]; return (value, next_index) or (None, i)."""
    if i >= len(words):
        return None, i
    w = words[i]
    if w.isdigit():
        return float(w) if "." in w else int(w), i + 1
    if w in _NUM_WORD and w not in ("oh",):
        val = _NUM_WORD[w]
        j = i + 1
        # "twenty five"
        if j < len(words) and words[j] in _NUM_WORD and _NUM_WORD[words[j]] < 10 and val >= 20:
            val += _NUM_WORD[words[j]]
            j += 1
        return val, j
    return None, i


def parse_golfer_utterance(text: str) -> ParsedLabel:
    """Extract player number, name, and optional handicap from a setup phrase.

    Accepted shapes (case-insensitive, punctuation ignored):
      "I'm player one, my name is Jordan"
      "player two, I'm Sam"
      "my name is Jo"
      "I'm player 3 my name is Pat handicap twelve"
    """
    raw = text or ""
    t = _norm(raw)
    words = t.split()
    player_num = None
    name = None
    handicap = None

    # player <num>
    for i, w in enumerate(words):
        if w == "player" and i + 1 < len(words):
            nxt = words[i + 1]
            if nxt in _CARDINALS:
                player_num = _CARDINALS[nxt]
            elif nxt in _DIGIT:
                player_num = _DIGIT[nxt]
            elif nxt.isdigit():
                player_num = int(nxt)
            break

    # handicap <num>
    for i, w in enumerate(words):
        if w in ("handicap", "handi", "hcp", "index"):
            val, _ = _parse_number_phrase(words, i + 1)
            if val is not None:
                handicap = float(val)
            break
        # "plus two" / "scratch" ignored for now

    # name patterns
    # "my name is X [Y]"
    m = re.search(r"\bmy name is ([a-z][a-z'-]*(?:\s+[a-z][a-z'-]*)?)", t)
    if m:
        name = m.group(1).strip().title()
        # strip trailing handicap words if slurped
        name = re.sub(r"\s+(Handicap|Hcp|Index)$", "", name, flags=re.I)
    if name is None:
        # "i'm <Name>" but not "i'm player ..."
        m = re.search(r"\bi'?m (?!player\b)([a-z][a-z'-]*)", t)
        if m:
            cand = m.group(1)
            if cand not in _CARDINALS and cand not in ("a", "the", "here"):
                name = cand.title()
    if name is None:
        # "name <Name>"
        m = re.search(r"\bname ([a-z][a-z'-]*)", t)
        if m and m.group(1) not in ("is", "was"):
            name = m.group(1).title()

    return ParsedLabel(player_num=player_num, name=name, handicap=handicap, raw_text=raw)


def transcribe_wav(wav_path: str, model_dir: Optional[str] = None) -> str:
    """Offline STT via vosk. Returns lowercase transcript (may be empty).

    Raises RuntimeError only if the wav cannot be read; missing vosk/model
    returns "" after a soft fail so the pipeline can continue with a manual name.
    """
    model_dir = model_dir or DEFAULT_VOSK
    try:
        from vosk import Model, KaldiRecognizer
    except Exception:
        return ""
    if not os.path.isdir(model_dir):
        return ""
    try:
        wf = wave.open(wav_path, "rb")
    except Exception as e:
        raise RuntimeError("cannot open wav %s: %s" % (wav_path, e))
    if wf.getnchannels() != 1 or wf.getsampwidth() != 2:
        wf.close()
        raise RuntimeError("wav must be mono 16-bit PCM: %s" % wav_path)
    model = Model(model_dir)
    rec = KaldiRecognizer(model, wf.getframerate())
    rec.SetWords(True)
    chunks = []
    while True:
        data = wf.readframes(4000)
        if len(data) == 0:
            break
        if rec.AcceptWaveform(data):
            chunks.append(json.loads(rec.Result()).get("text", ""))
    chunks.append(json.loads(rec.FinalResult()).get("text", ""))
    wf.close()
    return " ".join(c for c in chunks if c).strip()


def label_from_audio(wav_path: str, model_dir: Optional[str] = None,
                     fallback_name: Optional[str] = None,
                     fallback_player_num: Optional[int] = None,
                     fallback_handicap: Optional[float] = None) -> ParsedLabel:
    """Transcribe + parse; apply fallbacks when speech is missing fields."""
    text = ""
    try:
        text = transcribe_wav(wav_path, model_dir)
    except Exception:
        text = ""
    parsed = parse_golfer_utterance(text)
    if parsed.name is None and fallback_name:
        parsed.name = fallback_name
    if parsed.player_num is None and fallback_player_num is not None:
        parsed.player_num = int(fallback_player_num)
    if parsed.handicap is None and fallback_handicap is not None:
        parsed.handicap = float(fallback_handicap)
    return parsed
