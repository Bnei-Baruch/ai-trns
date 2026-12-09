"""Timed words -> diarize cues that carry them. CPU only, stdlib only.

The input of a diarize job instead of an SRT: words that already have their times (a words document of the STT,
a diarize job's JSON result, words kept by a client), so the engine takes the times as they are -- no CTC
alignment. A cue is what the engine gives one speaker unless it is mixed (engine.diarize): the words' own
segment / cue index if every word has one, else runs of words cut at a pause or when too long.
"""
import json

# cues of words without a segment: cut at a pause this long, or before the cue gets longer than this
GAP_S = 1.0
MAX_CHARS = 84
MAX_S = 8.0


def _time(w: dict, key: str) -> float:
    v = w.get(key, w.get(key + "_s"))
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"no {key}")
    return float(v)


def parse_words(data: bytes) -> list[dict]:
    """A JSON list of words or a document with "words" (a words document, a diarize job's JSON result) ->
    [{"word", "start", "end", "group"}] in time order, empty words left out. A word: "word", "start" / "end"
    (or "start_s" / "end_s"), optional "segment" or "cue" (group: None without). ValueError if it is not that"""
    try:
        doc = json.loads(data.decode("utf-8-sig"))
    except (UnicodeDecodeError, ValueError) as e:
        raise ValueError(f"not JSON: {e}") from None
    words = doc.get("words") if isinstance(doc, dict) else doc
    if not isinstance(words, list):
        raise ValueError('no "words" list')
    out = []
    for i, w in enumerate(words):
        if not isinstance(w, dict) or not isinstance(w.get("word"), str):
            raise ValueError(f"word {i}: no text")
        try:
            start, end = _time(w, "start"), _time(w, "end")
        except ValueError as e:
            raise ValueError(f"word {i}: {e}") from None
        if not 0 <= start <= end:
            raise ValueError(f"word {i}: bad times {start}..{end}")
        text = " ".join(w["word"].split())
        if not text:
            continue
        group = w.get("segment", w.get("cue"))
        out.append({"word": text, "start": start, "end": end,
                    "group": group if isinstance(group, int) and not isinstance(group, bool) else None})
    if not out:
        raise ValueError("no words")
    out.sort(key=lambda w: w["start"])
    return out


def cues_from_words(words: list[dict], gap_s: float = GAP_S, max_chars: int = MAX_CHARS,
                    max_s: float = MAX_S) -> list[dict]:
    """parse_words' words -> [{"start", "end", "text", "words": [{"word", "start", "end"}]}]: by the words'
    groups if every word has one, else cut at a pause of gap_s or before max_chars / max_s"""
    by_group = all(w["group"] is not None for w in words)
    cues, cur = [], []

    def flush():
        if cur:
            cues.append({"start": cur[0]["start"], "end": max(w["end"] for w in cur),
                         "text": " ".join(w["word"] for w in cur),
                         "words": [{"word": w["word"], "start": w["start"], "end": w["end"]} for w in cur]})
            cur.clear()

    for w in words:
        if cur:
            if by_group:
                cut = w["group"] != cur[-1]["group"]
            else:
                chars = sum(len(x["word"]) + 1 for x in cur) + len(w["word"])
                cut = w["start"] - cur[-1]["end"] >= gap_s or chars > max_chars or w["end"] - cur[0]["start"] > max_s
            if cut:
                flush()
        cur.append(w)
    flush()
    return cues
