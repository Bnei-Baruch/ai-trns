"""
A locate job (params["kind"] = "locate") -> its result document. The worker gives the means (Means): sound
of a file or URL, transcripts (cached by kmedia file id), progress and cancel; nothing here needs a GPU itself.

    params: mode ("clip" / "text"), lang, date (YYYY-MM-DD), name (the clip's file name), uid (one unit only)
    clip mode: the job's audio is the clip; text mode: the job's text.txt

Result document (GET /jobs/{id}/result?format=json):
    {"version": 1, "kind": "locate", "mode", "query": {"date", "name", "uid", "lang"},
     "duration_s": the clip's length (text mode: 0), "words": [] (a locate document has no words of its own),
     "found": bool,
     "match": {"uid", "unit_name", "content_type", "file_id", "file_name", "start_s", "end_s", "method"
               ("audio" / "text"), "score", "link"; audio: "fine", "tail_score"; text: "found", "text_words",
               "matched_words", "places", "diff"} or null,
     "candidates": [{"uid", "unit_name", "content_type", "file_id", "file_name", "name_score",
                     "audio": {"score", "start_s"}?, "text": {"score", "start_s", "end_s"}?, "error"?}],
     "error": why nothing was looked at (no date, kmedia failed) -- only when there are no candidates}
"""
import logging
from dataclasses import dataclass
from typing import Callable, Optional

from .. import textdiff
from . import audiomatch, kmedia, textmatch

log = logging.getLogger("ai-trns")

VERSION = 1
# A text match this good ends the search: the next lessons are not transcribed
STOP_SCORE = 0.8
# A clip whose transcript has fewer words is not looked for by text
MIN_CLIP_WORDS = 5


class Cancelled(Exception):
    pass


@dataclass
class Means:
    """What the engine gets from the worker"""
    pcm: Callable[[str], "object"]                      # path or URL -> 16 kHz mono float32
    transcript: Callable[[dict, str], dict]             # candidate, lang -> words document (cached)
    transcribe_pcm: Optional[Callable[["object", str], dict]]   # clip sound, lang -> words document; None: no model
    progress: Callable[[str, float], None]
    cancelled: Callable[[], bool]
    candidates: Callable[..., list] = kmedia.candidates


def _check(means: Means):
    if means.cancelled():
        raise Cancelled()


def _brief(c: dict) -> dict:
    return {k: c[k] for k in ("uid", "unit_name", "content_type", "file_id", "file_name", "name_score")}


def _doc(params: dict, mode: str, duration: float, candidates: list, match: Optional[dict],
         error: Optional[str] = None) -> dict:
    doc = {"version": VERSION, "kind": "locate", "mode": mode,
           "query": {k: params.get(k) for k in ("date", "name", "uid", "lang")},
           "duration_s": round(duration, 3), "words": [], "found": match is not None, "match": match,
           "candidates": candidates}
    if error:
        doc["error"] = error
    return doc


def _match(c: dict, lang: str, start: float, end: float, method: str, score: float, **extra) -> dict:
    return {**{k: c[k] for k in ("uid", "unit_name", "content_type", "file_id", "file_name")},
            "start_s": start, "end_s": end, "method": method, "score": score,
            "link": kmedia.link(c["uid"], start, end, lang), **extra}


def _candidates(params: dict, means: Means, name: Optional[str]) -> tuple[list, Optional[str]]:
    date = params.get("date") or kmedia.date_of(name or "")
    if not date and not params.get("uid"):
        return [], "no date: give `date` or a file name with YYYY-MM-DD in it"
    try:
        return means.candidates(date, params["lang"], clip_name=name, uid=params.get("uid")), None
    except Exception as e:
        log.warning("locate: kmedia: %s", e)
        return [], f"kmedia: {e}"


def _by_text(text: str, cands: list, seen: list, lang: str, means: Means, share: tuple[float, float]) -> Optional[dict]:
    """The text in the candidates' transcripts: the best place, the search ending at a place of STOP_SCORE"""
    best = None
    lo, hi = share
    for n, c in enumerate(cands):
        _check(means)
        means.progress("transcribing", lo + (hi - lo) * n / len(cands))
        try:
            words = textdiff.words_of(means.transcript(c, lang))
        except Cancelled:
            raise
        except Exception as e:
            log.warning("locate: transcript of %s (%s): %s", c["file_name"], c["file_id"], e)
            seen[n]["error"] = f"transcript: {e}"[:300]
            continue
        place = textmatch.find(text, words)
        if not place:
            seen[n]["text"] = {"score": 0.0}
            continue
        seen[n]["text"] = {k: place[k] for k in ("score", "start_s", "end_s")}
        if best is None or place["score"] > best[1]["score"]:
            best = (c, place)
        if place["score"] >= STOP_SCORE:
            break
    if best is None:
        return None
    c, place = best
    return _match(c, lang, place["start_s"], place["end_s"], "text", place["score"],
                  **{k: place[k] for k in ("found", "text_words", "matched_words", "places", "diff")})


def run_text(params: dict, text: str, means: Means) -> dict:
    lang = params["lang"]
    cands, error = _candidates(params, means, None)
    seen = [_brief(c) for c in cands]
    match = _by_text(text, cands, seen, lang, means, (0.0, 1.0)) if cands else None
    return _doc(params, "text", 0.0, seen, match, error if not cands else None)


def run_clip(params: dict, clip_source: str, means: Means) -> dict:
    lang = params["lang"]
    name = params.get("name")
    means.progress("reading_clip", 0.0)
    clip = means.pcm(clip_source)
    duration = len(clip) / audiomatch.SR
    cands, error = _candidates(params, means, name)
    seen = [_brief(c) for c in cands]
    if not cands:
        return _doc(params, "clip", duration, seen, None, error or "no lessons on that date")
    # 1. the sound, the best named lesson first
    for n, c in enumerate(cands):
        _check(means)
        means.progress("comparing_sound", 0.5 * n / len(cands))
        try:
            m = audiomatch.locate(clip, means.pcm(c["url"]))
        except Cancelled:
            raise
        except Exception as e:
            log.warning("locate: sound of %s (%s): %s", c["file_name"], c["file_id"], e)
            seen[n]["error"] = f"sound: {e}"[:300]
            continue
        if m is None:
            seen[n]["audio"] = {"score": 0.0}
            continue
        seen[n]["audio"] = {"score": m.score, "start_s": m.start_s}
        if m.score >= audiomatch.MIN_SCORE:
            return _doc(params, "clip", duration, seen,
                        _match(c, lang, m.start_s, m.end_s, "audio", m.score, fine=m.fine, tail_score=m.tail_score))
    # 2. no lesson sounds the same (a translation, another recording): the clip's words
    if means.transcribe_pcm is None:
        return _doc(params, "clip", duration, seen, None)
    _check(means)
    means.progress("transcribing_clip", 0.5)
    words = means.transcribe_pcm(clip, lang)["words"]
    if len(words) < MIN_CLIP_WORDS:
        return _doc(params, "clip", duration, seen, None)
    text = " ".join(w["word"] for w in words)
    return _doc(params, "clip", duration, seen, _by_text(text, cands, seen, lang, means, (0.6, 1.0)))
