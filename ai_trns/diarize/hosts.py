"""The hosts of a lesson that plays a recording (TASK-rav-clips.md).

A lesson marked "(מוקלט מתאריך …)" is a large piece of an earlier lesson of the Rav (up to an hour and more) played
as is, with one or two hosts speaking before or after it. archive-stt finds the earlier lesson and where its sound is
in this one (its audiomatch) and sends those spans with the job (`recorded`). Inside them the lesson is like any of
the Rav's (Rav / reader / students by diarization); a voice that speaks outside them, long enough and almost only
there, is a host: Host1, Host2 in the order they first speak. A host who reads stays a host (paragraphs: never the
reader).

Spans known only after the job (the Rav's clips archive-stt finds by its regions): PUT /jobs/{id}/recorded marks
the hosts in the finished job's document again (unmark, then mark) and renders its formats anew -- no GPU.

69tFaC6L (2026-12-09): the recording is 0:00-25:09 (source lesson 7ACGV64y), after it two voices that never speak
before -- 4 and 2 minutes.

Model-free, stdlib only.
"""
from typing import Optional

HOSTS = ("Host1", "Host2")
# not hosts whatever they do
TEACHERS = ("Rav", "Rabash")
# a host speaks at least this long outside the recording ...
MIN_S = 30.0
# ... and this share of their time is outside it
MIN_OUTSIDE = 0.8


def parse_spans(value) -> list[tuple[float, float]]:
    """[[start, end], ...] in seconds -> sorted [(start, end)]; ValueError if malformed"""
    if not isinstance(value, list):
        raise ValueError("a list of [start, end]")
    spans = []
    for span in value:
        if not isinstance(span, (list, tuple)) or len(span) != 2:
            raise ValueError("a list of [start, end]")
        start, end = float(span[0]), float(span[1])
        if not 0 <= start < end:
            raise ValueError(f"bad span [{span[0]}, {span[1]}]")
        spans.append((start, end))
    return sorted(spans)


def _inside(start: float, end: float, spans: list[tuple[float, float]]) -> float:
    return sum(max(0.0, min(end, b) - max(start, a)) for a, b in spans)


def find(words: list[dict], recorded: list[tuple[float, float]], min_s: float = MIN_S,
         min_outside: float = MIN_OUTSIDE) -> dict[str, str]:
    """{speaker: Host1 / Host2} for the voices that speak outside the recorded spans (see the module)"""
    total, outside, first = {}, {}, {}
    for w in words:
        speaker = w.get("speaker")
        if speaker is None or speaker in TEACHERS or speaker in HOSTS:
            continue
        d = max(0.0, w["end"] - w["start"])
        out = d - _inside(w["start"], w["end"], recorded)
        total[speaker] = total.get(speaker, 0.0) + d
        outside[speaker] = outside.get(speaker, 0.0) + out
        if out > 0 and speaker not in first:
            first[speaker] = w["start"]
    candidates = [s for s in total if outside[s] >= min_s and outside[s] >= min_outside * total[s]]
    chosen = sorted(candidates, key=lambda s: -outside[s])[:len(HOSTS)]
    return {s: host for s, host in zip(sorted(chosen, key=lambda s: first[s]), HOSTS)}


def unmark(doc: dict) -> None:
    """Undoes mark: the hosts' words get their voices back (doc["stats"]["hosts"]), the spans are dropped"""
    stats = doc.get("stats") or {}
    voices = {h["speaker"]: h["voice"] for h in stats.get("hosts") or []}
    for w in doc["words"]:
        if w.get("speaker") in voices:
            w["speaker"] = voices[w["speaker"]]
    doc.pop("recorded", None)
    stats.pop("hosts", None)


def mark(doc: dict, recorded: list[tuple[float, float]]) -> Optional[dict]:
    """Renames the hosts' words in the diarization document; keeps the spans in doc["recorded"] and what was found
    in doc["stats"]["hosts"]: [{"speaker": Host1, "voice": the cluster's name before, "seconds"}]"""
    hosts = find(doc["words"], recorded)
    seconds = {}
    for w in doc["words"]:
        if w.get("speaker") in hosts:
            seconds[w["speaker"]] = seconds.get(w["speaker"], 0.0) + max(0.0, w["end"] - w["start"])
            w["speaker"] = hosts[w["speaker"]]
    doc["recorded"] = [[round(a, 3), round(b, 3)] for a, b in recorded]
    doc.setdefault("stats", {})["hosts"] = [{"speaker": host, "voice": voice, "seconds": round(seconds.get(voice, 0.0))}
                                            for voice, host in sorted(hosts.items(), key=lambda x: x[1])]
    return hosts
