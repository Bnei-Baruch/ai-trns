"""Diarize on words timed already (ai_trns.diarize.timed): cues carry their words, the engine keeps their times"""
import json

import numpy as np
import pytest

from ai_trns import clip
from ai_trns.diarize import engine, timed
from tests.conftest import H, W
from tests.test_tools import diarize_doc


def words_json(**extra):
    return json.dumps({"words": [
        {"word": "שלום", "start": 0.1, "end": 0.5, **extra}, {"word": " עולם ", "start": 0.6, "end": 1.0, **extra},
        {"word": "", "start": 1.0, "end": 1.0}, {"word": "טוב", "start": 2.5, "end": 2.9, **extra}]}).encode()


def test_parse_words_takes_start_end_or_the_words_document_fields():
    assert timed.parse_words(words_json())[1] == {"word": "עולם", "start": 0.6, "end": 1.0, "group": None}
    doc = {"words": [{"word": "a", "start_s": 1.0, "end_s": 1.5, "segment": 3}]}  # a words document of the STT
    assert timed.parse_words(json.dumps(doc).encode()) == [{"word": "a", "start": 1.0, "end": 1.5, "group": 3}]
    assert timed.parse_words(b'[{"word": "b", "start": 2, "end": 3}, {"word": "a", "start": 1, "end": 2}]')[0]["word"] == "a"
    for bad in (b"junk", b'{"x": 1}', b'[{"word": "a"}]', b'[{"word": "a", "start": 2, "end": 1}]', b'[]',
                b'[{"word": "a", "start": true, "end": 1}]'):
        with pytest.raises(ValueError):
            timed.parse_words(bad)


def test_cues_by_the_words_groups_else_by_pauses():
    by_pause = timed.cues_from_words(timed.parse_words(words_json()))
    assert [(c["start"], c["end"], c["text"]) for c in by_pause] == [(0.1, 1.0, "שלום עולם"), (2.5, 2.9, "טוב")]
    assert by_pause[0]["words"] == [{"word": "שלום", "start": 0.1, "end": 0.5}, {"word": "עולם", "start": 0.6, "end": 1.0}]
    words = timed.parse_words(words_json(cue=0))
    words[2]["group"] = 1
    assert [c["text"] for c in timed.cues_from_words(words)] == ["שלום עולם", "טוב"]
    words[1]["group"] = 1  # a group, not a pause, cuts
    assert [c["text"] for c in timed.cues_from_words(words)] == ["שלום", "עולם טוב"]
    long = [{"word": "מילה", "start": i * 0.5, "end": i * 0.5 + 0.4, "group": None} for i in range(40)]
    assert all(len(c["text"]) <= timed.MAX_CHARS and c["end"] - c["start"] <= timed.MAX_S
               for c in timed.cues_from_words(long))


def test_cues_to_clip_keeps_the_words_inside():
    cues = timed.cues_from_words(timed.parse_words(words_json()))
    assert clip.cues_to_clip(cues, 0.55, 5.0) == [
        {"start": 0.0, "end": 0.45, "text": "עולם", "words": [{"word": "עולם", "start": 0.05, "end": 0.45}]},
        {"start": 1.95, "end": 2.35, "text": "טוב", "words": [{"word": "טוב", "start": 1.95, "end": 2.35}]}]


def test_the_engine_keeps_the_times_of_timed_words(monkeypatch):
    try:
        import ai_trns.transcriber  # noqa: F401 -- needs faster_whisper
    except ImportError:
        import sys
        import types
        monkeypatch.setitem(sys.modules, "ai_trns.transcriber",
                            types.SimpleNamespace(Cancelled=type("Cancelled", (Exception,), {})))
    d = object.__new__(engine.Diarizer)
    d.pipeline_name = "fake"
    d.torch = type("T", (), {"from_numpy": staticmethod(lambda a: a)})
    monkeypatch.setattr(engine.audio, "load_pcm", lambda path: np.zeros(engine.SR * 4, dtype=np.float32))
    d._diarize = lambda waveform, kwargs, hook: ([(0.0, 2.0, "A"), (2.0, 4.0, "B")], ["A", "B"], None, None)
    d._all_samples = lambda samples: ([], np.zeros((0, 0)))
    d._name_clusters = lambda labels, centroids, names, embs: ({"A": "Rav"}, [])

    def no_ctc(*a):
        raise AssertionError("timed words are not aligned again")
    d._cue_words = no_ctc
    doc = d.diarize("a.wav", timed.cues_from_words(timed.parse_words(words_json())))
    assert [(w["word"], w["start"], w["end"], w["speaker"], w["cue"]) for w in doc["words"]] == [
        ("שלום", 0.1, 0.5, "Rav", 0), ("עולם", 0.6, 1.0, "Rav", 0), ("טוב", 2.5, 2.9, "SPEAKER_00", 1)]
    assert (doc["stats"]["timed_cues"], doc["stats"]["vad_fallback_cues"]) == (2, 0)


def test_a_diarize_job_on_timed_words(client):
    url = {"url": "https://cdn.example.org/a.mp3"}
    r = client.post("/diarize/words", headers=H, data=url, files={"words": ("w.json", words_json())})
    assert r.status_code == 202, r.text
    job = r.json()
    assert job["params"]["timed_words"] is True
    client.post("/worker/lease", headers=W, json={"worker": "w1", "langs": [], "engines": ["diarize"]})
    cues = client.get(f"/worker/jobs/{job['id']}/files/cues.json", headers=W, params={"worker": "w1"}).json()
    assert [c["text"] for c in cues] == ["שלום עולם", "טוב"] and cues[1]["words"][0]["start"] == 2.5
    r = client.put(f"/worker/jobs/{job['id']}/result", headers=W, params={"worker": "w1"}, json=diarize_doc())
    assert r.status_code == 200, r.text
    assert client.get(f"/jobs/{job['id']}/result?format=srt", headers=H).status_code == 200
    # one of srt and words, a bad words file
    assert client.post("/diarize/words", headers=H, data=url).status_code == 400
    assert client.post("/diarize/words", headers=H, data=url, files=[
        ("words", ("w.json", words_json())), ("srt", ("a.srt", "1\n00:00:00,000 --> 00:00:01,000\nא\n".encode()))]).status_code == 400
    assert client.post("/diarize/srt", headers=H, data=url, files={"words": ("w.json", b"[]")}).status_code == 400
