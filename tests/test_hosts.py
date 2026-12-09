import pytest

from ai_trns.diarize import hosts, labels
from ai_trns.paragraphs import build


def words(spec):
    """spec: [(speaker, start, end)] -> one word per second of each span"""
    out = []
    for speaker, start, end in spec:
        t = start
        while t < end:
            out.append({"word": "מילה", "start": t, "end": t + 0.8, "speaker": speaker, "cue": len(out)})
            t += 1
    return out


def test_parse_spans():
    assert hosts.parse_spans([[30, 40], [0, 10.5]]) == [(0.0, 10.5), (30.0, 40.0)]
    for bad in ({"a": 1}, [[1]], [[5, 2]], [[-1, 2]]):
        with pytest.raises(ValueError):
            hosts.parse_spans(bad)


def test_voices_outside_the_recording_are_the_hosts_by_first_appearance():
    ws = words([("SPEAKER_00", 0, 100),  # a student of the recorded lesson
                ("Rav", 100, 300),
                ("SPEAKER_03", 300, 340),  # after the recording: the second host speaks first
                ("SPEAKER_02", 340, 500),
                ("SPEAKER_04", 500, 510),  # too short
                ("SPEAKER_00", 510, 520)])  # mostly inside: not a host
    found = hosts.find(ws, [(0.0, 300.0)])
    assert found == {"SPEAKER_03": "Host1", "SPEAKER_02": "Host2"}


def test_at_most_two_hosts_the_longest():
    ws = words([("A", 0, 40), ("B", 40, 140), ("C", 140, 240)])
    assert hosts.find(ws, []) == {"B": "Host1", "C": "Host2"}


def test_mark_renames_and_reports():
    doc = {"kind": "diarize", "words": words([("Rav", 0, 100), ("SPEAKER_01", 100, 160)]), "stats": {}}
    hosts.mark(doc, [(0.0, 100.0)])
    assert {w["speaker"] for w in doc["words"]} == {"Rav", "Host1"}
    assert doc["recorded"] == [[0.0, 100.0]]
    assert doc["stats"]["hosts"] == [{"speaker": "Host1", "voice": "SPEAKER_01", "seconds": 48}]
    assert labels.display_name("Host1") == "מנחה 1"


def test_a_host_who_reads_is_not_the_reader():
    ws = words([("Host1", 0, 30)])
    ws[0]["word"] = "קטע"
    ws[1]["word"] = "מספר"
    turns = build.speaker_turns(ws)
    assert build.reader_turns(ws, turns, "מילה " * 50) == set()
    other = [{**w, "speaker": "SPEAKER_01"} for w in ws]
    assert build.reader_turns(other, build.speaker_turns(other), None) == {0}


def test_a_diarize_job_takes_the_recorded_spans(client):
    from tests.test_timed import H, words_json
    url = {"url": "https://cdn.example.org/a.mp3"}
    files = {"words": ("w.json", words_json())}
    r = client.post("/diarize/words", headers=H, data={**url, "recorded": "[[0, 1500.5]]"}, files=files)
    assert r.status_code == 202, r.text
    assert r.json()["params"]["recorded"] == [[0.0, 1500.5]]
    r = client.post("/diarize/words", headers=H, data=url, files={"words": ("w.json", words_json())})
    assert "recorded" not in r.json()["params"]
    for bad in ("[[5, 1]]", "nope", "{}"):
        r = client.post("/diarize/words", headers=H, data={**url, "recorded": bad}, files={"words": ("w.json", words_json())})
        assert r.status_code == 400, bad
