import numpy as np

from ai_trns.diarize import regions

RAV, OTHER = np.array([1.0, 0.0]), np.array([0.0, 1.0])


def chunks(voices: list, n_frames: int = 10):
    """One 1 s chunk per second, one local speaker active in all its frames: voices[i] its embedding"""
    seg = np.ones((len(voices), n_frames, 1))
    emb = np.stack([v[None] for v in voices])
    return seg, emb


def test_curve_follows_whoever_speaks():
    seg, emb = chunks([OTHER] * 3 + [RAV] * 3)
    c = regions.curve(seg, emb, RAV[None], 0.0, 1.0, 1.0, 6.0)
    assert np.allclose(c[:6], [0, 0, 0, 1, 1, 1])
    assert np.isnan(c[6])  # past the end: nobody


def test_inactive_local_speakers_do_not_vote():
    seg = np.ones((2, 4, 2))
    seg[:, :, 1] = 0
    emb = np.stack([np.stack([RAV, np.full(2, np.nan)])] * 2)
    assert np.allclose(regions.curve(seg, emb, RAV[None], 0.0, 1.0, 1.0, 2.0)[:2], [1, 1])


def test_find_bridges_short_dips_and_silence_and_drops_short_regions():
    v = np.array([0.1] * 10 + [0.7] * 20 + [0.2] * 3 + [np.nan] * 8 + [0.6] * 20 + [0.1] * 30 + [0.7] * 10 + [0.1] * 5)
    assert regions.find(v, min_s=25) == [(10.0, 61.0)]
    assert regions.find(v, min_s=5) == [(10.0, 61.0), (91.0, 101.0)]


def test_find_needs_enter_to_start():
    assert regions.find(np.array([0.5] * 100)) == []


def test_owns_a_word_inside_a_region_unless_someone_else_speaks_there():
    v = np.array([0.7] * 100)
    v[40:43] = 0.1  # a short question inside the Rav's insert
    v[50:55] = 0.5  # another voice of the recording, close to his
    found = [(0.0, 100.0)]
    assert regions.owns(v, found, 10.0, 10.4)
    assert not regions.owns(v, found, 41.0, 41.5)
    assert not regions.owns(v, found, 52.0, 52.5)
    assert not regions.owns(v, found, 100.5, 101.0)
    v[60:70] = np.nan
    assert regions.owns(v, found, 64.0, 65.0)


def test_summary():
    v = np.array([0.6, 0.8, np.nan, 0.7])
    assert regions.summary(v, [(0.0, 4.0)]) == [{"start": 0.0, "end": 4.0, "similarity": 0.7}]
