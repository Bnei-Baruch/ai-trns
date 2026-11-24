"""
Where a text is in a transcript (heard words with times): a quote of the lesson, or the words of a clip cut from it.
The same rules as archive-stt's phrase search (search/search.go), so both find the same places:

1. Exact: the text's words, all of them in order.
2. Fuzzy: every word of the text votes for where the text would start in the transcript; a place takes the votes
   of the places up to d around it (d: a quarter of the text -- a word added or dropped shifts the rest). Words
   heard more than MAX_WORD_HITS times do not vote. Of places closer than the text's length, the best; at most
   MAX_PLACES of them.
3. At each place the text is compared with the transcript there by ai_trns.textdiff (same normalization, and
   fuzzy-equal words: ktiv male / haser); a place needs MIN_SCORE of the text's words (archive-stt: 3 of 5).
   The first and the last equal words in a run (ANCHOR_GAP) are its start and end, so a common word matched far
   away does not stretch it. The diff of the piece comes with it.
4. One answer: the best share; of places nearly as good (TIE), the one whose length is nearest to the text's
   (best_first, as archive-stt's Locate picks one pair of start and end).
"""
from collections import Counter, defaultdict
from typing import Optional

from .. import textdiff

MAX_WORD_HITS = 200
MAX_PLACES = 3
ANCHOR_GAP = 3          # equal words at most this far apart (both sides) make a run
MIN_SCORE = 0.6
TIE = 0.05              # places whose shares differ less are told apart by their length


def keys(tokens) -> list[str]:
    return [k for k in (textdiff.norm(t) for t in tokens) if k]


def _exact(q: list[str], t: list[str], where: dict) -> list[int]:
    return [j for j in where.get(q[0], ()) if t[j:j + len(q)] == q]


def _places(q: list[str], where: dict) -> list[int]:
    """Where q would start, the best voted first, none closer than len(q) to a better one"""
    d = max(1, len(q) // 4)
    votes = Counter()
    for i, k in enumerate(q):
        hits = where.get(k, ())
        if len(hits) <= MAX_WORD_HITS:
            for j in hits:
                votes[j - i] += 1
    score = {o: sum(votes.get(o + x, 0) for x in range(-d, d + 1)) for o in votes}
    out = []
    for o in sorted(score, key=lambda o: (-score[o], o)):
        if all(abs(o - p) >= len(q) for p in out):
            out.append(o)
            if len(out) == MAX_PLACES:
                break
    return out


def _anchors(eq: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """The equal pairs (text index, transcript index) with a neighbour within ANCHOR_GAP on both sides"""
    def near(n: int, m: int) -> bool:
        return 0 <= m < len(eq) and abs(eq[m][0] - eq[n][0]) <= ANCHOR_GAP and abs(eq[m][1] - eq[n][1]) <= ANCHOR_GAP
    return [eq[n] for n in range(len(eq)) if near(n, n - 1) or near(n, n + 1)]


def find_all(text: str, words: list[textdiff.Word], threshold: float = textdiff.FUZZY_THRESHOLD,
             min_score: float = MIN_SCORE) -> list[dict]:
    """The places of the text in the heard words, the best first: [{"start_s", "end_s", "score" (share of the
    text's words there), "found" ("exact" / "fuzzy"), "text_words", "matched_words", "first_word", "last_word"
    (indices in words), "diff" (ai_trns.textdiff of the text against the piece)}]"""
    heard = [(n, textdiff.norm(w.text)) for n, w in enumerate(words)]
    heard = [(n, k) for n, k in heard if k]
    q = keys(text.split())
    t = [k for _, k in heard]
    if not q or not t:
        return []
    where = defaultdict(list)
    for j, k in enumerate(t):
        where[k].append(j)

    def place(first: int, last: int, matched: int, found: str) -> dict:
        a, b = heard[first][0], heard[last][0]
        return {"start_s": round(words[a].start, 3), "end_s": round(words[b].end, 3),
                "score": round(matched / len(q), 3), "found": found, "text_words": len(q), "matched_words": matched,
                "first_word": a, "last_word": b, "diff": textdiff.compare(text, words[a:b + 1], threshold)}

    exact = _exact(q, t, where)
    if exact:
        return [place(j, j + len(q) - 1, len(q), "exact") for j in exact]
    out = []
    slack = max(20, len(q) // 2)
    for o in _places(q, where):
        lo, hi = max(0, o - slack), min(len(t), o + len(q) + slack)
        eq = [(op[1], lo + op[2]) for op in textdiff.word_ops(q, t[lo:hi], threshold) if op[0] == "eq"]
        if len(eq) < min_score * len(q):
            continue
        run = _anchors(eq) or eq
        out.append(place(run[0][1], run[-1][1], len(eq), "fuzzy"))
    return best_first(out, len(q))


def best_first(places: list[dict], n: int) -> list[dict]:
    """Places by share of the text's words found; of places within TIE of the best share, the one whose span in
    heard words is nearest to the text's n words first (archive-stt Locate: the pair of start and end nearest to
    the fragment's length) -- a quote read and then said again is found where it is said whole"""
    if not places:
        return places
    top = max(p["score"] for p in places)
    span = lambda p: abs((p["last_word"] - p["first_word"] + 1) - n)
    return sorted(places, key=lambda p: (p["score"] < top - TIE, span(p) if p["score"] >= top - TIE else 0,
                                         -p["score"]))


def find(text: str, words: list[textdiff.Word], **kw) -> Optional[dict]:
    """The best place of the text (find_all), with "places": how many were found; None if none"""
    places = find_all(text, words, **kw)
    return {**places[0], "places": len(places)} if places else None
