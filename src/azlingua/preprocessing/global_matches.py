"""Global normalized-key matches at the fixed 0.95 similarity threshold."""

from bisect import bisect_left
from collections import Counter, defaultdict
from difflib import SequenceMatcher

WIDTH = 6


def find_edges(keys):
    """Screen unordered pairs, independent of split membership."""
    ordered = sorted(keys, key=lambda key: (len(key), key))
    lengths = list(map(len, ordered))
    index = defaultdict(list)
    fallback = []
    for i, text in enumerate(ordered):
        # A ratio of at least 19/20 requires shorter length >= 19/21 of longer.
        start = bisect_left(lengths, (19 * len(text) + 20) // 21)
        hits = Counter()
        for gram in {text[k:k + WIDTH] for k in range(len(text) - WIDTH + 1)}:
            positions = index.get(gram, ())
            hits.update(positions[bisect_left(positions, start):])
        for j in fallback[bisect_left(fallback, start):]:
            hits.setdefault(j, 0)
        for j, count in hits.items():
            other = ordered[j]
            # Each unmatched character can disrupt at most one disjoint block.
            budget = (len(text) + len(other)) // 20
            if count < len(other) // WIDTH - budget:
                continue
            a, b = sorted((other, text))
            matcher = SequenceMatcher(None, a, b, autojunk=False)
            if matcher.quick_ratio() >= 0.95:
                score = matcher.ratio()
                if score >= 0.95:
                    yield a, b, score
        for k in range(0, len(text) - WIDTH + 1, WIDTH):
            index[text[k:k + WIDTH]].append(i)
        if len(text) // WIDTH <= 2 * len(text) // 19:
            fallback.append(i)
