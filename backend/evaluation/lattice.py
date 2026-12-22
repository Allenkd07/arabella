"""Word-level scoring against several correct transcripts of one clip.

A clip may have alternatives beside its reference, e.g. a verbatim transcript ("അപ്പോ ... കൊണ്ട് തരണം") beside a
normalized one ("അപ്പോൾ ... കൊണ്ടുത്തരണം"). Scoring against whichever whole transcript is closest penalizes an engine
that follows one in some places and the other elsewhere. Here the transcripts are merged into a lattice: each is
aligned word by word with the reference, the words they all share split it into slots, and each slot offers the
reference's words or any alternative's words for that stretch. A stretch where they differ stays whole, so halves of
two spellings of one phrase never combine. The hypothesis is scored against the cheapest path through the lattice.
"""

from collections.abc import Sequence

from evaluation.metrics import count_errors, edit_distance, normalize

Option = tuple[str, ...]


def best_reference_text(references: Sequence[str], hypothesis: str) -> str:
    """The transcript to score hypothesis against: references[0] (the reference) or one of the alternatives after
    it, whole, or the cheapest mix of them word by word, whichever has the fewest word edits, then character edits.
    A whole transcript is returned as written (it wins ties); a mix as normalized words."""
    def cost(text: str) -> tuple[int, int]:
        counts = count_errors(text, hypothesis)
        return counts.word_edits, counts.char_edits

    candidates = list(references)
    if len(references) > 1:
        mixed = " ".join(cheapest_path(references, hypothesis))
        if mixed not in {normalize(r) for r in references}:
            candidates.append(mixed)
    return min(candidates, key=cost)  # min keeps the first of equals: the reference, then alternatives in order


def cheapest_path(references: Sequence[str], hypothesis: str) -> list[str]:
    """Normalized words of the path through the references' lattice with the fewest word edits to hypothesis;
    ties take the reference's words."""
    hyp = normalize(hypothesis).split()
    words = [normalize(r).split() for r in references]
    slots = lattice(words[0], words[1:])

    # Edit distance where the reference is the concatenation of one option per slot: each slot carries the row
    # "edits so far against hyp[:j]" forward through every option and keeps the cheapest per j.
    row = list(range(len(hyp) + 1))
    history: list[tuple[list[Option], list[list[list[int]]], list[int]]] = []
    for options in slots:
        tables = [_extend(row, option, hyp) for option in options]
        last_rows = [table[-1] for table in tables]
        choice = [min(range(len(options)), key=lambda o, j=j: last_rows[o][j]) for j in range(len(hyp) + 1)]
        row = [tables[choice[j]][-1][j] for j in range(len(hyp) + 1)]
        history.append((options, tables, choice))

    chosen: list[Option] = []
    j = len(hyp)
    for options, tables, choice in reversed(history):
        option, table = options[choice[j]], tables[choice[j]]
        r = len(option)
        while r:  # back to this slot's first row, the previous slot's last
            if j and table[r][j] == table[r - 1][j - 1] + (option[r - 1] != hyp[j - 1]):
                r, j = r - 1, j - 1
            elif table[r][j] == table[r - 1][j] + 1:
                r -= 1
            else:
                j -= 1
        chosen.append(option)
    return [word for option in reversed(chosen) for word in option]


def lattice(reference: list[str], alternatives: list[list[str]]) -> list[list[Option]]:
    """Slots of options (word tuples, possibly empty), the reference's first; concatenating every slot's first
    option gives the reference, and every slot's option from one alternative gives that alternative."""
    if not reference:  # one slot holding each transcript whole
        return [list(dict.fromkeys([(), *(tuple(a) for a in alternatives)]))]
    syncs = [_sync_points(reference, alternative) for alternative in alternatives]
    boundaries = sorted(set(range(len(reference) + 1)).intersection(*syncs))
    slots: list[list[Option]] = []
    for start, end in zip(boundaries, boundaries[1:]):
        options: list[Option] = [tuple(reference[start:end])]
        for alternative, sync in zip(alternatives, syncs):
            option = tuple(alternative[sync[start]:sync[end]])
            if option not in options:
                options.append(option)
        slots.append(options)
    return slots


def _sync_points(reference: list[str], alternative: list[str]) -> dict[int, int]:
    """Reference word positions where the alternative can be cut in step with it -> the alternative's position
    there: the edges of every stretch where they differ, and inside a stretch made only of one-for-one swaps of
    spelling variants (അപ്പോൾ ഞങ്ങൾക്കൊരു / അപ്പോ ഞങ്ങക്കൊരു: two independent swaps). A stretch with a split, join or
    extra word (കൊണ്ടുത്തരണം ഇല്ലെങ്കിൽ / കൊണ്ട് തരണം ഇല്ലെങ്കി) stays whole. A position with two candidates (words inserted
    there) is left out, so the insertion joins a neighbouring slot."""
    pairs = _align(reference, alternative)
    same = [r is not None and a is not None and reference[r] == alternative[a] for r, a in pairs]
    # For each pair in a stretch of differences: whether every pair of that stretch is a one-for-one swap.
    swaps_only = [False] * len(pairs)
    start = 0
    while start < len(pairs):
        end = start + 1
        if not same[start]:
            while end < len(pairs) and not same[end]:
                end += 1
            only = all(r is not None and a is not None and _variants(reference[r], alternative[a]) for r, a in pairs[start:end])
            swaps_only[start:end] = [only] * (end - start)
        start = end
    candidates: dict[int, set[int]] = {}
    ref_at = alt_at = 0
    for k in range(len(pairs) + 1):
        if k == 0 or k == len(pairs) or same[k - 1] or same[k] or (swaps_only[k - 1] and swaps_only[k]):
            candidates.setdefault(ref_at, set()).add(alt_at)
        if k < len(pairs):
            ref_at += pairs[k][0] is not None
            alt_at += pairs[k][1] is not None
    sync = {position: next(iter(found)) for position, found in candidates.items() if len(found) == 1}
    sync[0] = 0
    sync[len(reference)] = len(alternative)
    return sync


def _align(reference: list[str], alternative: list[str]) -> list[tuple[int | None, int | None]]:
    """A minimal word alignment that, among equally short ones, pairs the most similar words. Plain Levenshtein can
    pair every word with its neighbour when a split and a join cancel out (കൊണ്ടുത്തരണം → കൊണ്ട് തരണം early,
    റീഫണ്ട് ചെയ്യണം → റീഫണ്ടീയ്യണം later): as few word edits as the true alignment, but no word matches its variant."""
    rows, cols = len(reference), len(alternative)
    # cost[i][j] = (word edits, letters changed) aligning reference[:i] with alternative[:j]
    cost = [[(0, 0)] * (cols + 1) for _ in range(rows + 1)]
    for i in range(rows + 1):
        for j in range(cols + 1):
            if i == 0 and j == 0:
                continue
            options: list[tuple[int, int]] = []
            if i and j:
                r, a = reference[i - 1], alternative[j - 1]
                options.append(_plus(cost[i - 1][j - 1], (r != a, edit_distance(r, a))))
            if i:
                options.append(_plus(cost[i - 1][j], (1, len(reference[i - 1]))))
            if j:
                options.append(_plus(cost[i][j - 1], (1, len(alternative[j - 1]))))
            cost[i][j] = min(options)
    pairs: list[tuple[int | None, int | None]] = []
    i, j = rows, cols
    while i or j:
        if i and j:
            r, a = reference[i - 1], alternative[j - 1]
            if cost[i][j] == _plus(cost[i - 1][j - 1], (r != a, edit_distance(r, a))):
                i, j = i - 1, j - 1
                pairs.append((i, j))
                continue
        if i and cost[i][j] == _plus(cost[i - 1][j], (1, len(reference[i - 1]))):
            i -= 1
            pairs.append((i, None))
        else:
            j -= 1
            pairs.append((None, j))
    return pairs[::-1]


def _plus(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
    return a[0] + b[0], a[1] + b[1]


def _variants(a: str, b: str) -> bool:
    """Spellings of one word: at most half the letters of the longer differ (कपडे/कपडा, അപ്പോൾ/അപ്പോ)."""
    return edit_distance(a, b) * 2 <= max(len(a), len(b))


def _extend(row: list[int], option: Option, hyp: list[str]) -> list[list[int]]:
    """Edit-distance rows for option's words, starting from row (edits before this option against hyp[:j])."""
    table = [row]
    for word in option:
        previous, current = table[-1], [table[-1][0] + 1]
        for j, hyp_word in enumerate(hyp, start=1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (word != hyp_word)))
        table.append(current)
    return table
