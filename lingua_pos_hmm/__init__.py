import math
from collections import Counter, defaultdict


def train(sentences: list[list[tuple[str, str]]]) -> dict:
    """Fit an HMM from tagged sentences."""
    initial: Counter[str] = Counter()
    transitions: dict[str, Counter[str]] = defaultdict(Counter)
    emissions: dict[str, Counter[str]] = defaultdict(Counter)
    tags: Counter[str] = Counter()
    for sentence in sentences:
        if not sentence:
            continue
        initial[sentence[0][1]] += 1
        for word, tag in sentence:
            tags[tag] += 1
            emissions[tag][word] += 1
        for (_, first), (_, second) in zip(sentence, sentence[1:]):
            transitions[first][second] += 1
    all_tags = sorted(tags)
    tag_total = sum(tags.values())
    smoothing = 1e-6
    return {
        "tags": all_tags,
        "initial": {tag: math.log((initial[tag] + smoothing) / (len(sentences) + smoothing * len(all_tags)))
                    for tag in all_tags},
        "transition": {
            tag: {other: math.log((transitions[tag][other] + smoothing) / (tags[tag] + smoothing * len(all_tags)))
                  for other in all_tags}
            for tag in all_tags
        },
        "emission": {
            tag: {word: math.log((count + smoothing) / (tags[tag] + smoothing * (tags[tag] + 1)))
                  for word, count in emissions[tag].items()}
            for tag in all_tags
        },
        "unknown": {tag: math.log(smoothing / (tags[tag] + smoothing * (tags[tag] + 1))) for tag in all_tags},
    }


def tag(model: dict, words: list[str]) -> list[str]:
    """Decode the most likely tag sequence with the Viterbi algorithm."""
    if not words:
        return []
    tags = model["tags"]
    previous = {
        state: model["initial"][state] + model["emission"][state].get(words[0], model["unknown"][state])
        for state in tags
    }
    backpointers: list[dict[str, str]] = []
    for word in words[1:]:
        current: dict[str, float] = {}
        pointer: dict[str, str] = {}
        for state in tags:
            emission = model["emission"][state].get(word, model["unknown"][state])
            best_state, best_score = None, float("-inf")
            for prior in tags:
                score = previous[prior] + model["transition"][prior][state] + emission
                if score > best_score:
                    best_state, best_score = prior, score
            current[state] = best_score
            pointer[state] = best_state
        previous = current
        backpointers.append(pointer)
    best = max(tags, key=lambda state: previous[state])
    sequence = [best]
    for pointer in reversed(backpointers):
        best = pointer[best]
        sequence.append(best)
    return list(reversed(sequence))
