from lingua_pos_hmm import tag, train


CORPUS = [
    [("the", "DET"), ("dog", "NOUN"), ("barks", "VERB")],
    [("the", "DET"), ("cat", "NOUN"), ("sleeps", "VERB")],
    [("a", "DET"), ("dog", "NOUN"), ("runs", "VERB")],
    [("the", "DET"), ("cat", "NOUN"), ("runs", "VERB")],
]


def test_trains_and_tags_known_words():
    model = train(CORPUS)
    assert set(model["tags"]) == {"DET", "NOUN", "VERB"}
    assert tag(model, ["the", "dog", "barks"]) == ["DET", "NOUN", "VERB"]


def test_empty_input():
    assert tag(train(CORPUS), []) == []


def test_unknown_word_still_gets_a_tag():
    result = tag(train(CORPUS), ["the", "unicorn", "runs"])
    assert len(result) == 3
    assert result[0] == "DET"


def test_empty_corpus():
    model = train([])
    assert model["tags"] == []
