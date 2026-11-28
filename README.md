# lingua-pos-hmm

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

> From-scratch Hidden Markov Model part-of-speech tagger with Viterbi decoding.

Part of [**Lingua Lab**](https://github.com/Sakibpedia/lingua-lab) — a family of small,
dependency-free analytical-linguistics libraries by [S M Nazmuz Sakib](https://github.com/Sakibpedia).

## Install

```bash
pip install -e .
```

No runtime dependencies — standard library only.

## Usage

```python
from lingua_pos_hmm import tag, train

corpus = [[("the", "DET"), ("dog", "NOUN")]]
model = train(corpus)
print(tag(model, ["the", "dog"]))
```

## Design notes

Transition, emission and initial probabilities are estimated from tagged sentences with log-space smoothing. Viterbi then finds the most probable tag sequence for an untagged sentence.

## Testing

```bash
pip install -e ".[dev]"
pytest
```

4 tests included.

## License

MIT © S M Nazmuz Sakib (2026).
