"""Two inspectable text classifiers with disjoint training and evaluation sets.

The browser uses the exact fitted feature weights serialized by this module.
No token counts, vocabulary or inverse document frequencies come from the test set.
"""

import csv
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from textblob import TextBlob

from analysis import clean_text, label_from_score
from data_generation import COMMENTS, LABELS, ROOT

EXAMPLES = ROOT / "dashboard" / "examples.csv"
TABLE = str.maketrans("أإآٱىؤئ", "اااايوي")
MODELS = ("NB", "TFIDF")


def normalize(text: str) -> str:
    text = re.sub(r"https?://\S+|www\.\S+|@\w+", " ", text.lower().replace("’", "'"))
    text = re.sub(r"[\u064b-\u065f\u0670ـ]", "", text.translate(TABLE))
    text = text.replace("can't", "cannot").replace("won't", "will not")
    text = re.sub(r"n't\b", " not", text)
    return " ".join(re.findall("[a-z]+|[ء-غف-ي]+", text))


def features(text: str, method: str) -> Counter:
    words = normalize(text).split()
    tokens = Counter("w:" + word for word in words)
    tokens.update("p:" + a + " " + b for a, b in zip(words[:-1], words[1:], strict=True))
    if method == "TFIDF":
        for word in words:
            padded = "^" + word + "$"
            tokens.update("c:" + padded[i : i + 3] for i in range(len(word)))
    return tokens


def unit(vector):
    norm = math.sqrt(sum(x * x for x in vector.values())) or 1
    return {t: x / norm for t, x in vector.items()}


def fit(examples, method):
    """Train multinomial Naive Bayes or cosine similarity to class TF-IDF centroids."""
    if method not in MODELS:
        raise ValueError("Unknown method")
    rows = [(features(text, method), label) for text, label in examples]
    sizes = Counter(label for _, label in rows)
    if set(sizes) != set(LABELS):
        raise ValueError("Training requires all three labels")
    df = Counter(token for vector, _ in rows for token in vector)
    idf = {token: 1 + math.log((1 + len(rows)) / (1 + n)) for token, n in sorted(df.items())}
    counts = {label: Counter() for label in LABELS}
    for vector, label in rows:
        if method == "TFIDF":
            vector = unit({t: freq * idf[t] for t, freq in vector.items()})
        counts[label].update(vector)
    if method == "NB":
        # Add-one smoothing over the training vocabulary.
        totals = {label: sum(counts[label].values()) + len(df) for label in LABELS}
        weights = {
            token: [math.log((counts[label][token] + 1) / totals[label]) for label in LABELS]
            for token in idf
        }
        bias = [math.log(sizes[label] / len(rows)) for label in LABELS]
    else:
        centers = {label: unit(counts[label]) for label in LABELS}
        # The input norm is common to every class, so it cancels in argmax.
        weights = {
            token: [idf[token] * centers[label].get(token, 0) for label in LABELS] for token in idf
        }
        bias = [0.0] * len(LABELS)
    return {"method": method, "weights": weights, "bias": bias}


def predict(model, text):
    scores = model["bias"].copy()
    matched = False
    for token, freq in features(text, model["method"]).items():
        if token in model["weights"]:
            matched = True
            for i, weight in enumerate(model["weights"][token]):
                scores[i] += freq * weight
    if not matched or scores.count(max(scores)) > 1:
        return "unknown"
    return LABELS[scores.index(max(scores))]


def datasets(path: Path = EXAMPLES):
    groups = defaultdict(list)
    for label, comments in COMMENTS.items():
        groups["en", "train"].extend((text, label) for text in comments)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            key = row["language"], row["split"]
            if key not in {("ar", "train"), ("ar", "test"), ("en", "test")}:
                raise ValueError(f"Unexpected group {key}")
            groups[key].append((row["text"], row["label"]))
    for lang in ("en", "ar"):
        seen = set()
        for split in ("train", "test"):
            rows = groups[lang, split]
            if {label for _, label in rows} != set(LABELS):
                raise ValueError(f"Missing labels in {lang} {split}")
            for text, _ in rows:
                key = normalize(text)
                if not key or key in seen:
                    raise ValueError(f"Empty or overlapping example: {text}")
                seen.add(key)
    return groups


def metrics(pairs):
    """Count abstentions as errors and false negatives, including them in the denominator."""
    hits = sum(a == b for a, b in pairs)
    f1 = []
    for label in LABELS:
        tp = sum(a == b == label for a, b in pairs)
        den = sum(a == label for a, _ in pairs) + sum(b == label for _, b in pairs)
        f1.append(2 * tp / den if den else 0.0)
    return dict(
        correct=hits,
        n=len(pairs),
        accuracy=hits / len(pairs),
        macro_f1=sum(f1) / len(f1),
        unknown=sum(b == "unknown" for _, b in pairs),
    )


def experiment():
    groups = datasets()
    fitted, summary, details = {}, {}, []
    for lang in ("en", "ar"):
        training = groups[lang, "train"]
        fitted[lang] = {m: fit(training, m) for m in MODELS}
        predictions = defaultdict(list)
        for text, label in groups[lang, "test"]:
            results = {m: predict(model, text) for m, model in fitted[lang].items()}
            if lang == "en":
                results["TextBlob"] = label_from_score(
                    TextBlob(clean_text(text)).sentiment.polarity
                )
            for model, guess in results.items():
                predictions[model].append((label, guess))
                details.append(
                    dict(language=lang, text=text, reference=label, model=model, prediction=guess)
                )
        summary[lang] = {
            "training": len(training),
            "scores": {m: metrics(p) for m, p in predictions.items()},
        }
    return fitted, summary, details


if __name__ == "__main__":
    import json

    print(json.dumps(experiment()[1], indent=2))
