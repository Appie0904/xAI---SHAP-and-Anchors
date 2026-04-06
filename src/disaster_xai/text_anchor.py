import re

import numpy as np

# Match word tokens (letters/digits/underscore)
word_pattern = re.compile(r"\b\w+\b")


def find_text_anchor(predict_prob, text, threshold=0.9, n_samples=150, seed=42):
    """
    Greedy anchor: shrink a set of token indices until removing any more would break
    """
    rng = np.random.default_rng(seed)
    toks = word_pattern.findall(text.lower())
    if not toks:
        return (), 1.0

    pred = int(np.argmax(predict_prob([text])[0]))
    # Non-anchor tokens with this probability are kept when we perturb.
    keep_p = 0.35

    def precision(idx_set):
        hits = 0
        for sample in range(n_samples):
            parts = []
            for i, t in enumerate(toks):
                if i in idx_set:
                    parts.append(t)
                elif rng.random() < keep_p:
                    parts.append(t)
            p = predict_prob([" ".join(parts)])[0]
            if int(np.argmax(p)) == pred:
                hits += 1
        return hits / n_samples

    # start with all tokens in the anchor, then try removing one by one
    anchor = set(range(len(toks)))
    cur = precision(anchor)
    order = list(range(len(toks)))
    rng.shuffle(order)

    done = True
    while done:
        done = False
        for i in order:
            if i not in anchor or len(anchor) <= 1:
                continue
            trial = set(anchor)
            trial.remove(i)
            pt = precision(trial)
            if pt >= threshold:
                anchor = trial
                cur = pt
                done = True

    return tuple(toks[i] for i in sorted(anchor)), cur
