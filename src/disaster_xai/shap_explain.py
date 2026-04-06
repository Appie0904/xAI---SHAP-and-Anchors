import numpy as np
import shap


def word_shap_for_text(pipeline, text, background_texts, max_bg=400):
    vec = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]
    bg = background_texts[:max_bg]

    # transform text into the same TFIDF space
    x = vec.transform([text])
    bgm = vec.transform(bg)
    explainer = shap.LinearExplainer(clf, shap.maskers.Independent(bgm))
    sv = explainer(x)
    vals = np.asarray(sv.values)
    phi = vals[0, :, 1] if vals.ndim == 3 else vals[0]

    names = vec.get_feature_names_out()
    row = {}
    cx = x.tocoo()
    for _, c, v in zip(cx.row, cx.col, cx.data):
        if v:
            n = names[c]
            row[n] = row.get(n, 0.0) + float(phi[c])

    # Keep only features that appear in this text 
    token_set = set(text.lower().split())
    out = []
    for feat, score in sorted(row.items(), key=lambda z: abs(z[1]), reverse=True):
        if " " in feat:
            if all(p in token_set for p in feat.split()):
                out.append((feat, score))
        elif feat in token_set:
            out.append((feat, score))
    return out
