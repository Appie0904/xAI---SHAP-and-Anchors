import sys
from pathlib import Path

import numpy as np
import pandas as pd

# This helps with issues with the import so that src doesnt have to be installed
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from disaster_xai.model import train_pipeline
from disaster_xai.shap_explain import word_shap_for_text
from disaster_xai.text_anchor import find_text_anchor

df = pd.read_csv("train.csv")
X, y = df["text"], df["target"]
model, scores, X_train, X_test, y_train, y_test = train_pipeline(X, y, test_size=0.2, random_state=42)

# Use only train texts as SHAP background.
bg = X_train.tolist()
print("test accuracy:", round(scores["test_accuracy"], 3), "f1:", round(scores["test_f1"], 3))

# three examples with prediction + SHAP + anchor.
for i in range(3):
    t = X_test.iloc[i]
    print("\n#", i, "label", int(y_test.iloc[i]), "|", t[:120])
    p = model.predict_proba([t])[0]
    print("pred", int(p.argmax()), "P(disaster)", round(float(p[1]), 3))
    for w, v in word_shap_for_text(model, t, bg)[:8]:
        print(w, round(v, 3))
    anchor, aprec = find_text_anchor(model.predict_proba, t)
    print("anchor", list(anchor), round(aprec, 3))
