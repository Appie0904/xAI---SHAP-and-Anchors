## Research Question: 
### How do SHAP and anchor-style explanations compare in providing faithful and stable local explanations for this task?

## Setup

Python 3.10+ (3.11 or 3.12 recommended; depending on what scikit-learn and shap support on your OS).

```bash
pip install -r requirements.txt
```

## Running the code

After some experimenting I noticed that the the terminal doesn't always print the text properly. That's why it should be redirected to another txt file. 

```bash
python run_demo.py > log.txt
```

This prints the test accuracy/F1 and a few test tweets with SHAP terms + anchor words.

## Project structure

```
train.csv              
run_demo.py            # loads data, trains, prints explanations
requirements.txt
readme.md
src/
    disaster_xai/
        ->model.py           # TF-IDF + logistic regression, train/test split
        ->shap_explain.py    # SHAP word scores
        ->text_anchor.py     # simplified anchor search
```

# xAI---SHAP-and-Anchors
