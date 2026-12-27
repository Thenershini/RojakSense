import os, re
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, classification_report, ConfusionMatrixDisplay

LABELS = ["negative", "neutral", "positive"]

def get_label(answer):
    """Find the label inside a model's answer."""
    answer = str(answer).lower()
    answer = re.sub(r"<think>.*?</think>", " ", answer, flags=re.S)
    found = [label for label in LABELS if label in answer]
    return found[0] if len(found) == 1 else "invalid"

def macro_f1(true, pred):
    return f1_score(true, pred, labels=LABELS, average="macro", zero_division=0)

def evaluate(data, answers, model_name, seconds=None):
    """Score one model. answers = one answer per row of data, in the same order."""
    assert len(data) == len(answers), "Number of answers must match number of comments"

    result = data[["id", "text", "label", "lang_id", "sarcasm"]].copy()
    result["answer"] = list(answers)
    result["prediction"] = [get_label(a) for a in answers]
    true, pred = result["label"], result["prediction"]
    cm = result[result["lang_id"] == "cm"]

    row = {
        "model": model_name,
        "accuracy": round(accuracy_score(true, pred), 4),
        "macro_f1": round(macro_f1(true, pred), 4),
        "macro_f1_code_mixed": round(macro_f1(cm["label"], cm["prediction"]), 4),
        "invalid": int((pred == "invalid").sum()),
        "ms_per_comment": round(1000 * seconds / len(data), 2) if seconds is not None else None,
    }
    for name, value in row.items():
        print(f"{name}: {value}")
    print()
    print(classification_report(true, pred, labels=LABELS, digits=3, zero_division=0))

    # Save the predictions and add the scores to one shared table
    short_name = re.sub(r"\W+", "_", model_name)
    result.to_csv(f"predictions_{short_name}.csv", index=False, encoding="utf-8-sig")
    table = pd.DataFrame([row])
    if os.path.exists("results.csv"):
        old = pd.read_csv("results.csv")
        table = pd.concat([old[old["model"] != model_name], table])
    table.to_csv("results.csv", index=False)

    # Confusion matrix
    names = LABELS + (["invalid"] if row["invalid"] else [])
    ConfusionMatrixDisplay.from_predictions(true, pred, labels=names, cmap="Blues")
    plt.title(model_name)
    plt.savefig(f"confusion_{short_name}.png", dpi=150, bbox_inches="tight")
    plt.show()
