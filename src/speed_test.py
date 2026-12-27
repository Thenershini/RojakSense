"""Speed and memory test for all seven setups.

Same GPU, same 100 test comments, one comment at a time, one model at a time.
This is the waiting time a user of the app feels. The Qwen and Llama notebooks
timed batches of 16 instead, so their numbers per comment are different.
"""
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from baseline import Baseline
from models import MODELS, SentimentModel
from prompts import get_examples

N_COMMENTS = 100
N_WARM_UP = 5
ORDER = ["TF-IDF baseline"] + [f"{m} {s}" for m in MODELS for s in ("zero-shot", "few-shot", "QLoRA")]
PREDICTION_FILES = {
    "TF-IDF baseline": "predictions_TF_IDF_baseline.csv",
    "Qwen zero-shot": "predictions_Qwen3_8B_zero_shot.csv",
    "Qwen few-shot": "predictions_Qwen3_8B_few_shot.csv",
    "Qwen QLoRA": "predictions_Qwen3_8B_QLoRA.csv",
    "Llama zero-shot": "predictions_Llama_3_1_8B_zero_shot.csv",
    "Llama few-shot": "predictions_Llama_3_1_8B_few_shot.csv",
    "Llama QLoRA": "predictions_Llama_3_1_8B_QLoRA.csv",
}


def measure(predict, comments, on_gpu):
    """Time predict() on each comment. The warm-up comments are not counted."""
    texts = comments["text"].tolist()
    for text in texts[:N_WARM_UP]:
        predict(text)
    if on_gpu:
        torch.cuda.reset_peak_memory_stats()
    times, labels = [], []
    for text in texts[N_WARM_UP:]:
        start = time.perf_counter()
        labels.append(predict(text))
        times.append(1000 * (time.perf_counter() - start))
    row = {
        "mean_ms": round(float(np.mean(times)), 2),
        "median_ms": round(float(np.median(times)), 2),
        "p95_ms": round(float(np.percentile(times, 95)), 2),
        "comments_per_second": round(1000 / float(np.mean(times)), 2),
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if on_gpu else None,
        "device": torch.cuda.get_device_name(0) if on_gpu else "CPU",
    }
    return row, labels


def run(project, adapters_folder):
    """Run every setup that is not done yet. Safe to run again after a disconnect."""
    assert torch.cuda.is_available(), "No GPU. Go to Runtime > Change runtime type > T4 GPU"
    project = Path(project)
    out = project / "results" / "speed_test.csv"
    train = pd.read_csv(project / "data" / "train.csv")
    test = pd.read_csv(project / "data" / "test.csv")
    examples = get_examples(train)
    comments = test.sample(N_WARM_UP + N_COMMENTS, random_state=42)

    done = pd.read_csv(out).to_dict("records") if out.exists() else []
    finished = {r["setup"] for r in done}
    if finished and any(r["device"] not in ("CPU", torch.cuda.get_device_name(0)) for r in done):
        raise RuntimeError("The earlier rows used another GPU. Delete speed_test.csv and run again.")

    def save(setup, predict, on_gpu):
        if setup in finished:
            print(setup, "is already done. Skipped.")
            return
        row, labels = measure(predict, comments, on_gpu)
        saved = pd.read_csv(project / "results" / "predictions" / PREDICTION_FILES[setup]).set_index("id")
        expected = saved.loc[comments["id"].iloc[N_WARM_UP:], "prediction"].tolist()
        row["same_as_notebook"] = sum(a == b for a, b in zip(labels, expected))
        done.append({"setup": setup, **row})
        pd.DataFrame(done).to_csv(out, index=False)
        print(setup, row)

    if "TF-IDF baseline" not in finished:
        save("TF-IDF baseline", Baseline(train).predict, on_gpu=False)

    for name in MODELS:
        if {f"{name} {s}" for s in ("zero-shot", "few-shot", "QLoRA")} <= finished:
            print(name, "is already done. Skipped.")
            continue
        model = SentimentModel(name, adapters_folder)
        save(f"{name} zero-shot", lambda t: model.predict(t)[0], on_gpu=True)
        save(f"{name} few-shot", lambda t: model.predict(t, examples)[0], on_gpu=True)
        model.add_adapter()
        save(f"{name} QLoRA", lambda t: model.predict(t)[0], on_gpu=True)
        model.unload()

    save_environment(project / "results" / "environment.json")
    table = pd.DataFrame(done).set_index("setup").loc[ORDER].reset_index()
    table.to_csv(out, index=False)
    return table


def save_environment(path):
    """Write down the hardware and software versions for the report."""
    import bitsandbytes, gradio, peft, sklearn, transformers
    info = {
        "gpu": torch.cuda.get_device_name(0),
        "gpu_memory_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "bitsandbytes": bitsandbytes.__version__,
        "gradio": gradio.__version__,
        "scikit-learn": sklearn.__version__,
    }
    Path(path).write_text(json.dumps(info, indent=2))


def make_chart(table, path):
    import matplotlib.pyplot as plt
    colors = {"Qwen": "#257de0", "Llama": "#f47230"}      # same colours as Section 6
    llm = table[table["setup"] != "TF-IDF baseline"]
    bar_colors = [colors[s.split()[0]] for s in llm["setup"]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, column, title, fmt in [
            (axes[0], "mean_ms", "Mean time for one comment (ms)", "%.0f"),
            (axes[1], "peak_gpu_gb", "Peak GPU memory (GB)", "%.1f")]:
        bars = ax.barh(llm["setup"], llm[column], color=bar_colors, height=0.6)
        ax.bar_label(bars, fmt=fmt, padding=4)
        ax.invert_yaxis()
        ax.set_title(title, loc="left")
        ax.margins(x=0.12)
        ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.show()
