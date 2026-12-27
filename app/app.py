"""RojakSense: a web app that classifies the sentiment of Malay-English comments.

Run it with:  python app/app.py --adapters adapters --share
The colours and layout are in app/style.css.
"""
import argparse
import html
import sys
import tempfile
from pathlib import Path

import gradio as gr
import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
from cleaning import clean_text

MAX_CHARACTERS = 1000      # for one comment
MAX_COMMENTS = 50          # in the "Many comments" tab
LABELS = ["positive", "neutral", "negative"]

# All of these come from the test set, so no model was trained on them.
EXAMPLES = [
    "Moga kuat dan tabah serta di permudahkan segala urusan buat mangsa² banjir...",
    "Tumpang tanya, Kajang ada hujan ke sekarang",
    "time kemarau kene beserah je selama 10 tahun?",
    "Thank you for helping those who are suffering.. may god protect everyone Be safe",
    "Stay safe those yang terkena flash flood dekat KL 😭 worst after long time duhh this time..",
    "tapi mmg empangan musang king yg pecah bang saya tau la rumah saya kt situ.",
]

MOUTHS = {
    "positive": "M14 28 Q24 39 34 28",
    "neutral": "M15 31 H33",
    "negative": "M14 35 Q24 24 34 35",
    "invalid": "M15 32 Q19 27 24 32 T33 32",
}


# ---------- Small pieces of the page ----------

def has_words(text):
    return any(c.isalnum() for c in clean_text(text).replace("@user", ""))


def message(text):
    return f"<p class='rs-message' role='status'>{html.escape(text)}</p>"


def face(label):
    return ("<svg class='rs-face' viewBox='0 0 48 48' aria-hidden='true'>"
            "<circle cx='24' cy='24' r='21'/><path d='M17 17 V21 M31 17 V21'/>"
            f"<path d='{MOUTHS[label]}'/></svg>")


def reply(name, label, seconds):
    """One model's answer, drawn as a reply to the comment."""
    shown = "No clear answer" if label == "invalid" else label.capitalize()
    return (f"<div class='rs-reply rs-{label}'><div>"
            f"<p class='rs-name'>{html.escape(name)} says</p>"
            f"<p class='rs-verdict'>{shown}</p>"
            f"<p class='rs-time'>in {seconds:.2f} seconds</p></div>{face(label)}</div>")


def waiting(names):
    """What the page shows before the first comment."""
    boxes = "".join(f"<div class='rs-reply rs-empty'><p>{html.escape(n)}’s answer will appear here</p></div>"
                    for n in names)
    return f"<div class='rs-replies'>{boxes}</div>"


def share_bar(name, labels):
    """One bar split into positive, neutral and negative."""
    share = labels.value_counts(normalize=True)
    parts = "".join(f"<span class='rs-{label}' style='width:{share[label]:.4%}'></span>"
                    for label in LABELS if share.get(label, 0) > 0)
    words = ", ".join(f"{share.get(label, 0):.0%} {label}" for label in LABELS)
    return (f"<div class='rs-share'><p><b>{html.escape(name)}</b> {words}</p>"
            f"<div class='rs-bar' aria-hidden='true'>{parts}</div></div>")


def comment_table(table, names):
    head = "".join(f"<th>{html.escape(n)}</th>" for n in names)
    rows = ""
    for _, row in table.iterrows():
        tags = "".join(f"<td><span class='rs-tag rs-{row[n]}'>{row[n]}</span></td>" for n in names)
        rows += f"<tr><td>{html.escape(row['Comment'])}</td>{tags}</tr>"
    return f"<div class='rs-scroll'><table class='rs-table'><tr><th>Comment</th>{head}</tr>{rows}</table></div>"


def results_page(path):
    """The scores from Section 6, best setup first."""
    table = pd.read_csv(path).sort_values("Macro-F1", ascending=False)
    rows = ""
    for _, r in table.iterrows():
        kind = r["Model"].split()[0].lower()      # qwen, llama or tf-idf
        rows += (f"<tr><td>{html.escape(r['Model'])}</td>"
                 f"<td class='rs-wide'><div class='rs-score rs-{kind}' style='width:{r['Macro-F1']:.1%}'></div></td>"
                 f"<td class='rs-number'>{r['Macro-F1']:.3f}</td><td class='rs-number'>{r['Accuracy']:.3f}</td></tr>")
    return ("<div class='rs-results'><h2>How well each setup did</h2>"
            "<p>All setups were tested on the same 983 comments. Macro-F1 gives positive, neutral and negative "
            "equal weight. A perfect score is 1.</p>"
            "<div class='rs-scroll'><table class='rs-table'><tr><th>Setup</th><th class='rs-wide'></th>"
            f"<th class='rs-number'>Macro-F1</th><th class='rs-number'>Accuracy</th></tr>{rows}</table></div></div>")


# ---------- What happens when a button is pressed ----------

def analyse_one(models, text):
    text = (text or "").strip()
    if not text:
        return message("Type a comment first, or pick one of the examples.")
    if len(text) > MAX_CHARACTERS:
        return message(f"This comment has {len(text)} characters. Shorten it to {MAX_CHARACTERS} or fewer.")
    if not has_words(text):
        return message("This comment has only links, usernames or symbols. Add some words.")

    results = {name: model.predict(text) for name, model in models.items()}
    page = "".join(reply(name, label, seconds) for name, (label, seconds) in results.items())
    page = f"<div class='rs-replies'>{page}</div>"
    if len(results) > 1:
        same = len({label for label, _ in results.values()}) == 1
        page += message("Both models agree." if same
                        else "The models disagree. Read the comment yourself before you decide.")
    return page


def analyse_many(models, text):
    hidden = gr.update(visible=False)
    comments = [line.strip() for line in (text or "").splitlines()]
    comments = [c for c in comments if has_words(c)]
    if not comments:
        return message("Paste at least one comment, with each comment on its own line."), hidden
    if len(comments) > MAX_COMMENTS:
        return message(f"You pasted {len(comments)} comments. Remove some to get to {MAX_COMMENTS} or fewer."), hidden
    if any(len(c) > MAX_CHARACTERS for c in comments):
        return message(f"One comment is too long. Keep each one to {MAX_CHARACTERS} characters or fewer."), hidden

    names = list(models)
    table = pd.DataFrame({"Comment": comments})
    for name, model in models.items():
        table[name] = model.predict_many(comments)

    page = "".join(share_bar(name, table[name]) for name in names)
    if len(names) > 1:
        same = int((table[names].nunique(axis=1) == 1).sum())
        page += message(f"The models agree on {same} of {len(table)} comments.")
    page += comment_table(table, names)

    path = Path(tempfile.mkdtemp()) / "sentiment_results.csv"
    table.to_csv(path, index=False, encoding="utf-8-sig")
    return page, gr.update(value=str(path), visible=True)


# ---------- The page ----------

def build_app(models):
    """models is a dictionary such as {"Qwen": model, "Llama": model}."""
    with gr.Blocks(title="RojakSense") as app:
        gr.HTML("<header class='rs-header'><h1>RojakSense</h1>"
                "<p>Is a comment positive, neutral or negative? Paste it in Malay, English or a mix of both, "
                "and two AI models will tell you what they think.</p></header>", elem_classes="rs-band")

        with gr.Tabs(elem_classes="rs-tabs"):
            with gr.Tab("One comment"):
                with gr.Column(elem_classes=["rs-band", "rs-ask"]):
                    with gr.Column(elem_classes="rs-bubble"):
                        box = gr.Textbox(label="Your comment", lines=3, max_lines=8, container=False,
                                         placeholder="Terima kasih abang bomba, you are the best!")
                        button = gr.Button("Analyse comment", elem_classes="rs-button")
                output = gr.HTML(waiting(models))
                gr.Examples(EXAMPLES, inputs=box, label="Try one of these")
                # concurrency_id: only one request uses the GPU at a time
                gr.on([button.click, box.submit], lambda t: analyse_one(models, t), box, output,
                      concurrency_id="gpu", concurrency_limit=1)

            with gr.Tab("Many comments"):
                with gr.Column(elem_classes=["rs-band", "rs-ask"]):
                    with gr.Column(elem_classes="rs-bubble"):
                        many = gr.Textbox(label="Your comments", lines=7, max_lines=14, container=False,
                                          placeholder=f"Paste up to {MAX_COMMENTS} comments, one on each line")
                        many_button = gr.Button("Analyse all comments", elem_classes="rs-button")
                many_output = gr.HTML(message("The share of positive, neutral and negative comments will appear here."))
                download = gr.DownloadButton("Download results (CSV)", visible=False, elem_classes="rs-download")
                many_button.click(lambda t: analyse_many(models, t), many, [many_output, download],
                                  concurrency_id="gpu", concurrency_limit=1)

            scores = PROJECT / "results" / "section6" / "table1_main_results.csv"
            if scores.exists():
                with gr.Tab("Test results"):
                    gr.HTML(results_page(scores))

        gr.HTML("<footer class='rs-footer'><p>The models learned from comments about public security in Malaysia, "
                "such as floods and protests. They can be wrong, mostly on sarcasm and slang, so do not use them "
                "to judge a person.</p><p>Built with Llama. Also uses Qwen3.</p></footer>")
    return app


def open_app(models, **options):
    """Build the page, add the design and open it."""
    app = build_app(models)
    app.launch(
        css_paths=Path(__file__).with_name("style.css"),
        head=("<link rel='preconnect' href='https://fonts.gstatic.com' crossorigin>"
              "<link rel='stylesheet' href='https://fonts.googleapis.com/css2?"
              "family=Bricolage+Grotesque:opsz,wght@12..96,500..800&family=Figtree:wght@400..700&display=swap'>"),
        js="() => document.body.classList.remove('dark')",      # the design is made for light mode
        theme=gr.themes.Base(), footer_links=[], **options)
    return app


def load_models(adapters_folder):
    """Load both fine-tuned models once. If the GPU is too small for two, keep the first one."""
    import torch
    from models import MODELS, SentimentModel
    assert torch.cuda.is_available(), "No GPU. Go to Runtime > Change runtime type > T4 GPU"
    models = {}
    for name in MODELS:
        try:
            models[name] = SentimentModel(name, adapters_folder).add_adapter()
        except torch.cuda.OutOfMemoryError:
            if not models:
                raise
            torch.cuda.empty_cache()
            print(f"Not enough GPU memory for {name}. The app will run without it.")
            break
        print(name, "is ready. GPU memory used (GB):", round(torch.cuda.memory_allocated() / 1e9, 2))
    return models


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapters", default=str(PROJECT / "adapters"))
    parser.add_argument("--share", action="store_true", help="make a temporary public link")
    options = parser.parse_args()
    open_app(load_models(options.adapters), share=options.share)
