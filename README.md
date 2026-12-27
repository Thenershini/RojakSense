# RojakSense: Sentiment Analysis of Malay-English Social Media Comments

KD04403 Natural Language Processing, Group Project, Semester 1 2026/2027

RojakSense is a web app that labels a Malay, English or mixed comment as **positive**, **neutral** or **negative**. It shows the answers of two fine-tuned language models side by side: Qwen3-8B and Llama 3.1 8B.

![A comment and the answers from both models](docs/screenshots/one_comment.png)

## How it works

![System architecture](docs/architecture.png)

## More screenshots

**Many comments:** check up to 50 comments at once.

![Many comments tab](docs/screenshots/many_comments.png)

**Test results:** the scores of all seven setups.

![Test results tab](docs/screenshots/test_results.png)

## Results

Scores on the same 983 test comments:

| Setup | Accuracy | Macro-F1 |
| --- | --- | --- |
| TF-IDF + Logistic Regression (baseline) | 0.673 | 0.669 |
| Qwen zero-shot | 0.577 | 0.539 |
| Qwen few-shot | 0.604 | 0.591 |
| **Qwen QLoRA** | **0.737** | **0.730** |
| Llama zero-shot | 0.583 | 0.574 |
| Llama few-shot | 0.628 | 0.619 |
| Llama QLoRA | 0.725 | 0.720 |

Speed for one comment at a time, on a Tesla T4:

| Setup | Mean time (ms) | Peak GPU memory (GB) |
| --- | --- | --- |
| TF-IDF baseline | 1.92 | none (CPU) |
| Qwen zero-shot | 316.09 | 6.25 |
| Qwen few-shot | 550.88 | 6.31 |
| Qwen QLoRA | 456.25 | 6.42 |
| Llama zero-shot | 349.97 | 5.89 |
| Llama few-shot | 593.11 | 5.94 |
| Llama QLoRA | 458.8 | 6.06 |

There is no clear difference between the two fine-tuned models (McNemar's test, p = 0.36). All tables and charts are in `results/`.

## Run the app in Google Colab

You need a Google account and a Hugging Face account.

1. Accept Meta's licence for [Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) and wait for approval.
2. Make a Hugging Face token (type: Read). In Colab, click the key icon, save it as `HF_TOKEN` and turn on Notebook access.
3. Download the two fine-tuned adapters: [qwen_adapter.zip](https://drive.google.com/file/d/1ld3QctI_BsJVMDEiKeRGYVUS1GlHaE80/view?usp=sharing) and [llama_adapter.zip](https://drive.google.com/file/d/1EE7uWu3CIAX6LGLMWSesJhvDTrTV7Ly8/view?usp=sharing). Ask a group member if you don't have access.
4. Zip this project folder as `KD04403_Project.zip`. The folder inside the zip must be called `malay-english-sentiment`.
5. Put the three zip files in a Google Drive folder called `KD04403_App`.
6. Open `notebooks/6_App.ipynb` in Colab, choose a **T4 GPU**, and run the cells from top to bottom.

The first run downloads both models, so it takes several minutes. The public link stops working when the notebook stops.

## Run the app on your own computer

This needs an NVIDIA GPU with about 15 GB of memory. With less memory, the app may load only one model.

```bash
pip install -r requirements.txt
hf auth login                       # paste your Hugging Face token
# unzip both adapter files into a folder called adapters/
python app/app.py --adapters adapters
```

## Repeat the experiments

| Notebook | What it does | GPU |
| --- | --- | --- |
| `1_Data_and_Baseline` | Cleans and splits the data, trains the baseline | No |
| `2_Qwen` | Zero-shot, few-shot and QLoRA with Qwen | Yes |
| `3_Llama` | Zero-shot, few-shot and QLoRA with Llama | Yes |
| `4_Compare_Results` | Makes the tables and charts for Section 6 | No |
| `5_Speed_and_Memory` | Times all setups, one comment at a time | Yes |
| `6_App` | Opens the app | Yes |

## Folders

```
app/        the Gradio app
src/        cleaning, prompts, model loading, scoring and speed test
data/       train, validation and test files
notebooks/  one notebook per step
results/    scores, predictions, tables and charts
docs/       architecture diagram and screenshots
```

## Dataset

[Annotated English-Malay social media comments](https://doi.org/10.5281/zenodo.11642494), licensed under CC BY 4.0. We removed comments without an agreed label, cleaned the text and removed duplicates, which left 9,823 comments. They are split into 7,858 for training, 982 for validation and 983 for testing.

> Md Suhaimin, M. S., Ahmad Hijazi, M. H., & Moung, E. G. (2024). Annotated dataset for sentiment analysis and sarcasm detection: Bilingual code-mixed English-Malay social media data in the public security domain. *Data in Brief, 55*, 110663. https://doi.org/10.1016/j.dib.2024.110663

## Limits

- The comments are about public security in Malaysia, such as floods and protests. The models may do worse on other topics.
- The models often make mistakes on sarcasm, slang and short forms.
- Some comments in the dataset are offensive or political. They do not show our views.

## Models and licences

Built with Llama. Llama 3.1 is licensed under the [Llama 3.1 Community License](https://www.llama.com/llama3_1/license/). Qwen3-8B is licensed under Apache 2.0.

## AI tools

Claude helped to write the app, the speed test and this README. The full declaration, with the prompts used, is in Section 7 of our report.

## Group members

| Name | Part |
| --- | --- |
| Izzati Zahirah binti Mohd Zamri | Data and baseline |
| Nur Amirah Aleya binti Mohamad Azlan | Qwen |
| Nur Delia Emysha binti Ahmad Khushairi | Llama and comparison |
| Thenershini A/P Sevaji | App and performance |
