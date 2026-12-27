"""Load Qwen and Llama in 4-bit and classify comments with them.

The loading settings and prompts are the same as in the Qwen and Llama notebooks.
"""
import gc
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from cleaning import clean_text
from llama_prompt import make_prompt as llama_make_prompt
from prompts import build_messages
from sentiment_eval import get_label


def qwen_make_prompt(tokenizer, text, examples=()):
    # enable_thinking=False makes Qwen answer directly, without a long reasoning text
    return tokenizer.apply_chat_template(
        build_messages(text, examples), tokenize=False,
        add_generation_prompt=True, enable_thinking=False)


MODELS = {
    "Qwen": {
        "base": "Qwen/Qwen3-8B",
        "adapter": "qwen_adapter",
        "make_prompt": qwen_make_prompt,
    },
    "Llama": {
        "base": "meta-llama/Llama-3.1-8B-Instruct",
        "adapter": "llama_adapter",
        "make_prompt": llama_make_prompt,
    },
}


class SentimentModel:
    """One language model. Call add_adapter() to switch on the fine-tuned version."""

    def __init__(self, name, adapters_folder):
        settings = MODELS[name]
        self.name = name
        self.make_prompt = settings["make_prompt"]
        self.adapter = Path(adapters_folder) / settings["adapter"]
        if not (self.adapter / "adapter_model.safetensors").exists():
            raise FileNotFoundError(f"{self.adapter} is missing. Unzip {settings['adapter']}.zip first.")

        self.tokenizer = AutoTokenizer.from_pretrained(self.adapter)
        self.tokenizer.padding_side = "left"

        use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)
        dtype = torch.bfloat16 if use_bf16 else torch.float16      # float16 on a T4
        config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            settings["base"], quantization_config=config, dtype=dtype, device_map={"": 0})
        self.model.eval()

    def add_adapter(self):
        self.model = PeftModel.from_pretrained(self.model, self.adapter)
        self.model.eval()
        return self

    def answer(self, texts, examples=()):
        """Return one raw answer per comment. The comments must already be cleaned."""
        prompts = [self.make_prompt(self.tokenizer, t, examples) for t in texts]
        batch = self.tokenizer(prompts, return_tensors="pt", padding=True,
                               add_special_tokens=False).to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**batch, max_new_tokens=8, do_sample=False,
                                      temperature=None, top_p=None, top_k=None,
                                      pad_token_id=self.tokenizer.pad_token_id)
        new_tokens = out[:, batch["input_ids"].shape[1]:]
        return [a.strip() for a in self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)]

    def predict(self, text, examples=()):
        """Clean and classify one comment. Returns the label and the seconds taken."""
        start = time.perf_counter()
        label = get_label(self.answer([clean_text(text)], examples)[0])
        return label, time.perf_counter() - start

    def predict_many(self, texts, batch_size=8):
        """Clean and classify a list of comments. Returns one label per comment."""
        texts = [clean_text(t) for t in texts]
        labels = []
        for i in range(0, len(texts), batch_size):
            labels += [get_label(a) for a in self.answer(texts[i:i + batch_size])]
        return labels

    def unload(self):
        """Free the GPU memory."""
        self.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
