from prompts import build_messages

def make_prompt(tokenizer, text, examples=()):
    # Llama's chat template writes a date in the prompt. We fix the date so that
    # the prompt is the same every day, in training, testing and in the app.
    return tokenizer.apply_chat_template(
        build_messages(text, examples), tokenize=False,
        add_generation_prompt=True, date_string="26 Jul 2024")
