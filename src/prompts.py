SYSTEM = """You classify the sentiment of Malaysian social media comments. The comments may be in Malay, English or a mix of both, with slang and short forms.

negative = complaint, criticism, anger, fear, sadness or mocking
neutral = question, fact or statement with no clear feeling
positive = support, praise, thanks, hope, prayer or happiness

Reply with one word only: negative, neutral or positive."""

# id of each example in train.csv
EXAMPLE_IDS = [33560, 29394, 35704,    # negative (en), neutral (cm), positive (my)
               34857, 31169, 30339,    # negative (my), neutral (en), positive (cm)
               33316, 39488, 33645]    # negative (cm), neutral (my), positive (en)

def get_examples(train):
    rows = train.set_index("id").loc[EXAMPLE_IDS]
    return list(zip(rows["text"], rows["label"]))

def build_messages(text, examples=()):
    """Zero-shot if examples is empty, few-shot if not."""
    messages = [{"role": "system", "content": SYSTEM}]
    for example_text, example_label in examples:
        messages.append({"role": "user", "content": "Comment: " + example_text})
        messages.append({"role": "assistant", "content": example_label})
    messages.append({"role": "user", "content": "Comment: " + str(text)})
    return messages
