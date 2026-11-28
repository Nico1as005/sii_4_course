
import pickle
import re

import torch
import torch.nn as nn


MODEL_PATH = "model.pth"
TOKENIZER_PATH = "tokenizer.pkl"

TOP_K = 3
DEFAULT_GENERATED_LENGTH = 200

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


class TextGenerator(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim,
        lstm_units
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim
        )

        self.lstm = nn.LSTM(
            embedding_dim,
            lstm_units,
            batch_first=True
        )

        self.fc = nn.Linear(
            lstm_units,
            vocab_size
        )

    def forward(self, x):

        x = self.embedding(x)

        _, (hidden, _) = self.lstm(x)

        output = self.fc(hidden[-1])

        return output


with open(TOKENIZER_PATH, "rb") as file:
    tokenizer = pickle.load(file)

word_to_index = tokenizer["word_to_index"]
index_to_word = tokenizer["index_to_word"]

SEQUENCE_LENGTH = tokenizer["sequence_length"]

model = TextGenerator(
    tokenizer["vocab_size"],
    tokenizer["embedding_dim"],
    tokenizer["lstm_units"]
).to(DEVICE)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )
)

model.eval()


def generate_text(seed_text, generated_length=DEFAULT_GENERATED_LENGTH):

    if not seed_text.strip():
        raise ValueError(
            "Can not be empty"
        )

    if generated_length < 0:
        raise ValueError(
            "Can not be negative"
        )

    words = re.findall(
        r"\w+|[^\w\s]",
        seed_text,
        re.UNICODE
    )

    encoded = [
        word_to_index.get(
            word,
            word_to_index["<UNK>"]
        )
        for word in words
    ]

    generated_words = words.copy()

    for _ in range(generated_length):

        input_sequence = encoded[-SEQUENCE_LENGTH:]

        if len(input_sequence) < SEQUENCE_LENGTH:

            padding = (
                [word_to_index["<PAD>"]]
                * (SEQUENCE_LENGTH - len(input_sequence))
            )

            input_sequence = padding + input_sequence

        input_data = torch.tensor(
            [input_sequence],
            dtype=torch.long,
            device=DEVICE
        )

        with torch.no_grad():

            predictions = model(input_data)

            probabilities = torch.softmax(
                predictions[0],
                dim=0
            )

        top_k = min(
            TOP_K,
            len(probabilities)
        )

        top_probabilities, top_indices = torch.topk(
            probabilities,
            top_k
        )

        top_probabilities = (
            top_probabilities / top_probabilities.sum()
        )

        selected = torch.multinomial(
            top_probabilities,
            num_samples=1
        )

        next_index = top_indices[selected].item()

        next_word = index_to_word[next_index]

        encoded.append(next_index)
        generated_words.append(next_word)

    result = ""

    for word in generated_words:

        if re.fullmatch(r"[^\w\s]", word, re.UNICODE):

            result = result.rstrip() + word

        else:

            if result:
                result += " "

            result += word

    return result


seed = input("Enter text: ")

length_input = input(
    f"Number of words "
    f"(Default {DEFAULT_GENERATED_LENGTH}): "
)

generated_length = (
    int(length_input)
    if length_input.strip()
    else DEFAULT_GENERATED_LENGTH
)

result = generate_text(
    seed,
    generated_length
)

print("\nGenerated text:\n")
print(result)

print(
    f"\nWords generated: {generated_length}"
)
