
import pickle
import re

import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader


DATASET_PATH = "dataset.txt"
MODEL_PATH = "model.pth"
TOKENIZER_PATH = "tokenizer.pkl"

SEQUENCE_LENGTH = 20
EMBEDDING_DIM = 128
LSTM_UNITS = 256
BATCH_SIZE = 64
EPOCHS = 30
LEARNING_RATE = 0.001

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


class TextDataset(Dataset):

    def __init__(self, sequences):
        self.X = torch.tensor(
            sequences[:, :-1],
            dtype=torch.long
        )

        self.y = torch.tensor(
            sequences[:, -1],
            dtype=torch.long
        )

    def __len__(self):
        return len(self.X)

    def __getitem__(self, index):
        return self.X[index], self.y[index]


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


with open(DATASET_PATH, "r", encoding="utf-8") as file:
    text = file.read()

words = re.findall(r"\w+|[^\w\s]", text, re.UNICODE)

print(f"Symbols loaded: {len(words)}")

vocabulary = sorted(set(words))

vocabulary = ["<PAD>", "<UNK>"] + vocabulary

word_to_index = {
    word: index
    for index, word in enumerate(vocabulary)
}

index_to_word = {
    index: word
    for word, index in word_to_index.items()
}

vocab_size = len(vocabulary)

print(f"Vocabulary size: {vocab_size}")

encoded_text = [
    word_to_index[word]
    for word in words
]

sequences = [
    encoded_text[i:i + SEQUENCE_LENGTH + 1]
    for i in range(
        len(encoded_text) - SEQUENCE_LENGTH
    )
]

sequences = torch.tensor(
    sequences,
    dtype=torch.long
)

dataset = TextDataset(sequences)

dataloader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

model = TextGenerator(
    vocab_size,
    EMBEDDING_DIM,
    LSTM_UNITS
).to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

best_loss = float("inf")
patience = 5
counter = 0

model.train()

for epoch in range(EPOCHS):

    total_loss = 0

    for X, y in dataloader:

        X = X.to(DEVICE)
        y = y.to(DEVICE)

        optimizer.zero_grad()

        predictions = model(X)

        loss = criterion(
            predictions,
            y
        )

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(dataloader)

    print(
        f"Epoch {epoch + 1}/{EPOCHS} "
        f"- Loss: {average_loss:.4f}"
    )

    if average_loss < best_loss:

        best_loss = average_loss
        counter = 0

        torch.save(
            model.state_dict(),
            MODEL_PATH
        )

    else:

        counter += 1

    if counter >= patience:
        print("Early stopping")
        break

with open(TOKENIZER_PATH, "wb") as file:

    pickle.dump({
        "word_to_index": word_to_index,
        "index_to_word": index_to_word,
        "sequence_length": SEQUENCE_LENGTH,
        "vocab_size": vocab_size,
        "embedding_dim": EMBEDDING_DIM,
        "lstm_units": LSTM_UNITS
    }, file)

print("Done")
print(f"Model: {MODEL_PATH}")
print(f"Vocabulary: {TOKENIZER_PATH}")
