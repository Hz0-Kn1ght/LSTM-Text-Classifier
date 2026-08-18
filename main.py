import pandas as pd
import torch.cuda
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

from tokenizer import Tokenizer
from dataset import TextDataset
from model import TextClassifier
from train import train
from evaluate import evaluate
from predict import predict

df = pd.read_csv("data/intents.csv")

label2id = {
    "game": 0,
    "study": 1,
    "food": 2,
    "chat": 3,
    "emotion": 4
}
df["label"] = df["label"].map(label2id)

train_df, test_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["label"]
)

train_texts = train_df["text"].tolist()
train_labels = train_df["label"].tolist()

test_texts = test_df["text"].tolist()
test_labels = test_df["label"].tolist()

tokenizer = Tokenizer(test_texts)

train_dataset = TextDataset(
    train_texts,
    train_labels,
    tokenizer
)

test_dataset = TextDataset(
    test_texts,
    test_labels,
    tokenizer
)


train_loader = DataLoader(
    train_dataset,
    batch_size=4,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=4,
    shuffle=False
)

model = TextClassifier(
    vocab_size=len(tokenizer.vocab),
    embedding_dim=8,
    hidden_dim=16,
    num_class=5
)

device = "cuda" if torch.cuda.is_available() else "cpu"
train(train_loader, model, device, 20)
acc = evaluate(test_loader, model, device)
print(f"accuracy: {acc}")

id2label = {
    0: "game",
    1: "study",
    2: "food",
    3: "chat",
    4: "emotion"
}

print("\n开始文本分类，输入 exit 退出")

while True:

    text = input("你：")

    if text.lower() == "exit":
        print("程序结束")
        break

    result = predict(
        text,
        model,
        tokenizer,
        device,
        id2label
    )

    print("预测意图：", result)