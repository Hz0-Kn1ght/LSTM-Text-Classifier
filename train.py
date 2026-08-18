from torch import nn
import torch

def train(train_loader, model, device, epochs=10):

    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(epochs):

        model.train()
        total_loss = 0

        for x, y in train_loader:

            x = x.to(device)
            y = y.to(device)

            outputs = model(x)
            optimizer.zero_grad()
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        epoch_loss = total_loss / len(train_loader)
        print(f"epoch {epoch + 1}, loss={epoch_loss:.4f}")
