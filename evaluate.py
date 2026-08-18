import torch

def evaluate(test_loader, model, device):

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for x, y in test_loader:

            x = x.to(device)
            y = y.to(device)

            outputs = model(x)
            predictions = outputs.argmax(dim=1)

            total += y.size(0)
            correct += (predictions == y).sum().item()

        accuracy = correct / total
        return accuracy