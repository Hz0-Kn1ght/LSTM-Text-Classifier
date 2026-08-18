import torch

def predict(text, model, tokenizer, device, id2label):

    model.eval()

    encoded_text = tokenizer.encode(text)
    encoded_text = torch.tensor(encoded_text)
    encoded_text = encoded_text.unsqueeze(0)
    encoded_text = encoded_text.to(device)

    with torch.no_grad():
        outputs = model(encoded_text)

    predict_id = outputs.argmax(dim=1).item()

    label = id2label[predict_id]

    return label