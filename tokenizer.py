class Tokenizer:
    def __init__(self, texts):

        max_len = 0
        vocab = {"<PAD>":0,"<UNK>":1}
        idx = 2
        for text in texts:

            if len(text) > max_len:
                max_len = len(text)

            for char in text:
                if char not in vocab:
                    vocab.update({char: idx})
                    idx+=1

        self.max_len = max_len
        self.vocab = vocab

    def encode(self, text):

        encoded_text = []
        for char in text:
            if char in self.vocab:
                encoded_text.append(self.vocab[char])
            else:
                encoded_text.append(self.vocab["<UNK>"])

        if len(encoded_text) > self.max_len:
            encoded_text = encoded_text[:self.max_len]

        while len(encoded_text) < self.max_len:
            encoded_text.append(self.vocab["<PAD>"])

        return encoded_text