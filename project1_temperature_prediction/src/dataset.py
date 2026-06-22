import torch
from torch.utils.data import Dataset, DataLoader

class SequenceDataset(Dataset):
    def __init__(self, df, tokenizer, max_length=1024):

        self.sequences = df['sequence'].tolist()
        self.labels = torch.tensor(df['label'].values, dtype=torch.float32)

        self.tokenizer = tokenizer
        self.max_length = max_length
        
    def __len__(self):
        return len(self.labels)
        
    def __getitem__(self, idx):
        seq = self.sequences[idx]
        label = self.labels[idx]
        
        inputs = self.tokenizer(seq, padding="max_length", truncation=True, max_length=self.max_length
        )
        

        return {
            'input_ids': torch.tensor(inputs['input_ids'], dtype=torch.long),
            'attention_mask': torch.tensor(inputs['attention_mask'], dtype=torch.long),
            'label': label
        }
