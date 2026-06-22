from model import ProteinMeltingPredictor
from dataset import SequenceDataset
import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from transformers import AutoTokenizer

BATCH_SIZE = 16
EPOCHS = 3
PRINT_EVERY_N_SEQUENCES = 100
device = 'mps'

tokenizer = AutoTokenizer.from_pretrained("facebook/esm2_t6_8M_UR50D")

mixed_split= pd.read_csv("../data/mixed_split.csv")
sequence_len = mixed_split['sequence'].apply(len)
#length_mask = sequence_len < 1028
#mixed_split = mixed_split[length_mask]

train_df = mixed_split[(mixed_split['split']=='train' )& (mixed_split['validation']==False)]
val_df = mixed_split[mixed_split['validation']==True]

train_dataset = SequenceDataset(train_df, tokenizer, max_length=512)
val_dataset = SequenceDataset(val_df, tokenizer, max_length=512)


train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)


model = ProteinMeltingPredictor().to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3)
loss_fn = torch.nn.MSELoss()

for epoch in range(EPOCHS):
    model.train()
    total_train_loss = 0
    running_seq_loss = 0.0
    sequences_counted = 0
    
    print(f"\n--- Epoch {epoch+1} ---")
    
    for i, batch in enumerate(train_loader):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['label'].to(device)
        
        optimizer.zero_grad()
        
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.squeeze(-1)
        
        loss = loss_fn(logits, labels)
        loss.backward()
        optimizer.step()
        
        # Track statistics
        loss_val = loss.item()
        total_train_loss += loss_val
        running_seq_loss += loss_val
        
        current_sequences = (i + 1) * BATCH_SIZE
        

        if current_sequences % PRINT_EVERY_N_SEQUENCES == 0:
            batches_in_interval = PRINT_EVERY_N_SEQUENCES / BATCH_SIZE
            avg_interval_loss = running_seq_loss / batches_in_interval
            print(f"  Sequences processed: {current_sequences} | Interval Loss: {avg_interval_loss:.4f}")
            
            running_seq_loss = 0.0

    avg_train_loss = total_train_loss / len(train_loader)
    
    model.eval()
    total_val_loss = 0
    
    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)
            
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.squeeze(-1)
            
            loss = loss_fn(logits, labels)
            total_val_loss += loss.item()
            
    avg_val_loss = total_val_loss / len(val_loader)
    
    print(f"End of Epoch {epoch+1} Summary | Avg Train Loss: {avg_train_loss:.4f} | Avg Val Loss: {avg_val_loss:.4f}")
    
torch.save(model.state_dict(), '../models/esm2_melting_model.pt')