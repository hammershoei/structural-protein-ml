import torch.nn as nn
from transformers import EsmModel
import torch

class ProteinMeltingPredictor(nn.Module):
    def __init__(self):
        super().__init__()

        self.esm = EsmModel.from_pretrained("facebook/esm2_t6_8M_UR50D")
        
        # Freeze the base ESM-2 layers so we don't destroy its pre-trained weights
        for param in self.esm.parameters():
            param.requires_grad = False
            
        self.regression_head = nn.Linear(320, 1)

    def forward(self, input_ids, attention_mask):
        # Pass inputs through ESM-2 
        # out is last_hidden_state and pooler_output we want last_hidden_state to mean pool for regression
        outputs = self.esm(input_ids=input_ids, attention_mask=attention_mask)
        
        hidden = outputs.last_hidden_state
        
        mask_expanded = attention_mask.unsqueeze(-1)
        
        sum_embeddings = torch.sum(hidden * mask_expanded, axis=1)
        sum_mask = torch.clamp(mask_expanded.sum(axis=1), min=1e-9)
        
        
        mean_pooled_embedding = sum_embeddings / sum_mask
        
        predictions = self.regression_head(mean_pooled_embedding)
        return predictions