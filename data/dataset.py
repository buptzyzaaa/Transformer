import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from transformers import BertTokenizer
from config import Config

class AGNewsDataset(Dataset):
    def __init__(self, split="train"):
        self.dataset = load_dataset("ag_news", split=split)
        self.tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
        self.max_length = Config.max_seq_length
        
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        item = self.dataset[idx]
        text = item["text"]
        label = item["label"]
        
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        input_ids = encoding["input_ids"].squeeze(0)
        attention_mask = encoding["attention_mask"].squeeze(0)
        
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "label": torch.tensor(label, dtype=torch.long)
        }

def get_dataloader(split="train", batch_size=None, shuffle=None):
    if batch_size is None:
        batch_size = Config.batch_size
    
    if shuffle is None:
        shuffle = (split == "train")
    
    dataset = AGNewsDataset(split=split)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=Config.num_workers
    )
    
    return dataloader