import os
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForSeq2SeqLM, 
    Seq2SeqTrainingArguments, 
    Seq2SeqTrainer, 
    DataCollatorForSeq2Seq
)

# --- 1. CONFIGURATION ---
MODEL_CHECKPOINT = "Salesforce/codet5-large" # 770M Params (The sweet spot)
OUTPUT_DIR = "./codet5_large_nl2bash"
LOCAL_REPO_DIR = "nl2bash"
DATA_DIR = os.path.join(LOCAL_REPO_DIR, "data", "bash")

# Verify GPU
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")
if device == "cuda":
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

# --- 2. LOAD DATA ---
def load_and_split_data():
    print(f"Scanning {DATA_DIR}...")
    nl_path = os.path.join(DATA_DIR, "all.nl")
    cm_path = os.path.join(DATA_DIR, "all.cm")
    
    if not os.path.exists(nl_path):
        raise FileNotFoundError(f"Missing {nl_path}. Ensure you ran 'git clone' first.")

    # Read files
    with open(nl_path, 'r', encoding='utf-8') as f: 
        nl_lines = [l.strip() for l in f.readlines()]
    with open(cm_path, 'r', encoding='utf-8') as f: 
        cm_lines = [l.strip() for l in f.readlines()]

    data_pairs = [{"nl": n, "cmd": c} for n, c in zip(nl_lines, cm_lines) if n.strip() and c.strip()]
    
    return Dataset.from_list(data_pairs).train_test_split(test_size=0.1, seed=42)

try:
    dataset = load_and_split_data()
    print(f"Data Ready! Train: {len(dataset['train'])}")
except Exception as e:
    print(f"Data Loading Error: {e}")
    exit()

# --- 3. PREPARE TOKENIZER ---
tokenizer = AutoTokenizer.from_pretrained(MODEL_CHECKPOINT)

def preprocess_function(examples):
    # Prefix helps the model understand the intent
    inputs = ["Translate English to Bash: " + doc for doc in examples["nl"]]
    
    # Max length 128 is plenty for one-liners
    model_inputs = tokenizer(inputs, max_length=128, truncation=True)

    # Tokenize targets
    labels = tokenizer(examples["cmd"], max_length=128, truncation=True)
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

print("Tokenizing dataset...")
tokenized_datasets = dataset.map(preprocess_function, batched=True)

# --- 4. LOAD MODEL ---
print("Loading CodeT5-Large...")
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_CHECKPOINT)

# --- 5. TRAINING ARGUMENTS ---
training_args = Seq2SeqTrainingArguments(
    output_dir=OUTPUT_DIR,
    
    # Optimized for 20GB VRAM & 770M Model
    per_device_train_batch_size=4,    # Smaller batch size for larger model
    gradient_accumulation_steps=4,    # Accumulate to simulate batch size 16
    
    num_train_epochs=3,
    learning_rate=3e-5,               # Slightly lower LR for stability
    fp16=True,                        # Critical for speed/memory
    logging_steps=50,
    save_strategy="epoch",
    predict_with_generate=True,
    report_to="none"
)

# --- 6. START TRAINING ---
data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["test"],
    tokenizer=tokenizer,
    data_collator=data_collator,
)

print("Starting training on RTX 4000 Ada...")
trainer.train()

# --- 7. SAVE ---
print("Saving model...")
trainer.save_model("./final_codet5_large")
tokenizer.save_pretrained("./final_codet5_large")
print("Done! Saved to ./final_codet5_large")