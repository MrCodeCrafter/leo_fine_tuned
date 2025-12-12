import os
import json
import subprocess
import glob
import sys
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForSeq2SeqLM, 
    Seq2SeqTrainingArguments, 
    Seq2SeqTrainer, 
    DataCollatorForSeq2Seq
)

# ==========================================
# 1. CONFIGURATION
# ==========================================
MODEL_CHECKPOINT = "Salesforce/codet5-large"
OUTPUT_DIR = "./final_universal_model"
CACHE_FILE = "universal_cache_v3.json"

# Hardware Check
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🚀 Initializing on device: {device}")

# ==========================================
# 2. DATA LOADERS
# ==========================================

def terminate(msg):
    print(f"\n❌ {msg}")
    sys.exit(1)

def fetch_nl2bash():
    print("\n[1/3] Processing NL2Bash (System Admin)...")
    if not os.path.exists("nl2bash_repo"):
        subprocess.run(["git", "clone", "https://github.com/TellinaTool/nl2bash.git", "nl2bash_repo"], 
                       check=True, stdout=subprocess.DEVNULL)
    
    try:
        with open("nl2bash_repo/data/bash/all.nl", 'r', encoding='utf-8') as f: nl = f.readlines()
        with open("nl2bash_repo/data/bash/all.cm", 'r', encoding='utf-8') as f: cm = f.readlines()
        data = [{"nl": n.strip(), "cmd": c.strip()} for n, c in zip(nl, cm) if n.strip() and c.strip()]
        print(f"   ✅ Loaded {len(data)} pairs.")
        return data
    except Exception as e:
        terminate(f"NL2Bash Failed: {e}")

def fetch_tldr():
    print("\n[2/3] Processing TLDR (Modern Tools)...")
    if not os.path.exists("tldr_repo"):
        subprocess.run(["git", "clone", "https://github.com/tldr-pages/tldr.git", "tldr_repo"], 
                       check=True, stdout=subprocess.DEVNULL)
    
    data = []
    files = glob.glob("tldr_repo/pages/common/*.md") + glob.glob("tldr_repo/pages/linux/*.md")
    for fpath in files:
        try:
            with open(fpath, 'r', encoding='utf-8') as f: lines = f.readlines()
            desc = None
            for line in lines:
                line = line.strip()
                if line.startswith(">"): desc = line[2:].rstrip(".")
                elif line.startswith("`") and line.endswith("`"):
                    if desc:
                        cmd = line.strip("`").replace("{{", "").replace("}}", "")
                        data.append({"nl": desc, "cmd": cmd})
                        desc = None
        except: continue
    print(f"   ✅ Loaded {len(data)} pairs.")
    return data

def fetch_nlc2cmd_via_git():
    print("\n[3/3] Processing TRamesh2/NL2CMD (via Git Clone)...")
    
    # 1. Clone
    if not os.path.exists("nlc2cmd_hf_repo"):
        print("   - Cloning from Hugging Face...")
        try:
            subprocess.run(["git", "clone", "https://huggingface.co/datasets/TRamesh2/NL2CMD", "nlc2cmd_hf_repo"], 
                           check=True, stdout=subprocess.DEVNULL)
        except Exception as e:
            print(f"   ⚠️ Git clone failed: {e}")
            return []

    # 2. Find Parquet
    parquet_files = glob.glob("nlc2cmd_hf_repo/**/*.parquet", recursive=True)
    if not parquet_files:
        print("   ⚠️ No .parquet files found.")
        return []

    # 3. Load & Auto-Detect Columns (UPDATED FOR YOUR SCREENSHOT)
    try:
        ds = Dataset.from_parquet(parquet_files)
        cols = ds.column_names
        print(f"   🔎 Detected Columns: {cols}")
        
        # --- FIXED MAPPING LOGIC BASED ON YOUR SCREENSHOT ---
        # We now prioritize 'instruction' and 'response'
        nl_key = next((c for c in cols if c.lower() in ['instruction', 'invocation', 'description', 'nl']), None)
        cmd_key = next((c for c in cols if c.lower() in ['response', 'cmd', 'command', 'target']), None)

        if not nl_key or not cmd_key:
             print("   ⚠️ Could not match column names. Falling back to index 0 and 1.")
             nl_key = cols[0]
             cmd_key = cols[1]

        print(f"   ✅ Mapping found: '{nl_key}' -> '{cmd_key}'")
        
        data = []
        for row in ds:
            if row[nl_key] and row[cmd_key]:
                data.append({"nl": row[nl_key], "cmd": row[cmd_key]})
                
        print(f"   ✅ Loaded {len(data)} pairs from NLC2CMD.")
        return data
    except Exception as e:
        print(f"   ⚠️ Error reading parquet files: {e}")
        return []

# ==========================================
# 3. BUILD & TRAIN
# ==========================================

def prepare_dataset():
    if os.path.exists(CACHE_FILE):
        os.remove(CACHE_FILE) # Force fresh build

    print("\n📦 Building Master Dataset...")
    full_data = []
    full_data.extend(fetch_nl2bash())
    full_data.extend(fetch_tldr())
    full_data.extend(fetch_nlc2cmd_via_git())
    
    count = len(full_data)
    print(f"\n✨ TOTAL DATASET SIZE: {count} pairs")
    
    if count < 1000:
        terminate("Dataset too small. Something failed.")

    return Dataset.from_list(full_data).shuffle(seed=42).train_test_split(test_size=0.1)

dataset = prepare_dataset()

print("\n⚙️ Loading CodeT5-Large...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_CHECKPOINT)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_CHECKPOINT)

def preprocess_function(examples):
    inputs = ["Translate English to Bash: " + doc for doc in examples["nl"]]
    model_inputs = tokenizer(inputs, max_length=128, truncation=True)
    labels = tokenizer(examples["cmd"], max_length=128, truncation=True)
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

print("   Tokenizing...")
tokenized_datasets = dataset.map(preprocess_function, batched=True, num_proc=4)

training_args = Seq2SeqTrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    num_train_epochs=3,
    learning_rate=3e-5,
    fp16=True,
    logging_steps=100,
    save_strategy="epoch",
    save_total_limit=1,
    predict_with_generate=True,
    report_to="none"
)

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["test"],
    tokenizer=tokenizer,
    data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model),
)

print("\n🚀 STARTING TRAINING...")
trainer.train()

print(f"\n💾 Saving model to {OUTPUT_DIR}...")
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print("\n✅ DONE!")