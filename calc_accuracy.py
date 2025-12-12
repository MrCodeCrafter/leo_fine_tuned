import json
import os
import torch
import numpy as np
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from tqdm import tqdm
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

# --- CONFIGURATION ---
MODEL_PATH = "./final_universal_model"
CACHE_FILE = "universal_cache_v3.json"  # Uses the cache file we just created
TEST_SAMPLE_SIZE = 1000  # Number of examples to test (Set to None for full test)

# Hardware
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🚀 Initializing on {device}...")

# 1. Load the UNSEEN Test Data
if not os.path.exists(CACHE_FILE):
    # Fallback to older cache names if v3 doesn't exist
    if os.path.exists("universal_dataset_cache.json"): CACHE_FILE = "universal_dataset_cache.json"
    elif os.path.exists("universal_git_cache.json"): CACHE_FILE = "universal_git_cache.json"
    else:
        print("❌ Dataset cache not found. Cannot reconstruct test set.")
        exit()

print(f"📂 Loading dataset cache: {CACHE_FILE}")
with open(CACHE_FILE, 'r', encoding='utf-8') as f:
    full_data = json.load(f)

# RECONSTRUCT SPLIT: We must use the exact same seed (42) to get the same 10% split
print("🔨 Reconstructing Test Split (Seed=42)...")
ds = Dataset.from_list(full_data).shuffle(seed=42).train_test_split(test_size=0.1)
test_data = ds["test"]

if TEST_SAMPLE_SIZE and TEST_SAMPLE_SIZE < len(test_data):
    print(f"⚠️ Subsampling {TEST_SAMPLE_SIZE} examples for speed...")
    test_data = test_data.select(range(TEST_SAMPLE_SIZE))

print(f"🧪 Evaluation Set Size: {len(test_data)} pairs")

# 2. Load Model
print("⚙️ Loading Model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH).to(device)
model.eval()

# 3. Metrics Loop
exact_matches = 0
bleu_scores = []
smoother = SmoothingFunction().method1

print("\n🚀 Running Evaluation...")
progress_bar = tqdm(range(len(test_data)))

for i in progress_bar:
    example = test_data[i]
    nl_query = "Translate English to Bash: " + example['nl']
    ground_truth = example['cmd'].strip()
    
    # Generate
    inputs = tokenizer(nl_query, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model.generate(inputs["input_ids"], max_length=128)
    
    prediction = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
    
    # Metric 1: Exact Match
    if prediction == ground_truth:
        exact_matches += 1
        
    # Metric 2: BLEU (Token overlap)
    ref_tokens = ground_truth.split()
    cand_tokens = prediction.split()
    score = sentence_bleu([ref_tokens], cand_tokens, smoothing_function=smoother)
    bleu_scores.append(score)

    # Live update in progress bar
    if i % 10 == 0:
        curr_acc = (exact_matches / (i + 1)) * 100
        progress_bar.set_description(f"Acc: {curr_acc:.1f}%")

# 4. Final Results
accuracy = (exact_matches / len(test_data)) * 100
avg_bleu = (sum(bleu_scores) / len(bleu_scores)) * 100

print("\n" + "="*40)
print("📊 FINAL EVALUATION RESULTS")
print("="*40)
print(f"✅ Exact Match Accuracy: {accuracy:.2f}%")
print(f"🔵 BLEU Score (Semantic): {avg_bleu:.2f}")
print("="*40)
print("\nInterpretation:")
print("- Accuracy > 30% is generally considered excellent for code generation.")
print("- BLEU > 40 is considered high quality translation.")