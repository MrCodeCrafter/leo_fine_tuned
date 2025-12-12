import torch
import os
# Suppress heavy TF warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3" 
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# CONFIGURATION
MODEL_PATH = "./final_universal_model"
device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"⏳ Loading model from {MODEL_PATH}...")
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH).to(device)
except Exception as e:
    print(f"❌ Error loading model: {e}")
    exit()https://drive.google.com/drive/folders/1xmhyHUWQjmBMvsmTjZiVTY7X5gzv1DQf?usp=drive_link

print("\n" + "="*60)
print("🤖 Linux Command Assistant Ready!")
print("   Type 'exit' to quit.")
print("="*60 + "\n")

while True:
    query = input("📝 Ask: ")
    if query.lower() in ["exit", "quit", "q"]:
        break
    
    # Format input exactly like training
    input_text = "Translate English to Bash: " + query
    
    # Generate
    inputs = tokenizer(input_text, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model.generate(
            inputs["input_ids"], 
            max_length=128, 
            num_beams=5,        # Beam search tries multiple paths for best quality
            early_stopping=True
        )
    
    cmd = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Colors for nice output
    print(f"💻 Cmd: \033[92m{cmd}\033[0m")
    print("-" * 40)