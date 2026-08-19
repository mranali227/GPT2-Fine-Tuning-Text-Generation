from transformers import GPT2Tokenizer, GPT2LMHeadModel

# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = "./gpt2-finetuned"

# ============================================================
# LOAD FINE-TUNED MODEL
# ============================================================

print("=" * 60)
print("GPT-2 TEXT GENERATION")
print("=" * 60)

print("\nLoading fine-tuned GPT-2 model...")

tokenizer = GPT2Tokenizer.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)

model = GPT2LMHeadModel.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)

print("Model loaded successfully!")

# ============================================================
# GENERATE TEXT
# ============================================================

while True:

    prompt = input(
        "\nEnter your prompt (or type 'exit' to quit): "
    )

    if prompt.lower() == "exit":
        print("\nExiting...")
        break

    if not prompt.strip():
        print("Please enter a valid prompt.")
        continue

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    )

    outputs = model.generate(
        **inputs,
        max_length=150,
        temperature=0.8,
        top_p=0.9,
        top_k=50,
        do_sample=True,
        no_repeat_ngram_size=2,
        pad_token_id=tokenizer.eos_token_id
    )

    generated_text = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    print("\n" + "=" * 60)
    print("GENERATED TEXT")
    print("=" * 60)
    print(generated_text)