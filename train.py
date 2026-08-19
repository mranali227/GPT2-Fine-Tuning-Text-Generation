from datasets import load_dataset
from transformers import (
    GPT2Tokenizer,
    GPT2LMHeadModel,
    DataCollatorForLanguageModeling,
    TrainingArguments,
    Trainer
)

# ============================================================
# 1. CONFIGURATION
# ============================================================

MODEL_NAME = "gpt2"
DATASET_PATH = "dataset/custom_data.txt"
OUTPUT_DIR = "./gpt2-finetuned"

print("=" * 60)
print("GPT-2 CUSTOM TEXT GENERATION")
print("=" * 60)

# ============================================================
# 2. LOAD GPT-2 TOKENIZER AND MODEL
# ============================================================

print("\n[1/7] Loading GPT-2 model...")

tokenizer = GPT2Tokenizer.from_pretrained(MODEL_NAME)
model = GPT2LMHeadModel.from_pretrained(MODEL_NAME)

# GPT-2 does not have a padding token by default
tokenizer.pad_token = tokenizer.eos_token

print("GPT-2 loaded successfully!")

# ============================================================
# 3. LOAD CUSTOM DATASET
# ============================================================

print("\n[2/7] Loading custom dataset...")

dataset = load_dataset(
    "text",
    data_files={
        "train": DATASET_PATH
    }
)

print("Original dataset:")
print(dataset)

# ============================================================
# 4. REMOVE EMPTY DATASET ENTRIES
# ============================================================

print("\n[3/7] Removing empty lines...")

dataset = dataset.filter(
    lambda x: x["text"] is not None and x["text"].strip() != ""
)

print("Cleaned dataset:")
print(dataset)

# ============================================================
# 5. TOKENIZE DATASET
# ============================================================

print("\n[4/7] Tokenizing dataset...")

def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=128,
        padding=False
    )

tokenized_dataset = dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=["text"]
)

print("Tokenization completed successfully!")

# ============================================================
# 6. DATA COLLATOR
# ============================================================

print("\n[5/7] Preparing data collator...")

data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False
)

print("Data collator ready!")

# ============================================================
# 7. TRAINING CONFIGURATION
# ============================================================

print("\n[6/7] Configuring training...")

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,

    num_train_epochs=3,

    per_device_train_batch_size=1,

    gradient_accumulation_steps=1,

    learning_rate=5e-5,

    logging_steps=1,

    save_steps=500,

    save_total_limit=2,

    report_to="none"
)

# ============================================================
# CREATE TRAINER
# ============================================================

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset["train"],
    data_collator=data_collator
)

# ============================================================
# START TRAINING
# ============================================================

print("\n[7/7] Starting GPT-2 fine-tuning...")
print("=" * 60)

trainer.train()

# ============================================================
# SAVE MODEL
# ============================================================

print("\nSaving fine-tuned model...")

model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print("\n" + "=" * 60)
print("TRAINING COMPLETED SUCCESSFULLY!")
print("=" * 60)

print(f"\nFine-tuned model saved at:")
print(OUTPUT_DIR)

print("\nYou can now run:")
print("python generate.py")