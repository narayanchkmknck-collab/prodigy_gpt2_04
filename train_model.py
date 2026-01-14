import os
import torch
from transformers import (
    GPT2Tokenizer, 
    GPT2LMHeadModel, 
    TextDataset, 
    DataCollatorForLanguageModeling, 
    Trainer, 
    TrainingArguments
)

def main():
    # 1. SETTINGS & PATHS
    model_name = "gpt2"
    train_file = "my_data.txt"  # This must be the file you created
    output_dir = "./gpt2-finetuned"

    # Create the output directory if it doesn't exist
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    print("--- 1. Loading Base GPT-2 Model and Tokenizer ---")
    tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    model = GPT2LMHeadModel.from_pretrained(model_name)

    # GPT-2 does not have a native padding token; we set it to the EOS token
    tokenizer.pad_token = tokenizer.eos_token

    print("--- 2. Preparing Dataset (Converting text to tokens) ---")
    try:
        dataset = TextDataset(
            tokenizer=tokenizer,
            file_path=train_file,
            block_size=128  # Breaks text into chunks of 128 words/tokens
        )
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return

    # This handles how the data is fed into the model during training
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer, 
        mlm=False  # Causal Language Modeling (predicting the next word)
    )

    print("--- 3. Configuring Training Hyperparameters ---")
    training_args = TrainingArguments(
        output_dir=output_dir,
        overwrite_output_dir=True,
        num_train_epochs=3,             # The AI reads the entire text 3 times
        per_device_train_batch_size=2,  # Low batch size to save RAM
        save_steps=100,                 # Saves a checkpoint every 100 steps
        logging_steps=10,               # Updates progress on screen every 10 steps
        prediction_loss_only=True,
    )

    # 4. INITIALIZE THE TRAINER
    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=data_collator,
        train_dataset=dataset,
    )

    print("--- 4. Starting Fine-Tuning (The Learning Process) ---")
    # This is the step where the AI actually 'learns' the style of your text
    trainer.train()

    # 5. SAVE THE FINAL MODEL
    print("--- 5. Saving the Fine-Tuned Model ---")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    print(f"\nSUCCESS: Your custom model is saved in the folder: {output_dir}")

if __name__ == "__main__":
    main()