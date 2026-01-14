from transformers import pipeline, GPT2Tokenizer, GPT2LMHeadModel

# 1. Path to your trained model
model_path = "./gpt2-finetuned"

print("--- Loading your custom Sherlock model ---")
# Load the model and tokenizer from your saved folder
tokenizer = GPT2Tokenizer.from_pretrained(model_path)
model = GPT2LMHeadModel.from_pretrained(model_path)

# 2. Initialize the text generation pipeline
generator = pipeline('text-generation', model=model, tokenizer=tokenizer)

# 3. Give it a Sherlock-style prompt
prompt = "I looked at Watson and said, 'The clues lead us to"

print(f"\nPrompt: {prompt}")
print("-" * 30)

# 4. Generate the response
# temperature: 0.8 (higher = more creative)
# max_length: length of the story
output = generator(
    prompt, 
    max_length=100, 
    num_return_sequences=1, 
    temperature=0.8,
    pad_token_id=tokenizer.eos_token_id,
    truncation=True
)

print(output[0]['generated_text'])
print("-" * 30)
