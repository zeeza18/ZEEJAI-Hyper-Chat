from unsloth import FastLanguageModel

# -----------------------------------------
# 1. Load model using Unsloth + vLLM backend
# -----------------------------------------
print("Loading model...")

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Qwen2.5-7B-bnb-4bit",
    max_seq_length=2048,
    load_in_4bit=True,
    fast_inference=True,     # <-- enables vLLM GPU mode
    gpu_memory_utilization=0.90,
)

# -----------------------------------------
# 2. Minimal WORKING chat template
# -----------------------------------------
chat_template = (
    "{% for message in messages %}"
    "{% if message['role'] == 'system' %}"
    "System: {{ message['content'] }}\n"
    "{% elif message['role'] == 'user' %}"
    "User: {{ message['content'] }}\n"
    "{% elif message['role'] == 'assistant' %}"
    "Assistant: {{ message['content'] }}{{ eos_token }}\n"
    "{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}Assistant: {% endif %}"
)

tokenizer.chat_template = chat_template

# -----------------------------------------
# 3. Test generation with chat template
# -----------------------------------------
messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "How do I make biryani?"}
]

print("Applying template...")
text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

print("\n=== PROMPT SENT TO MODEL ===")
print(text)
print("=================================\n")

print("Generating...")
output = model.fast_generate([text])[0].outputs[0].text

print("=== MODEL OUTPUT ===")
print(output)
print("====================")
