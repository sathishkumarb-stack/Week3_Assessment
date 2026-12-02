import tiktoken

# Select tokenizer
encoding = tiktoken.get_encoding("cl100k_base")

# Four sample texts
texts = [
    "Hello, how are you?",
    "Artificial intelligence is changing the world.",
    "Python is a popular programming language used for data science.",
    "Employees can contact the HR department for leave and payroll questions."
]

print("TOKEN COUNT RESULTS")
print("-" * 60)

for i, text in enumerate(texts, start=1):
    tokens = encoding.encode(text)
    words = len(text.split())
    token_count = len(tokens)
    words_per_token = words / token_count if token_count else 0

    print(f"\nText {i}: {text}")
    print(f"Words: {words}")
    print(f"Tokens: {token_count}")
    print(f"Words per token: {words_per_token:.2f}")

    # Monthly API cost estimation

chats_per_day = 300
days_per_month = 30

input_tokens_per_chat = 1200
output_tokens_per_chat = 300

input_price_per_million = 2
output_price_per_million = 8

monthly_chats = chats_per_day * days_per_month

total_input_tokens = monthly_chats * input_tokens_per_chat
total_output_tokens = monthly_chats * output_tokens_per_chat

input_cost = (total_input_tokens / 1_000_000) * input_price_per_million
output_cost = (total_output_tokens / 1_000_000) * output_price_per_million

total_cost = input_cost + output_cost

print("\nMONTHLY API COST")
print("-" * 40)
print("Monthly chats:", monthly_chats)
print("Total input tokens:", total_input_tokens)
print("Total output tokens:", total_output_tokens)
print("Input cost: $", round(input_cost, 2))
print("Output cost: $", round(output_cost, 2))
print("Total monthly cost: $", round(total_cost, 2))