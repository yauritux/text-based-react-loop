import tiktoken

# Load the encoding automatically for a specific model
enc = tiktoken.encoding_for_model("gpt-4o")

# Encode text into token IDs
tokens = enc.encode("Hello, Yauri!")
print(tokens)
print(len(tokens))

text = enc.decode(tokens)
print(f"Original Text: {text}\n")