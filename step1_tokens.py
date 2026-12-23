import tiktoken

encoder = tiktoken.get_encoding("cl100k_base")
text = "I am learning LLMs and Vector Databases!"
tokens = encoder.encode(text)

print("Total tokens:", len(tokens))
print("Token IDs:", tokens)
print("Pieces:", [encoder.decode([t]) for t in tokens])