from hw3 import NGramCharLM

# Load the sample text file
with open("sample_text.txt", "r") as f:
    text = f.read()

# Create and train a 4-gram model
model = NGramCharLM(n=4)
model.fit(text)

# Print vocab size
print("Vocabulary size:", len(model.vocab))

# Generate 50 characters starting with "the"
generated = model.generate(50, seed="the")

print("\nGenerated text:")
print(generated)
