import os
import sys

# Make the library in ../src importable and locate the dataset directory.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
DATASET = os.path.join(ROOT, "dataset")

from model import NGramCharLM

# Load the sample text file
with open(os.path.join(DATASET, "sample_text.txt"), "r") as f:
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
