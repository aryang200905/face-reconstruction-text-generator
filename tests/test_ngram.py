#!/usr/bin/env python3
"""
Smoke test for the NGramCharLM class.

Trains a character-level n-gram language model on Shakespeare text (downloaded,
with a local fallback) and exercises training, probability scoring, the
next-character distribution, text generation, and a few edge cases.

Usage:
    python tests/test_ngram.py
"""

import os
import sys
import urllib.request

# Make the library in ../src importable.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

try:
    from model import NGramCharLM
except ImportError:
    print("Error: Cannot import NGramCharLM from src/model.py")
    sys.exit(1)


def download_shakespeare_text():
    """Download Shakespeare text for training"""
    url = "https://www.gutenberg.org/files/100/100-0.txt"
    print("Downloading Shakespeare corpus...")
    
    try:
        with urllib.request.urlopen(url) as response:
            text = response.read().decode("utf-8", errors="ignore")
        print(f"Successfully downloaded text, total characters: {len(text)}")
        return text
    except Exception as e:
        print(f"Download failed: {e}")
        print("Using simple test text instead...")
        return "To be, or not to be, that is the question. Whether 'tis nobler in the mind to suffer the slings and arrows of outrageous fortune."


def test_ngram_implementation():
    """Exercise the NGramCharLM class end to end."""

    # Download training text
    text = download_shakespeare_text()

    print("\n" + "=" * 60)
    print("Starting NGramCharLM checks")
    print("=" * 60)

    # Test 1: Model initialization and training
    print("\n1. Testing model initialization and training...")
    try:
        model = NGramCharLM(n=10)
        print(f"   ✓ Successfully created 10-gram model")
        print(f"   Initial state - trained: {model.trained}, vocab size: {len(model.vocab)}")

        model.fit(text)
        print(f"   ✓ Training completed")
        print(f"   Post-training state - trained: {model.trained}, vocab size: {len(model.vocab)}")
        print(f"   Number of contexts: {len(model.counts)}")

    except Exception as e:
        print(f"   ✗ Training failed: {e}")
        return False

    # Test 2: Probability calculation
    print("\n2. Testing probability calculation...")
    try:
        test_string = "To be, or not to be, that is the question:\n"
        log_prob = model.logprob(test_string)
        prob = model.prob(test_string)

        print(f"   Test string: {repr(test_string)}")
        print(f"   ✓ Log probability: {log_prob}")
        print(f"   ✓ Probability (may underflow): {prob}")

        # Test empty string
        empty_log_prob = model.logprob("")
        print(f"   Empty string log probability: {empty_log_prob}")

    except Exception as e:
        print(f"   ✗ Probability calculation failed: {e}")
        return False

    # Test 3: Next character distribution
    print("\n3. Testing next character probability distribution...")
    try:
        context = "To be, or not to be, "
        distribution = model.next_char_distribution(context)

        print(f"   Context: {repr(context)}")
        print(f"   ✓ Got probability distribution with {len(distribution)} characters")

        print("   Top 10 most likely next characters:")
        count = 0
        for char, prob in distribution.items():
            if count >= 10:
                break
            display_char = char if char != '\n' else '\\n'
            print(f"      {repr(display_char):>6} : {prob:.6f}")
            count += 1

    except Exception as e:
        print(f"   ✗ Next character distribution calculation failed: {e}")
        return False

    # Text generation
    print("\n4. Testing text generation...")
    seed = "Romeo and "
    generated = model.generate(500, seed=seed)

    print(f"   Seed text: {repr(seed)}")
    print(f"   ✓ Successfully generated {len(generated) - len(seed)} new characters")
    print(f"   Generated text length: {len(generated)}")

    print("\n   Generated text sample:")
    print("   " + "-" * 50)
    # Only display first 300 characters to avoid overly long output
    display_text = generated[:300]
    if len(generated) > 300:
        display_text += "..."
    print("   " + display_text.replace('\n', '\n   '))
    print("   " + "-" * 50)

    # Test 4: Edge cases
    print("\n5. Testing edge cases...")
    try:
        # Test different n values
        for n in [1, 2, 3]:
            small_model = NGramCharLM(n=n)
            small_model.fit("hello world")
            small_prob = small_model.logprob("hello")
            print(f"   ✓ {n}-gram model works correctly, 'hello' log probability: {small_prob:.4f}")

    except Exception as e:
        print(f"   ✗ Edge case testing failed: {e}")
        return False

    print("\n" + "=" * 60)
    print("🎉 All checks passed.")
    print("=" * 60)

    return True


def run_interactive_demo():
    """Run interactive demo"""
    print("\nWould you like to run an interactive demo? (y/n): ", end="")
    try:
        choice = input().lower().strip()
    except KeyboardInterrupt:
        print("\nGoodbye!")
        return

    if choice != 'y':
        return

    print("\nStarting interactive demo...")

    # Retrain a smaller model for demo
    demo_text = download_shakespeare_text()
    model = NGramCharLM(n=5)
    model.fit(demo_text)

    print("\nYou can input a context, and the model will show the next character probability distribution")
    print("Type 'quit' to exit the demo")

    while True:
        try:
            print("\nPlease enter context: ", end="")
            context = input()

            if context.lower() == 'quit':
                break

            distribution = model.next_char_distribution(context)

            print(f"\nNext character probability distribution for context '{context}' (top 10):")
            count = 0
            for char, prob in distribution.items():
                if count >= 10:
                    break
                display_char = char if char != '\n' else '\\n'
                print(f"  {repr(display_char):>6} : {prob:.6f}")
                count += 1

        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"Error: {e}")

    print("\nDemo ended, goodbye!")


if __name__ == "__main__":
    print("NGramCharLM Test Script")
    print("=" * 40)

    # Run checks
    success = test_ngram_implementation()

    if success:
        # If checks pass, offer the interactive demo
        run_interactive_demo()
    else:
        print("\nSome checks failed; see the output above.")
        sys.exit(1)