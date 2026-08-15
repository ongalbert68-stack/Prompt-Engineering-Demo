"""
Prompt Engineering Experiment: Structured Data Extraction
-----------------------------------------------------------
Compares Zero-shot vs Few-shot vs Chain-of-Thought prompting
on the task of extracting structured info from messy text.

Author: Albert
Purpose: Personal project to demonstrate prompt-engineering fundamentals
"""

from groq import Groq  # Can use any free API key
import json

# Set up client with Groq
client = Groq(api_key="use your own API Key")  # Replace with your actual key

MODEL = "llama-3.3-70b-versatile"  # Groq's free model

# The task: extract structured data (name, event, date, location) from messy text
TEST_INPUT = """
hey just a heads up, sarah's graduation ceremony got moved!! its now
happening on the 14th of dec instead of the 10th. still at the same
place tho - dewan tuanku syed putra, USM. hope u can still make it!
"""

# -----------------------------
# 1. ZERO-SHOT PROMPT
# -----------------------------
zero_shot_prompt = f"""Extract the following fields from the text below as JSON:
name, event, date, location.

Text: {TEST_INPUT}
"""

# -----------------------------
# 2. FEW-SHOT PROMPT
# -----------------------------
few_shot_prompt = f"""Extract the following fields from the text as JSON: name, event, date, location.

Example 1:
Text: "reminder - john's birthday party is this sat (nov 8) at his house in bayan lepas!"
Output: {{"name": "John", "event": "birthday party", "date": "November 8", "location": "his house in Bayan Lepas"}}

Example 2:
Text: "the workshop with dr. lim has been rescheduled to jan 20th, same room - CS Building lecture hall 2"
Output: {{"name": "Dr. Lim", "event": "workshop", "date": "January 20th", "location": "CS Building lecture hall 2"}}

Now extract from this text:
Text: {TEST_INPUT}
Output:
"""

# -----------------------------
# 3. CHAIN-OF-THOUGHT PROMPT
# -----------------------------
cot_prompt = f"""Extract the following fields from the text: name, event, date, location.

First, think step-by-step:
- Identify who the message is about
- Identify what event is being discussed
- Identify the CORRECT date (watch out for messages that mention a date change - use the NEW date, not the old one)
- Identify the location

Then output your final answer as JSON with keys: name, event, date, location.

Text: {TEST_INPUT}
"""


def run_prompt(label, prompt):
    print(f"\n{'='*50}")
    print(f"STRATEGY: {label}")
    print(f"{'='*50}")

    # CHANGED: Groq uses OpenAI format (chat.completions.create)
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=500
    )

    # CHANGED: Access response differently
    output_text = response.choices[0].message.content
    print(output_text)
    return output_text


if __name__ == "__main__":
    print("PROMPT ENGINEERING EXPERIMENT: Structured Data Extraction")
    print("Task: extract name, event, date, location from a messy WhatsApp-style message")
    print("Note the tricky part: the date changed mid-message (10th -> 14th)")

    zero_shot_result = run_prompt("Zero-shot", zero_shot_prompt)
    few_shot_result = run_prompt("Few-shot", few_shot_prompt)
    cot_result = run_prompt("Chain-of-Thought", cot_prompt)

    print(f"\n{'='*50}")
    print("COMPARISON NOTES (fill this in after running):")
    print("- Which strategy correctly caught the DATE CHANGE (used Dec 14, not Dec 10)?")
    print("- Which strategy gave the cleanest, most consistent JSON format?")
    print("- Did few-shot examples bias the output format in a useful way?")
    print(f"{'='*50}")