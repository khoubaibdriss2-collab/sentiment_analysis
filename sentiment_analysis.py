import json
import os

from google import genai
from google.genai import types


MODEL = "gemini-3-flash-preview"
API_KEY_FILE = "api_key.txt"
API_KEY_PLACEHOLDER = "PASTE_YOUR_GEMINI_API_KEY_HERE"


def get_api_key():
    api_key = os.getenv("GEMINI_API_KEY")
    if api_key:
        return api_key

    if os.path.exists(API_KEY_FILE):
        with open(API_KEY_FILE, "r", encoding="utf-8") as file:
            api_key = file.read().strip()
            if api_key and api_key != API_KEY_PLACEHOLDER:
                return api_key

    print(f"Tip: you can put your key in {API_KEY_FILE} if paste does not work.")
    return input("Enter your Gemini API key: ").strip()


def analyze_sentiment(client, text):
    prompt = f"""
You are a sentiment analysis assistant for customer feedback.

Analyze the text below and return only valid JSON with these keys:
- sentiment: one of "positive", "negative", "neutral", or "mixed"
- score: a number from -1.0 to 1.0, where -1 is very negative and 1 is very positive
- confidence: a number from 0.0 to 1.0
- emotions: a short list of detected emotions
- sarcasm_or_irony: true or false
- explanation: one short sentence explaining the classification
- business_insight: one short practical insight for a business

Text:
\"\"\"{text}\"\"\"
"""

    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.2,
            response_mime_type="application/json",
        ),
    )

    return json.loads(response.text)


def print_result(result):
    print("\nSentiment Analysis Result")
    print("-------------------------")
    print(f"Sentiment:        {result.get('sentiment')}")
    print(f"Score:            {result.get('score')}")
    print(f"Confidence:       {result.get('confidence')}")
    print(f"Emotions:         {', '.join(result.get('emotions', []))}")
    print(f"Sarcasm/Irony:    {result.get('sarcasm_or_irony')}")
    print(f"Explanation:      {result.get('explanation')}")
    print(f"Business insight: {result.get('business_insight')}")


def main():
    api_key = get_api_key()
    if not api_key:
        print("No API key provided.")
        return

    client = genai.Client(api_key=api_key)

    print("Gemini Sentiment Analysis")
    print("Paste a review, comment, or social media post.")
    print("Type 'exit' to quit.\n")

    while True:
        text = input("Text to analyze: ").strip()
        if text.lower() in {"exit", "quit", "q"}:
            print("Goodbye!")
            break

        if not text:
            print("Please enter some text.\n")
            continue

        try:
            result = analyze_sentiment(client, text)
            print_result(result)
            print()
        except json.JSONDecodeError:
            print("Gemini returned a response that was not valid JSON. Try again.\n")
        except Exception as error:
            if "API_KEY_INVALID" in str(error) or "API key not valid" in str(error):
                print("Error: Your Gemini API key is not valid.")
                print(f"Open {API_KEY_FILE}, replace the key with a valid one, then run again.\n")
                break

            print(f"Error: {error}\n")


if __name__ == "__main__":
    main()
