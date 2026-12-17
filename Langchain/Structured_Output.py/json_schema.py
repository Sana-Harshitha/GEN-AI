from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

# ==============================================================================
# VIDEO CONCEPTS & OVERVIEW (JSON Schema in LangChain | CampusX Video 5)
# ==============================================================================
# 1. What is JSON Schema?
#    - JSON Schema is a standard, language-independent specification used to define 
#      the format, structure, and constraints of JSON data.
#    - Instead of relying on Python-specific classes like TypedDict or Pydantic, 
#      you define the expected output structure using a standard dictionary format.
#
# 2. When to Use JSON Schema:
#    - You are working in a polyglot environment or building systems where other 
#      programming languages need to understand or parse the schema.
#    - You need strict structural validation without necessarily wanting to import 
#      or depend on external Python-specific libraries like Pydantic.
#
# 3. Key Comparison:
#    - TypedDict: Basic Python type hints, no runtime validation.
#    - Pydantic: Python-native classes, powerful runtime validation & type coercion.
#    - JSON Schema: Standardized dictionary format usable across multiple languages.
# ==============================================================================

# Load environment variables (ensure your GOOGLE_API_KEY is in your .env file)
load_dotenv()

# 1. Initialize the Google Gemini model
model = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite",
    max_retries=0,
    timeout=60,
)

# 2. Define the JSON Schema dictionary
# This explicitly maps out the schema structure, types, description, and required keys.
review_json_schema = {
    "title": "Review",
    "type": "object",
    "properties": {
        "key_themes": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Write down all the key themes discussed in the review in a list",
        },
        "summary": {
            "type": "string",
            "description": "A brief summary of the review",
        },
        "sentiment": {
            "type": "string",
            "enum": ["pos", "neg", "neutral"],
            "description": "Return sentiment of the review either negative, positive or neutral",
        },
        "pros": {
            "type": ["array", "null"],
            "items": {"type": "string"},
            "description": "Write down all the pros inside a list",
        },
        "cons": {
            "type": ["array", "null"],
            "items": {"type": "string"},
            "description": "Write down all the cons inside a list",
        },
        "name": {
            "type": ["string", "null"],
            "description": "Write down the reviewer's name if mentioned",
        },
    },
    "required": ["key_themes", "summary", "sentiment"],
}

# 3. Bind the JSON Schema to the model using with_structured_output()
# Passing the dictionary directly instructs the model to adhere to this schema.
structured_model = model.with_structured_output(review_json_schema)

# 4. Test input review text
review_text = (
    "I recently upgraded to the Samsung Galaxy S24 Ultra, and I must say, it's an absolute powerhouse! "
    "The Snapdragon 8 Gen 3 processor makes everything lightning fast, whether it's heavy gaming or productivity "
    "apps. S-Pen integration, 200MP camera, 'night mode', 'weight and size' – One UI, bloatware, price tag, "
    "summary. The Samsung Galaxy S24 Ultra is an absolute powerhouse with its Snapdragon 8 Gen 3 processor, "
    "long battery life, fast charging, S-Pen support, and stunning 200MP camera. However, it is heavy and bulky "
    "for one-handed use, comes with bloatware in Samsung's One UI, and has a high price tag of $1,300."
)

print("--- Sending Request for Structured Output (Using JSON Schema) ---")

# 5. Invoke the structured model with the review text
result = structured_model.invoke(review_text)

# 6. Display the final structured output and its Python type
print("\nStructured Result:")
print(result)
print(f"\nType of result: {type(result)}")