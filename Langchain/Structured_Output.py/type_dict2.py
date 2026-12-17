from typing import TypedDict, Annotated, Literal, Optional
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

# ==============================================================================
# VIDEO CONCEPTS & OVERVIEW (Structured Output in LangChain | CampusX Video 5)
# ==============================================================================
# 1. Structured Output:
#    - Refers to having language models return responses in a well-defined data format 
#      (like dictionaries/JSON) instead of free-format text.
#    - Makes model outputs much easier to parse and work with programmatically.
# 
# 2. Why We Need Structured Output:
#    - Data Extraction
#    - API Building
#    - AI Agents
#
# 3. TypedDict:
#    - A way to define a dictionary in Python where you specify required keys and value types.
#    - NOTE: TypedDict DOES NOT validate data at runtime. It is purely for type hints and representation 
#      to tell the LLM what structure is expected. (For runtime validation, Pydantic is used).
#
# 4. Annotated:
#    - Used inside TypedDict to provide extra descriptions, hints, or instructions to the LLM 
#      about what a specific field should contain (e.g., Annotated[type, "description"]).
# ==============================================================================

# Load environment variables (ensure your GOOGLE_API_KEY is in your .env file)
load_dotenv()

# 1. Initialize the Google Gemini model
model = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite",
    max_retries=0,
    timeout=60,
)

# 2. Define the TypedDict structure with Annotated descriptions (matching the video demo)
class Review(TypedDict):
    key_themes: Annotated[list[str], "Write down all the key themes discussed in the review in a list"]
    summary: Annotated[str, "A brief summary of the review"]
    sentiment: Annotated[Literal["pos", "neg"], "Return sentiment of the review either negative, positive or neutral"]
    pros: Annotated[Optional[list[str]], "Write down all the pros inside a list"]
    cons: Annotated[Optional[list[str]], "Write down all the cons inside a list"]
    name: Annotated[Optional[str], "Write down the reviewer's name if mentioned"]

# 3. Bind the structured output schema to the model using with_structured_output()
# Under the hood, internal prompting happens so the LLM outputs data matching this TypedDict structure.
structured_model = model.with_structured_output(Review)

# 4. Test input review text
review_text = (
    "I recently upgraded to the Samsung Galaxy S24 Ultra, and I must say, it's an absolute powerhouse! "
    "The Snapdragon 8 Gen 3 processor makes everything lightning fast, whether it's heavy gaming or productivity "
    "apps. S-Pen integration, 200MP camera, 'night mode', 'weight and size' – One UI, bloatware, price tag, "
    "summary. The Samsung Galaxy S24 Ultra is an absolute powerhouse with its Snapdragon 8 Gen 3 processor, "
    "long battery life, fast charging, S-Pen support, and stunning 200MP camera. However, it is heavy and bulky "
    "for one-handed use, comes with bloatware in Samsung's One UI, and has a high price tag of $1,300."
)

print("--- Sending Request for Structured Output ---")

# 5. Invoke the structured model with the review text
result = structured_model.invoke(review_text)

# 6. Display the final structured output and its Python type
print("\nStructured Result:")
print(result)
print(f"\nType of result: {type(result)}")