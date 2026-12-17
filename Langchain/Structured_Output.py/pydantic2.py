from typing import Literal, Optional
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

# ==============================================================================
# VIDEO CONCEPTS & OVERVIEW (Structured Output using Pydantic | CampusX Video 5)
# ==============================================================================
# 1. Why Pydantic over TypedDict?
#    - Unlike TypedDict (which is purely for static type hints and doesn't validate data 
#      at runtime), Pydantic actively validates, parses, and type-coerces data when 
#      instantiated.
#    - It ensures the data returned by the LLM is completely robust, type-safe, and 
#      adheres to the exact constraints you specify.
#
# 2. Key Features of Pydantic:
#    - BaseModel: The core class you inherit from to create validation schemas.
#    - Field(): Used instead of `Annotated` to provide descriptions to the LLM 
#      along with runtime validation rules (like regex, ranges, or defaults).
#    - Serialization: Easily converts to dictionaries (`.model_dump()`) or JSON.
# ==============================================================================

# Load environment variables (ensure your GOOGLE_API_KEY is in your .env file)
load_dotenv()

# 1. Initialize the Google Gemini model
model = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite",
    max_retries=0,
    timeout=60,
)

# 2. Define the Pydantic schema using BaseModel and Field (matching the video demo)
class Review(BaseModel):
    key_themes: list[str] = Field(
        description="Write down all the key themes discussed in the review in a list"
    )
    summary: str = Field(
        description="A brief summary of the review"
    )
    sentiment: Literal["pos", "neg"] = Field(
        description="Return sentiment of the review either negative, positive or neutral"
    )
    pros: Optional[list[str]] = Field(
        default=None, 
        description="Write down all the pros inside a list"
    )
    cons: Optional[list[str]] = Field(
        default=None, 
        description="Write down all the cons inside a list"
    )
    name: Optional[str] = Field(
        default=None, 
        description="Write down the reviewer's name if mentioned"
    )

# 3. Bind the structured output schema to the model using with_structured_output()
# Under the hood, internal prompting happens so the LLM outputs data matching this Pydantic schema.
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

print("--- Sending Request for Structured Output (Using Pydantic) ---")

# 5. Invoke the structured model with the review text
# This returns a validated Pydantic model instance instead of a raw dictionary.
result = structured_model.invoke(review_text)

# 6. Display the final structured output and its Python type
print("\nStructured Result:")
print(result)
print(f"\nType of result: {type(result)}")

# Bonus: Pydantic allows you to easily convert the result back to a standard Python dict or JSON
print("\nConverted to Python Dictionary:")
print(result.model_dump())