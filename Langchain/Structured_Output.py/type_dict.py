from typing import TypedDict,Annotated
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

# ==========================================
# VIDEO CONCEPTS & OVERVIEW (Structured Output in LangChain)
# ==========================================
# 1. Structured Output refers to the practice of having language models format responses 
#    in a well-defined data format (like JSON or dictionaries) rather than free-format text.
#    This makes model outputs much easier to parse and work with programmatically.
# 2. Why we need Structured Output:
#    - Data Extraction
#    - API Building
#    - Agents
# 3. Ways to get Structured Output:
#    - Using the `.with_structured_output()` method with data formats like TypedDict, Pydantic, or JSON.
#    - Using explicit Output Parsers (for models that don't support native structured output).
# 4. TypedDict:
#    - A way to define a dictionary in Python where you specify what keys and values should exist.
#    - It provides type hints for better coding and representation.
#    - NOTE: TypedDict DOES NOT validate data at runtime. For runtime data validation and parsing, 
#      Pydantic is typically used instead.

# Load environment variables (ensures GOOGLE_API_KEY from .env is loaded)
load_dotenv()

# ==========================================
# 1. INITIALIZE THE LLM MODEL
# ==========================================
model = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite",
    max_retries=0,
    timeout=60,
)

# ==========================================
# 2. DEFINE THE STRUCTURE USING TypedDict
# ==========================================
# Specifies the exact keys and data types expected back from the model.
# Acts as a blueprint for the output dictionary representation.
class SummaryInfo(TypedDict):
    summary: Annotated[str, "A brief, concise summary of the provided text"]
    key_topics: Annotated[list[str], "A list of the main topics or key points covered in the text"]
    sentiment: Annotated[str, "The overall sentiment of the text (e.g., positive, negative, or neutral)"]
# class SummaryInfo(TypedDict):
#     summary: str          # Expected type: String (short overview of text)
#     key_topics: list[str] # Expected type: List of Strings (key points or topics)
#     sentiment: str        # Expected type: String (overall sentiment)


# ==========================================
# 3. BIND STRUCTURED OUTPUT TO THE MODEL
# ==========================================
# Configures the model to enforce the schema provided by our TypedDict.
structured_model = model.with_structured_output(SummaryInfo)

# ==========================================
# 4. PREPARE THE PROMPT
# ==========================================
prompt = (
    "Provide a short summary, list key topics, and state the sentiment of the following text: "
    "LangChain makes building applications with large language models much easier by providing "
    "standard interfaces for chains, agents, and prompts."
)

print("--- Sending Request for Structured Output ---")

# ==========================================
# 5. INVOKE AND INSPECT THE OUTPUT
# ==========================================
# Internal prompting happens automatically under the hood to ensure 
# the model returns a dictionary matching our TypedDict definition.
result = structured_model.invoke(prompt)

print("\nStructured Result:")
print(result)
print(f"\nType of result: {type(result)}")