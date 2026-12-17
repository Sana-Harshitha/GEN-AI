"""
Revision Notes: StructuredOutputParser in LangChain
--------------------------------------------------
1. Purpose:
   - Solves the biggest limitation of `JsonOutputParser` by enforcing a predefined
     JSON schema (specific field names/keys and descriptions) so the LLM follows
     the structure you want instead of inventing its own keys.

2. Where `StructuredOutputParser` lives:
   - Imported from `langchain.output_parsers` (along with `ResponseSchema`), rather
     than `langchain_core`. `langchain_core` holds the smaller set of most
     widely reused core components, while `langchain` acts as the broader library.

3. Defining the schema with `ResponseSchema`:
   - Pass a list of `ResponseSchema(name=..., description=...)` objects into
     `StructuredOutputParser.from_response_schemas(response_schemas)`.
   - Each `ResponseSchema` defines an expected key name and a description that
     guides the model on what value belongs in that field.

4. Using `partial_variables` + `get_format_instructions()`:
   - `parser.get_format_instructions()` generates formatting rules based on your
     `ResponseSchema` list.
   - Injecting it via `partial_variables` fills `{format_instruction}` before
     runtime, while `input_variables` handles dynamic inputs like `topic`.

5. Manual vs. Chain execution:
   - Manual: `template.invoke({"topic": ...})` -> `model.invoke(prompt)` ->
     `parser.parse(result.content)`.
   - Chain: `template | model | parser` with `chain.invoke({"topic": ...})`
     runs prompt creation, model call, and parsing cleanly in one pipeline.

6. Key limitation (No data/type validation):
   - `StructuredOutputParser` enforces field structure, NOT strict data types or
     validation rules (for example, it cannot enforce constraints like `age > 18`
     or block an unexpected string type inside a field). Use `PydanticOutputParser`
     when you need strict schema enforcement plus data validation.
"""

from dotenv import load_dotenv
from langchain_core.output_parsers import ResponseSchema, StructuredOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

# Load environment variables (such as GOOGLE_API_KEY) from a .env file
load_dotenv()

# Initialize the Gemini chat model
model = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite")

# 1. Define the expected JSON fields using `ResponseSchema`
response_schemas = [
    ResponseSchema(name="fact_1", description="Fact 1 about the topic"),
    ResponseSchema(name="fact_2", description="Fact 2 about the topic"),
    ResponseSchema(name="fact_3", description="Fact 3 about the topic"),
]

# 2. Create `StructuredOutputParser` from the response schemas
parser = StructuredOutputParser.from_response_schemas(response_schemas)

# 3. Build the prompt template with dynamic `input_variables` and pre-filled `partial_variables`
template = PromptTemplate(
    template="Give 3 facts about {topic}\n{format_instruction}",
    input_variables=["topic"],
    partial_variables={"format_instruction": parser.get_format_instructions()},
)

# --- Approach A: Manual step-by-step execution ---
prompt = template.invoke({"topic": "black hole"})
raw_result = model.invoke(prompt)
manual_output = parser.parse(raw_result.content)
print("Manual result:", manual_output)

# --- Approach B: Chain pipeline (`template | model | parser`) ---
chain = template | model | parser
chain_output = chain.invoke({"topic": "black hole"})
print("Chain result:", chain_output)