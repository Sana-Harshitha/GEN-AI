"""
Revision Notes: PydanticOutputParser in LangChain
-------------------------------------------------
1. Purpose:
   - Combines schema enforcement AND data validation using a Pydantic `BaseModel`.
   - Solves the limitation of `StructuredOutputParser`, which enforces field structure
     but does not validate data types or constraints.

2. Key Benefits:
   - Strict Schema Enforcement: Defines exact fields, types, and descriptions.
   - Type Safety & Coercion: Parses and validates LLM output into a typed Pydantic
     model instance (e.g., `Person(name=..., age=..., city=...)`) rather than an
     unvalidated dictionary.
   - Data Validation: Enforces constraints (such as `gt=18` for `age`) and raises
     validation errors if the data violates rules.
   - Seamless Chaining: Works smoothly in pipelines (`template | model | parser`).

3. Where `PydanticOutputParser` lives:
   - Imported from `langchain_core.output_parsers` because it is a widely reused
     core component, alongside `BaseModel` and `Field` from `pydantic`.

4. How `partial_variables` + `get_format_instructions()` work here:
   - `parser.get_format_instructions()` builds JSON schema instructions from the
     Pydantic `Person` model (including field types, constraints, and descriptions).
   - Injecting it via `partial_variables` fills `{format_instruction}` before
     runtime, while `input_variables` handles dynamic inputs like `place`.
"""

from dotenv import load_dotenv
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

# Load environment variables (such as GOOGLE_API_KEY) from a .env file
load_dotenv()

# Initialize the Gemini chat model
model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")


# 1. Define the Pydantic schema with field types, constraints, and descriptions
class Person(BaseModel):
    name: str = Field(description="Name of the person")
    age: int = Field(gt=18, description="Age of the person")
    city: str = Field(description="Name of the city the person belongs to")


# 2. Create `PydanticOutputParser` with the Pydantic model class
parser = PydanticOutputParser(pydantic_object=Person)

# 3. Build the prompt template with dynamic `input_variables` (`place`)
#    and pre-filled `partial_variables` (`format_instruction`)
template = PromptTemplate(
    template="Generate the name, age and city of a fictional {place} person\n{format_instruction}",
    input_variables=["place"],
    partial_variables={"format_instruction": parser.get_format_i nstructions()},
)

# --- Approach A: Manual step-by-step execution ---
prompt = template.invoke({"place": "Indian"})
raw_response = model.invoke(prompt)
parsed_person = parser.parse(raw_response.content)

print("Manual Pydantic object:", parsed_person)
print("Object type:", type(parsed_person))  # <class '__main__.Person'>
print("Age value:", parsed_person.age)

# --- Approach B: Chain pipeline (`template | model | parser`) ---
chain = template | model | parser
chain_person = chain.invoke({"place": "Sri Lankan"})
print("Chain Pydantic object:", chain_person)