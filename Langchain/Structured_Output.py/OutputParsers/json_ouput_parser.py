"""
Revision Notes: JsonOutputParser in LangChain
-------------------------------------------
1. Purpose:
   Instructs the LLM to return JSON and parses that response into a standard Python
   dictionary (`dict`) so you can access fields by key (e.g., result["name"]).

2. Why use `partial_variables` + `get_format_instructions()`:
   - `parser.get_format_instructions()` generates formatting rules telling the model
     to return JSON.
   - Putting it inside `partial_variables` fills `{format_instruction}` ahead of
     runtime instead of requiring you to pass format rules manually on every call.
   - Runtime `input_variables` stay focused on actual dynamic inputs (like `topic`).

3. Manual vs. Chain execution:
   - Manual: `template.format(...)` -> `model.invoke(prompt)` -> `parser.parse(result.content)`.
   - Chain: `template | model | parser` automatically handles prompt formatting, model
     invocation, and parsing behind the scenes.
   - Note: Even when `input_variables=[]`, `chain.invoke({})` expects a dictionary
     (pass `{}` when there are no runtime variables).

4. Key limitation (No schema enforcement):
   - `JsonOutputParser` returns a JSON dictionary, but it does NOT enforce a strict
     schema or field types. The LLM decides the JSON structure/keys, and there is no
     automatic schema or data validation here (use Pydantic-based approaches when
     strict schema and validation are required).
"""

from dotenv import load_dotenv
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

# Load environment variables (such as GOOGLE_API_KEY) from a .env file
load_dotenv()

# Initialize the Gemini chat model
model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

# Create the JSON output parser instance
parser = JsonOutputParser()

# 1. Static prompt example using `partial_variables` to bind format instructions upfront
static_template = PromptTemplate(
    template="Give me the name, age and city of a fictional person\n{format_instruction}",
    input_variables=[],
    partial_variables={"format_instruction": parser.get_format_instructions()},
)

# Manual execution: build prompt -> call model -> parse `result.content` into a dict
prompt = static_template.format()
raw_response = model.invoke(prompt)
parsed_dict = parser.parse(raw_response.content)

print("Parsed dictionary:", parsed_dict)
print("Python type:", type(parsed_dict))  # <class 'dict'>

# Chain execution: `template | model | parser` runs all steps in a pipeline
# Pass `{}` when there are no runtime `input_variables`
chain = static_template | model | parser
chain_dict = chain.invoke({})
print("Chain dictionary:", chain_dict)

# 2. Dynamic prompt example with runtime `input_variables` + `partial_variables`
# Notice the LLM decides the JSON structure since no schema is enforced
dynamic_template = PromptTemplate(
    template="Give me 5 facts about {topic}\n{format_instruction}",
    input_variables=["topic"],
    partial_variables={"format_instruction": parser.get_format_instructions()},
)

facts_chain = dynamic_template | model | parser
facts_result = facts_chain.invoke({"topic": "black hole"})
print("Dynamic facts JSON:", facts_result)