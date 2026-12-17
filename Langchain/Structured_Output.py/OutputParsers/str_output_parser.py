"""
StrOutputParser Notes (from CampusX Video 6 - Output Parsers in LangChain):
- What it does: StrOutputParser is the simplest output parser in LangChain. It takes an
  LLM's response and extracts/converts the textual output into a clean Python string.
- Why not just use `result.content`? When calling a chat model directly, the response
  includes metadata (like token usage) alongside the text, requiring `result.content`.
  While `result.content` works for a single call, StrOutputParser shines inside chains/pipelines
  so you don't have to manually extract `.content` between steps.
- Use case shown in the video:
  Step 1: Take a `topic` (e.g., "black hole") and generate a detailed report.
  Step 2: Take that detailed report as `text` and summarize it into 5 lines.
- Model compatibility: Output parsers work seamlessly with both models that natively support
  structured outputs and other chat models (such as Gemini, OpenAI, Claude, or open-source
  models). Using `ChatGoogleGenerativeAI` lets you run the exact same pipeline with Gemini.
- How chaining works here:
  template1 -> model -> parser (extracts string report) -> template2 -> model -> parser (extracts 5-line summary).
"""

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

# Load environment variables (such as GOOGLE_API_KEY) from a .env file
load_dotenv()

# Initialize the Gemini chat model via LangChain's Google GenAI integration.
# `gemini-3.1-flash-lite` is fast and cost-efficient for text generation and chaining tasks.

model = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite",
    
    max_retries=0,
    timeout=60,
)

# 1st prompt: Generate a detailed report on a dynamic `topic`
template1 = PromptTemplate(
    template="Write a detailed report on {topic}",
    input_variables=["topic"],
)

# 2nd prompt: Summarize the detailed report (`text`) into 5 lines
template2 = PromptTemplate(
    template="Write a 5 line summary on the following text. /n {text}",
    input_variables=["text"],
)

# Create the StrOutputParser instance to convert LLM responses into plain strings
parser = StrOutputParser()

# Build a sequential chain/pipeline:
# 1. `template1` formats the topic prompt
# 2. `model` (Gemini) generates the detailed report response (with metadata)
# 3. `parser` extracts the plain string report so `template2` can consume it directly
# 4. `template2` builds the 5-line summary prompt
# 5. `model` (Gemini) generates the summary response
# 6. `parser` extracts the final summary string without needing manual `.content` extraction
chain = template1 | model | parser | template2 | model | parser

# Invoke the chain with the input dictionary and print the final string output
result = chain.invoke({"topic": "black hole"})
print(result)