# isort: skip_file
# fmt: off
from crewai import Agent, LLM
from tools import tool
from dotenv import load_dotenv
from crewai.tools.base_tool import BaseTool
from pydantic import Field
import os

# ✅ Load environment variables
load_dotenv()

# ✅ Validate OpenAI API key
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise ValueError("❌ OPENAI_API_KEY not found. Please add it to your .env file.")

# ✅ Create OpenAI LLM for CrewAI (no provider argument!)
openai_llm = LLM(
    model="gpt-4-turbo",  # 👈 Change to "gpt-4o" or "gpt-3.5-turbo" if you want
    temperature=0.5,
    api_key=OPENAI_API_KEY,
)

print(f"[OpenAITool] ✅ CrewAI LLM initialized using model={openai_llm.model}")

# ✅ Define a generic tool that calls GPT directly
class OpenAITool(BaseTool):
    name: str = Field(default="openai_text_generator")
    description: str = Field(default="Use OpenAI GPT to analyze or write content.")

    def _run(self, prompt: str) -> str:
        """Executes GPT call."""
        try:
            response = openai_llm.call(prompt)
            return response if isinstance(response, str) else str(response)
        except Exception as e:
            return f"OpenAITool error: {e}"

    async def _arun(self, prompt: str) -> str:
        """Executes GPT call asynchronously."""
        try:
            response = openai_llm.call(prompt)
            return response if isinstance(response, str) else str(response)
        except Exception as e:
            return f"OpenAITool async error: {e}"

    def model_dump(self, *args, **kwargs):
        """Ensure CrewAI validation passes."""
        return {"name": self.name, "description": self.description}

# ✅ Register tool
openai_tool = OpenAITool()

# ✅ Senior Researcher Agent
news_researcher = Agent(
    role="Senior Researcher",
    goal="Uncover groundbreaking technologies in {topic}",
    verbose=True,
    memory=True,
    llm=openai_llm,
    backstory=(
        "Driven by curiosity, you're at the forefront of innovation, "
        "eager to explore and share knowledge that could change the world."
    ),
    tools=[tool, openai_tool],
    allow_delegation=True
)

# ✅ Writer Agent
news_writer = Agent(
    role="Writer",
    goal="Narrate compelling tech stories about {topic}",
    verbose=True,
    memory=True,
    llm=openai_llm,
    backstory=(
        "With a flair for simplifying complex topics, you craft engaging "
        "narratives that captivate and educate."
    ),
    tools=[tool, openai_tool],
    allow_delegation=False
)
