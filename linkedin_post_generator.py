from dotenv import load_dotenv
import os

from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq

# Load environment variables
load_dotenv()

# Initialize LLM
llm = ChatGroq(
    groq_api_key=os.getenv("GROQ_API_KEY"),
    model_name="llama-3.3-70b-versatile",
    temperature=0.7
)

# Prompt Template
prompt = PromptTemplate(
    input_variables=["topic", "tone", "audience"],
    template="""
You are a professional LinkedIn content writer.

Generate a LinkedIn post on the topic: {topic}

Requirements:
- Tone: {tone}
- Target Audience: {audience}
- Maximum 150 words
- Professional and engaging
- Add relevant emojis
- End with 3-5 hashtags
"""
)

# User Input
topic = input("Enter topic: ")
tone = input("Enter tone: ")
audience = input("Enter target audience: ")

# Create Prompt
final_prompt = prompt.format(
    topic=topic,
    tone=tone,
    audience=audience
)

# Generate Response
response = llm.invoke(final_prompt)

# Print Output
print("\nGenerated LinkedIn Post:\n")
print(response.content)