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
    temperature=0.8
)

# Prompt Template using Persona Prompting
prompt = PromptTemplate(
    input_variables=[
        "match_situation",
        "batsman",
        "bowler"
    ],
    template="""
You are a professional cricket commentator known for energetic and engaging commentary.

Generate cricket commentary for the following match situation.

Match Situation:
{match_situation}

Batsman on Strike:
{batsman}

Bowler Name:
{bowler}

Requirements:
- Commentary should be less than 150 words
- Use exciting cricket commentary style
- Keep it realistic and engaging
- Do not use emojis
"""
)

# User Inputs
match_situation = input("Enter Match Situation: ")
batsman = input("Enter Batsman Name: ")
bowler = input("Enter Bowler Name: ")

# Final Prompt
final_prompt = prompt.format(
    match_situation=match_situation,
    batsman=batsman,
    bowler=bowler
)

# Generate Commentary
response = llm.invoke(final_prompt)

# Print Output
print("\nGenerated Commentary:\n")
print(response.content)