# Middleware concept Instruct model what to do, how to respond to prompt

from dotenv import load_dotenv
from dataclasses import dataclass
from langchain.agents import create_agent
from langchain.agents.middleware import ModelRequest, ModelResponse, dynamic_prompt

# user_prompt = input("What is your question?")


load_dotenv()

@dataclass
class Context:
    user_role: str

@dynamic_prompt
def user_role_prompt(request: ModelRequest) -> str:
    user_role = request.runtime.context.user_role

    base_prompt = "You are helpful assistant."

    match user_role:
        case 'expert':
            return f'{base_prompt} Provide detail technical responses.'
        case 'beginner':
            return f'{base_prompt} Keep your explanation simple and basic'
        case 'child':
            return f'{base_prompt} Explain everything as if you were literally talking to five-years old'
        case _:
            return base_prompt


agent = create_agent(
    model = 'gpt-4o-mini',
    middleware=[user_role_prompt],
    context_schema= Context
)

response = agent.invoke({
    'messages': [{ 'role': 'user', 'content': 'What is RAG concept in AI?'}]
}, context = Context(user_role='expert'))

print(response["messages"][-1])