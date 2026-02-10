""" Small RAG-style agent system:
 RAG = Retrieval Augmented Generation
 It means:
# store knowledge in a vector database
# search it using embeddings
# give results to an LLM agent
# the agent answers using retrieved context"""
from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.tools import create_retriever_tool
load_dotenv()

embeddings = OpenAIEmbeddings(model='text-embedding-3-large')

texts = [
    'I love apples',
    'I enjoy oranges',
    'I think pears taste very good',
    'I hate bananas',
    'I dislike raspberries',
    'I despise mangos',
    'I hate Windows'
]

vector_store = FAISS.from_texts(texts, embedding=embeddings)

print(vector_store.similarity_search('What is my favorite food?', k=7))
print(vector_store.similarity_search('What fruits I hate?', k=7))

retriever = vector_store.as_retriever(search_kwargs={'k': 3})

retriever_tool =create_retriever_tool(retriever, name='kb_search', description='Search the small product / fruit knowledge base for information')

agent = create_agent(
    model="gpt-4o-mini",
    tools = [retriever_tool],
    system_prompt = """You are a helpful assistant for questions about Mac, apples or laptops.
First call the kb_search tool to retrieve context, then answer succinctly."""
)

result = agent.invoke({
    'messages': [{"role": "user", "content": "What are three fruits do I like and what fruits I dislike"}]
})

# print(result)
print(result["messages"][-1].content)