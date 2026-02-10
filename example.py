from dataclasses import dataclass

import requests
from base64 import b64encode
from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain.tools import tool, ToolRuntime
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage

load_dotenv()

model = init_chat_model('gpt-4.1-mini')

message = HumanMessage(
    content=[
        {'type': 'text', 'text': 'Describe the content of this image'},
        {
            'type': 'image',
            'base64': b64encode(open('mlhistory.png', 'rb').read()).decode(),
            'mime_type': 'image/png'
        }
    ]
)
response = model.invoke([message])
print(response.content)