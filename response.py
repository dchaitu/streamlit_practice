import asyncio
import os

import streamlit as st
from google.adk import Agent
from google.adk.agents import LlmAgent
from google.adk.agents.remote_a2a_agent import (
    RemoteA2aAgent,
    AGENT_CARD_WELL_KNOWN_PATH,
)

from google.adk.a2a.utils.agent_to_a2a import to_a2a
from google.adk.models.google_llm import Gemini
from google.adk.runners import Runner, InMemoryRunner
from google.adk.sessions import InMemorySessionService
from google.adk.tools import google_search
from google.genai import types
from sqlalchemy.util import await_only

from constants import GOOGLE_API_KEY
api_key = os.getenv("GOOGLE_API_KEY")

# You can access the value at any point with:
st.session_state.user = ""

# prompt = st.session_state.user
user_prompt = st.text_input("Your Prompt")
if user_prompt:
    print("User Prompt is ",user_prompt)
    # st.write(st.session_state.user)

    prompt_agent = Agent(
        model="gemini-2.5-flash-lite",
        name="user_helper",
        description="A simple agent that can answer general questions.",
        instruction="You are a helpful assistant. Use Google Search for current info or if unsure.",
        tools=[google_search],

    )
    print("Agent created")
    runner = InMemoryRunner(agent=prompt_agent)
    with st.spinner('Thinking...'):
        response = asyncio.run(runner.run_debug(user_prompt))
    print(response)
    response_text = response[0].content.parts[0].text
    print(response_text)
    st.write(response_text)



# product_catalog_a2a_app = to_a2a(
#     prompt_agent, port=8001  # Port where this agent will be served
# )