from dotenv import load_dotenv
from typing import Annotated, Literal
from langgraph. graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain.chat_models import init_chat_model
from pydantic import BaseModel, Field
from typing_extensions import TypedDict


load_dotenv()


llm= init_chat_model(
    "anthropic:claude-sonnet-4-5"
)

class MessageClassifier(BaseModel):
    message_type: Literal["emotional", "logical"] = Field(
        ...,
        description= "classify if the message requires an emotional (therapist) or logical response"
    )



class State(TypedDict):
    messages: Annotated[list, add_messages]
    message_type: str | None



def classify_message(state: State):
    last_message = state["messages"][-1]
    classifier_llm = llm.with_structured_output(MessageClassifier)

    result = classifier_llm.invoke([
        {
            "role": "system",
            "content": """Classify the user message as either:
            - 'emotional': if it asks for emotional support, therapy, deals with feelings, 
              mental health, relationships, grief, anxiety, or personal struggles.
            - 'logical': if it asks for facts, information, logical analysis, or practical 
              problem-solving like math, code, science, or planning.

            Respond with only the classification."""
        },
        {"role": "user", "content": last_message.content}
    ])

    return {"message_type": result.message_type}


def router(state: State):
    message_type = state.get("message_type", "logical")
    if message_type == "emotional":
        return {"next": "therapist"}

    return {"next": "logical"}


def therapist_agent(state: State):
    last_message = state["messages"][-1]

    reply = llm.invoke([
        {
            "role": "system",
            "content": """You are a warm, empathetic therapist.
            Listen carefully to the user's feelings.
            Validate their emotions before offering any advice.
            Use phrases like 'I hear you', 'That sounds really tough'.
            Never dismiss their feelings or jump straight to solutions.
            Keep responses short and human — 2-3 sentences max."""
        },
        {"role": "user", "content": last_message.content}
    ])


    return {"messages": [{"role": "assistant", "content": reply.content}]}


def logical_agent(state: State):
    last_message = state["messages"][-1]

    result =([
        {
            "role": "system",
            "content": """You are a precise, analytical assistant.
            Give clear, factual, and well-structured answers.
            If it's a math or code problem, show the solution step by step.
            Be direct — no fluff, no unnecessary empathy.
            Keep responses concise and actionable."""
        },
        {"role": "user", "content": last_message.content}
    ])
    reply = llm.invoke(result)

    return {"messages": [{"role": "assistant", "content": reply.content}]}


graph_builder = StateGraph(State)
graph_builder.add_node("classifier", classify_message)  # fix: was missing
graph_builder.add_node("router", router)  # fix: removed ()
graph_builder.add_node("logical", logical_agent)  # fix: removed ()
graph_builder.add_node("therapist", therapist_agent)  # fix: removed ()

graph_builder.add_edge(START, "classifier")
graph_builder.add_edge("classifier", "router")

graph_builder.add_conditional_edges(
    "router",
    lambda state: state.get("next"),
    {"therapist": "therapist", "logical": "logical"}
)

graph_builder.add_edge("therapist", END)
graph_builder.add_edge("logical", END)

graph = graph_builder.compile()


def run_chatbot():
    state = {"messages": [], "message_type": None}  # fix: "message" -> "messages"

    while True:
        user_input = input("Message: ")
        if user_input == "exit":
            print("Bye")
            break

        # fix: these three blocks were outside the loop
        state["messages"] = state.get("messages", []) + [
            {"role": "user", "content": user_input}
        ]

        state = graph.invoke(state)
        if state.get("messages"):
            last_message = state["messages"][-1]
            print(f"Assistant: {last_message.content}")


if __name__ == "__main__":
    run_chatbot()




