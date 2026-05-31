# Dual-Agent Chatbot

A LangGraph-powered chatbot that routes messages to specialized AI agents based on emotional vs. logical classification. Built with Claude Sonnet 4.5.

## How it works

1. **Classify** — incoming messages are classified as `emotional` or `logical`
2. **Route** — the router sends the message to the appropriate agent
3. **Respond** — the therapist agent handles emotional support; the logical agent handles analytical/factual questions

```
START → classifier → router → therapist  → END
                            ↘ logical    → END
```

## Setup

**Prerequisites:** Python >=3.12, an Anthropic API key

```bash
# Install dependencies
uv sync

# Configure your API key
echo "ANTHROPIC_API_KEY=your-key-here" > .env
```

## Usage

```bash
python main.py
```

Type any message at the prompt. Type `exit` to quit.

**Example interactions:**

| Input | Routed to |
|-------|-----------|
| "I'm feeling overwhelmed at work" | Therapist agent |
| "How do I sort a list in Python?" | Logical agent |
| "I'm scared about my health results" | Therapist agent |
| "What's the time complexity of quicksort?" | Logical agent |

## Stack

| Library | Purpose |
|---------|---------|
| `langgraph` | State graph workflow |
| `langchain[anthropic]` | LLM integration |
| `python-dotenv` | Environment variable loading |
| `pydantic` | Structured output for classification |

Model: `claude-sonnet-4-5`
