# Groq Tool Agent

A command-line AI agent that can search the web with Tavily or calculate basic arithmetic expressions using Groq function calling.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Add valid keys to `.env`:

- `GROQ_API_KEY`
- `TAVILY_API_KEY`

## Run

```bash
python main.py "What is 25 * 18?"
python main.py "What is the latest Python release?"
```

Or run interactively:

```bash
python main.py
```

The implementation also accepts the misspelled `TABILY_API_KEY` for backward compatibility, but `TAVILY_API_KEY` is the standard name.
