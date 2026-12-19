# Pyhton

My Python practice projects. Everything so far is in the [`Claude/`](Claude) folder, which has small projects for learning to build with LLM APIs: chat basics, prompt evaluation, tool use, RAG, and a terminal chat app that uses the Model Context Protocol (MCP).

Everything runs on Google's Gemini API with a free key from [Google AI Studio](https://aistudio.google.com/apikey). The names say Claude, but the only Anthropic code is [`core/claude.py`](Claude/cli_project-nyyqxfy9/core/claude.py), and `main.py` doesn't use it.

## Files

| File | What it does |
| --- | --- |
| [`Claude.py`](Claude/Claude.py) | Gemini chat helpers, a short demo, and a generator for AWS test tasks |
| [`Evals.py`](Claude/Evals.py) | Grades a meal-plan prompt on 3 test cases, then a tool-use demo that tells the time |
| [`Evals_aws.py`](Claude/Evals_aws.py) | Grades answers to AWS coding tasks with the model and a syntax check |
| [`RAG.py`](Claude/RAG.py) | Chunks Apple's 2026 10-K, embeds it with Voyage AI, and searches it |
| [`dataset.json`](Claude/dataset.json), [`meal_dataset.json`](Claude/meal_dataset.json) | Test cases for the two evals |
| [`embeddings_cache.json`](Claude/embeddings_cache.json) | Saved embeddings, so `RAG.py` never pays for the same chunk twice |
| [`cli_project-nyyqxfy9/`](Claude/cli_project-nyyqxfy9) | The MCP chat app |

## Setup

```
cd Claude
pip install google-genai python-dotenv voyageai pypdf numpy
```

Put your keys in a `.env` file in `Claude/` (it's in `.gitignore`):

```
GEMINI_API_KEY=...
VOYAGE_API_KEY=...   # only RAG.py needs this
```

## Working on the free Gemini tier

The free tier limits how many requests you can send per minute and per day. When `gemini-flash-latest` runs out of quota (error 429) or is overloaded (error 503), `Claude.py` retries with `gemini-flash-lite-latest`. That fallback was needed in the `Evals.py` run below: the main model hit its limit 6 times and the lite model answered instead.

Voyage's free tier is tighter (3 requests and 10,000 tokens a minute), so `RAG.py` sends small batches 21 seconds apart and saves every embedding to disk.

## Results

From a run on 19 December 2026.

- `Claude.py` demo: the math-tutor system prompt held. The model refused "Define quantum computing in one sentence" as off-topic, then solved 5x + 3 = 2 step by step (x = -1/5).
- `Evals.py`: all 3 meal plans scored 10/10. A perfect score on every case means the grader is too easy, so the grading prompt is the next thing to tighten.
- `Evals.py` tool use: asked for the exact time, the model called `get_current_datetime("%H:%M:%S")` and answered 20:37:31.
- `Evals_aws.py`: averaged 9.7/10 over 3 tasks, and all 3 answers passed the syntax check. The IAM policy and the EC2 instance ID regex scored 10. The S3 ARN regex scored 9 because it only matches the standard `aws` partition (not `aws-cn` or `aws-us-gov`) and doesn't check bucket naming rules.
- `RAG.py`: the 433,878-character report splits into 3,338 chunks by character, 521 by sentence, or 542 by section. All 542 section embeddings came from the cache. For "What did Apple do last year?", the closest chunk was the empty "Item 6. [Reserved]" (cosine distance 0.478), ahead of "Item 1. Business" (0.498). Near-empty sections rank too high, so they should be filtered out before embedding.

## MCP chat app

`main.py` starts `mcp_server.py`, which holds six sample documents in memory and offers two tools (`read_doc_contents`, `edit_doc_contents`), two resources (the document list and one document's text) and two prompts (`format`, `summarize`). The model calls those tools through MCP, and `core/chat.py` keeps looping until it answers in text.

```
cd Claude/cli_project-nyyqxfy9
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
cp .env.example .env    # set GEMINI_API_KEY and GEMINI_MODEL, keep USE_UV=0
python main.py
```

Type `@deposition.md` to put a document in your question, or `/summarize report.pdf` to run a server prompt. Edits last only until the app closes.

## Fixes made

- "No module named 'mcp'": VS Code was using Anaconda's Python instead of the project's `.venv`. The `.vscode` settings now point the editor, debugger and Code Runner at the venv, and `main.py` starts the server with `sys.executable` instead of a bare `python`.
- `core/claude.py`: `stop_sequences` no longer defaults to a shared list, `temperature` is left out when extended thinking is on (the API requires 1.0), and `max_tokens` is a parameter that must stay above `thinking_budget`.
- `.gitignore` files keep `.env`, `.venv/` and caches out of the repo, and `.env.example` lists the variables with blank values.
- Tidied indentation in `mcp_client.py`, blank lines and trailing spaces in several files, and the placeholder description in `pyproject.toml`. Deleted the empty `MCP.py`.
