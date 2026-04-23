# geo-absa-vu

Aspect-Based Sentiment Analysis (ABSA) for generative texts.

## Setup

```bash
uv sync
```

## Usage

Scripts are standalone — run them directly:

```bash
uv run run_aspect_extraction.py
```

## Structure

- `run_aspect_extraction.py` — entry point for aspect extraction
- `src/` — models, prompts, processing logic
- `notebooks/` — exploratory analysis
- `paths.py` — shared path constants
