# AI Research Lab — Lesson 10: Integrated Local Multimodal Research Agent

A standalone local multimodal agent combining **human-gated document research** (Lesson 8) with **local vision-language inference** (Lesson 9). Runs a local text model (`qwen2.5:1.5b`) and a local vision model (`qwen2.5vl:3b`) sequentially via Ollama (`127.0.0.1:11434`), validates JSON outputs, checks source and draft SHA-256 hashes in SQLite, and requires explicit human approval before publishing Markdown reports.

> See [README_LESSON_10.md](README_LESSON_10.md) for the complete architecture diagram, exercises, and diagnostic instructions.

## Key Features

- **Sequential Low-VRAM Multimodal Pipeline (`multimodal_agent.py`)**: Executes text and vision Ollama requests sequentially with `keep_alive: "0"` so the two models do not compete for 6 GB VRAM.
- **Mock & Ollama Modes**: Supports fully offline deterministic `--provider mock` pipeline testing as well as live `--provider ollama` runs.
- **Human-in-the-Loop Approval & Rejection**: Commands `init`, `run`, `review`, `approve`, `reject`, and `status` track state in `workspace/agent_state.sqlite3`, verify source/draft SHA-256 integrity, and refuse approval if inputs or drafts were tampered with.
- **Failure Diagnostics (`diagnose_scene.py`)**: Inspects saved prediction JSON files against `ground_truth.json` without re-calling Ollama, showing predicted vs. expected labels, precision/recall/F1, and raw model output.
- **Automated Tests (`tests/test_agent.py`)**: 11 offline unit tests verifying safety boundaries, scoring, hashing, and workflow transitions.

## Project Structure

```text
.
├── multimodal_agent.py     # Integrated text+vision CLI agent with SQLite audit log
├── diagnose_scene.py       # Offline prediction vs. ground-truth diagnostic tool
├── samples/
│   ├── ground_truth.json   # Reference scene labels
│   ├── docs/               # Sample project brief
│   └── images/             # Sample PNG scenes (scene_01..03)
├── tests/
│   └── test_agent.py       # 11 offline unit tests
├── requirements.txt        # Pillow>=10,<13
├── README_LESSON_10.md     # Full Lesson 10 lab manual
└── .gitignore
```

## Setup & Offline Tests

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Usage

### Mock Pipeline Test (Offline)

```powershell
.\.venv\Scripts\python.exe multimodal_agent.py init
.\.venv\Scripts\python.exe multimodal_agent.py run --provider mock --task "Assess the local multimodal AI research project"
.\.venv\Scripts\python.exe multimodal_agent.py review --id YOUR_ID
.\.venv\Scripts\python.exe multimodal_agent.py approve --id YOUR_ID
```

### Live Local Ollama Run

```powershell
ollama pull qwen2.5:1.5b
ollama pull qwen2.5vl:3b
.\.venv\Scripts\python.exe multimodal_agent.py run --provider ollama --text-model qwen2.5:1.5b --vision-model qwen2.5vl:3b --image scene_03.png --task "Review existing capabilities, identify risks, and describe the image"
```

### Diagnose a Saved Vision Prediction

```powershell
.\.venv\Scripts\python.exe diagnose_scene.py --prediction "path\to\scene_03.qwen2_5vl_3b.json" --truth "samples\ground_truth.json"
```

## Limitations

- All model outputs are treated as untrusted drafts; a syntactically valid JSON response can still be factually wrong.
- SQLite state and workspace drafts are unencrypted on disk; keep sensitive data out of `workspace/`.
