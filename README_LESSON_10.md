# AI Research Lab — Lesson 10: Integrated Local Multimodal Research Agent

## Goal

Combine Lesson 8's review-and-approve workflow with Lesson 9's vision-language inference. In this **standalone** lab, a local image model and a local text model run sequentially; all outputs become an untrusted draft for human review. The lab does not edit your Lesson 8 or Lesson 9 folders.

**Tested locally:** 11 automated Python tests passed and a mock agent run was successfully reviewed and approved in a test workspace. **Not tested here:** live Ollama inference on Windows or your exact NVIDIA RTX 3050. Run the real-model steps on your computer and inspect the output.

Hardware target: RTX 3050 6GB, 16GB RAM, Windows. Python 3.10 or newer.

## What it does

```
Sample text (read-only)       Local image (read-only)
          |                            |
          v                            v
qwen2.5:1.5b via Ollama    qwen2.5vl:3b via Ollama
          |                            |
          +------------+---------------+
                       |
                       v
            Validate JSON outputs
                       |
                       v
             Score sample labels
                       |
                       v
              Draft + SQLite log
                       |
                       v
               Human inspection
                       |
                       v
          Hash-check source + draft
                       |
                       v
                 Approved report
```

- Only local `127.0.0.1:11434/api/chat` requests are made during inference.
- The API uses non-streaming JSON responses and base64-encoded image data.
- `keep_alive: "0"` asks Ollama to unload the current model after each request, reducing the chance of the two models competing for 6GB VRAM. This may increase loading time.
- The model cannot request terminal execution, arbitrary files, or approval.
- A SQLite audit tracks draft creation, review, and approval/rejection.
- Sources and drafts are SHA-256 checked before approval. The simple lab is **not** a security-audited production system.

## 1. Setup (PowerShell in extracted project folder)

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Expected: `Ran 11 tests` and `OK` (symlink test may skip depending on Windows privileges).

## 2. Initialize and run a MOCK workflow

```powershell
.\.venv\Scripts\python.exe multimodal_agent.py init
.\.venv\Scripts\python.exe multimodal_agent.py run --provider mock --task "Assess the local multimodal AI research project"
```

The command prints an ID such as `RUN ID: a1b2c3d4e5f6`. **Copy your actual ID.**

Mock mode returns labels from the included ground truth and canned source-summary content. A mock F1 of 1.0 only verifies the scoring pipeline; it is **not** a measured vision-model result.

Review and approve the draft (only after checking it):

```powershell
.\.venv\Scripts\python.exe multimodal_agent.py review --id YOUR_ID
.\.venv\Scripts\python.exe multimodal_agent.py approve --id YOUR_ID
.\.venv\Scripts\python.exe multimodal_agent.py status --id YOUR_ID
```

Or reject an unsuitable draft instead of approving:

```powershell
.\.venv\Scripts\python.exe multimodal_agent.py reject --id YOUR_ID
```

`review` does not automatically approve anything. Approved reports are saved in `workspace/reports/<id>.md`.

## 3. Run with your two REAL Ollama models

You already downloaded these during Lessons 8–9. Verify availability using:

```powershell
ollama list
```

If needed:

```powershell
ollama pull qwen2.5:1.5b
ollama pull qwen2.5vl:3b
```

Start Ollama if it is not already running. Do not start a second Ollama service if one exists.

```powershell
.\.venv\Scripts\python.exe multimodal_agent.py run --provider ollama --text-model qwen2.5:1.5b --vision-model qwen2.5vl:3b --image scene_03.png --task "Review existing capabilities, identify risks, and describe the image"
```

The command saves a draft report containing source hashes, image inventory, per-scene precision/recall/F1 against independent known labels, and document findings. If the local model emits invalid JSON, the run fails rather than treating malformed data as valid. Try again after checking the models; don't edit the locked sample labels merely to improve a result.

Review actual model output:

```powershell
.\.venv\Scripts\python.exe multimodal_agent.py review --id YOUR_NEW_ID
```

If it is supported by the source material, approve it:

```powershell
.\.venv\Scripts\python.exe multimodal_agent.py approve --id YOUR_NEW_ID
```

Otherwise reject, document the error, and make a new run. Treat both text and vision output as **untrusted predictions**. Even if a model's answer is syntactically valid, it can still be wrong.

## 4. Diagnose your Lesson 9 failure on scene_03.png

In your Lesson 9 terminal, `scene_01.png` and `scene_02.png` scored F1=1.0 but `scene_03.png` scored F1=0.0. An `ok` status only confirms that the output was parsable, not visually correct.

From **this Lesson 10 folder**, invoke the diagnostic script with **absolute paths** to the saved Lesson 9 files. Example structure:

```powershell
.\.venv\Scripts\python.exe diagnose_scene.py --prediction "C:\PATH\TO\AI_Research_Lab_Lesson_9_Multimodal\results\scene_03.qwen2_5vl_3b.json" --truth "C:\PATH\TO\AI_Research_Lab_Lesson_9_Multimodal\ground_truth.json"
```

It displays predicted labels, expected labels, precision, recall, F1, and the raw model response; it **does not** call Ollama again.

The reference labels for scene 03 are `orange triangle`, `green square`, `blue circle`. Do not assume why the model failed until you inspect the saved predicted labels. This small example does not establish general visual accuracy.

## 5. Output directory

```
workspace/
  input/project_brief.md
  images/scene_01.png
  images/scene_02.png
  images/scene_03.png
  agent_state.sqlite3
  drafts/<id>.json
  reports/<id>.md    <-- only after approval
```

The SQLite events table records timestamps and state changes. Images are hashed, not stored again in draft JSON. Change or delete a source after creating a draft and approval will be refused. The same goes for modifying a draft. No training occurs in this lesson.

## 6. Research challenges

- Compare the two image models on a larger *independently labeled* dataset before selecting a preferred system.
- Use at least 30-100 varied labeled images, held out from any prompt tuning. Synthetic shapes are useful for debugging but not a surrogate for real photographs.
- Record model version/digest, GPU memory, warm and cold latency, precision, recall, F1, and example-level errors.
- Improve evidence attribution: have each document finding include a verified source quote or location and validate this against the input.
- Add explicit user confirmation for riskier actions if expanding the system beyond read-only tools.

## Limitations

The model is prompted for color/shape inventories, not arbitrary object detection or identification of people. The report's source facts are not independently verified by this code. Running both models in sequence may be slow due to reloads. SQLite logging, file hashes and path checks are educational controls, not a guarantee against local adversaries or all race conditions.

## References

- Ollama chat API: https://docs.ollama.com/api/chat
- Ollama vision API: https://docs.ollama.com/capabilities/vision
