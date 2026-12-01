# Local AI Research Assistant - Project Brief

## Existing capabilities
- A Python workflow can read explicitly permitted local files.
- Model inference is provided by a local Ollama service.
- A human must approve reports before they are committed.
- Audit records must capture source file hashes.

## Research goals
- Integrate text analysis and image analysis without sending data to a cloud API.
- Evaluate the vision model against independent shape/color labels.
- Keep untrusted model output separate from verified source information.
- Compare models with consistent datasets and explicit failure reporting.

## Restrictions
- Only approved filenames inside dedicated input directories can be read.
- Model output must not execute commands or write arbitrary files.
- Report approvals must fail if inputs or drafts change.
