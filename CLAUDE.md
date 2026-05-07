# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Common Commands

### Development & Launch
- **Launch Application**: `python launch.py` (Starts Ollama if needed, launches the FastAPI server, and opens the UI).
- **Manual API Start**: `python -m uvicorn kora_api:app --host 127.0.0.1 --port 8000`

### Testing
- **Full Pipeline Integration Tests**: `python test_pipeline.py` (Tests the entire flow from Sanitizer $\rightarrow$ Profiler $\rightarrow$ QualityCouncil $\rightarrow$ PrivacyGuardian $\rightarrow$ Reporter $\rightarrow$ Exporter).
- **Regression Suite**: `python run_tests.py` (Focuses on specific edge cases, fuzzy matching, and schema integrity).

### Frontend
- **Install Dependencies**: `cd kora-ui && npm install`
- **Run Dev Server**: `cd kora-ui && npm run dev`
- **Build**: `cd kora-ui && npm run build`

## Architecture Overview

KoraAI is a "Golden Data Foundry" designed to analyze real datasets and generate high-fidelity, privacy-preserving synthetic data.

### Core Pipeline Flow
1.  **`sanitizer.py` (DataSanitizer)**: Cleans input data, handles outliers, and drops dead columns.
2.  **`profiler.py` (SmartProfiler)**: Analyzes datasets to create a `data_profile.json`. Supports both flat CSVs and relational multi-table structures (calculating DAGs for generation order).
3.  **`foundry.py` (GoldenFoundry)**: The core engine. It uses LLMs (via Ollama or GPU/Unsloth) to generate synthetic records based on the profile. It implements hybrid column batching to handle wide tables.
4.  **`quality_council.py` (QualityCouncil)**: Verifies the generated data against the original profile (checking schema, distributions, and correlations).
5.  **`privacy_guardian.py` (PrivacyGuardian)**: Ensures synthetic data does not leak real information (calculating privacy scores and exact matches).
6.  **`kora_reporter.py` (KoraReporter)**: Generates a "Golden Data Certificate" in HTML format.
7.  **`kora_exporter.py` (KoraExporter)**: Exports final data to multiple formats (CSV, JSONL, Parquet, Excel, SQL).

### Key Components
- **API Layer**: `kora_api.py` provides a FastAPI interface for the frontend.
- **Configuration**: `kora_config.py` manages inference engines (Ollama vs. GPU), model settings, and system thresholds.
- **Frontend**: A React-based UI located in `kora-ui/`.

### Data Models
- **`data_profile.json`**: The central artifact describing the statistical properties of the source data.
- **Relational Support**: The system supports foreign key relationships and ensures parent tables are generated before child tables.
