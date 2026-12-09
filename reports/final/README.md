# Inclination Score

## Summary

Inclination Score is a decision-support prototype for sales managers and representatives. It
scores conversation prefixes, highlights potential turning points, ranks leads and summarizes
associations between sales moves and later score changes. Its React workspace also supports
analyzing new chats and a Live demo. Scores are not guarantees of purchase, and suggested moves
are not proven causes of an outcome. See the [final report](report.md) for results and limitations.

**Project repository:** <https://github.com/tbdestroyer/NLP_Project>

## Live URL

Run the app locally and open
<http://localhost:5173> (or the URL printed by Vite if that port is in use).

## Setup

All platforms require Git, [uv](https://docs.astral.sh/uv/), and
[Node.js](https://nodejs.org/) 18 or newer. macOS and Linux also require GNU Make. The setup
command creates a Python 3.11 environment.

For the data and models, choose **one** option in the instructions below:

- **Team outputs:** Download `inclination_outputs.zip` from the
  [shared folder](https://drive.google.com/drive/folders/18_RGAzMZ3eU5PQW7AC44bEmEd5HF3HwF)
  and extract it inside `inclination_score` so that it creates `inclination_score/outputs`.
  Folder access may require permission. Do not run training or export afterward unless you
  intend to replace the team's results.
- **Build v1 outputs:** Download `train.json`, `dev.json` and `test.json` from the
  [Craigslist CodaLab worksheet](https://worksheets.codalab.org/worksheets/0x453913e76b65495d8b9730d41c7e0a0c/)
  and save them in `inclination_score/data/raw/craigslist`. The pipeline downloads the other
  datasets, trains v1, exports results and evaluates them. V3 requires separate training.

### Windows

1. In PowerShell, clone the repository and set up Python:

   ```powershell
   git clone https://github.com/tbdestroyer/NLP_Project.git
   cd NLP_Project\inclination_score
   .\make.ps1 setup
   ```

2. After extracting the **team outputs**, install their matching scikit-learn version:

   ```powershell
   uv pip install --python .venv\Scripts\python.exe scikit-learn==1.9.1
   ```

   Alternatively, after saving the Craigslist files, **build v1 outputs**:

   ```powershell
   .\make.ps1 all
   ```

3. Start the API from `inclination_score`:

   ```powershell
   .\make.ps1 api
   ```

4. Open a second PowerShell terminal at the repository root:

   ```powershell
   cd web
   npm install
   npm run dev
   ```

### macOS

1. In Terminal, clone the repository and set up Python:

   ```bash
   git clone https://github.com/tbdestroyer/NLP_Project.git
   cd NLP_Project/inclination_score
   make setup
   ```

2. After extracting the **team outputs**, install their matching scikit-learn version:

   ```bash
   uv pip install --python .venv/bin/python scikit-learn==1.9.1
   ```

   Alternatively, after saving the Craigslist files, **build v1 outputs**:

   ```bash
   make all
   ```

3. Start the API from `inclination_score`:

   ```bash
   make api
   ```

4. Open a second terminal at the repository root:

   ```bash
   cd web
   npm install
   npm run dev
   ```

### Linux

1. In a terminal, clone the repository and set up Python:

   ```bash
   git clone https://github.com/tbdestroyer/NLP_Project.git
   cd NLP_Project/inclination_score
   make setup
   ```

2. After extracting the **team outputs**, install their matching scikit-learn version:

   ```bash
   uv pip install --python .venv/bin/python scikit-learn==1.9.1
   ```

   Alternatively, after saving the Craigslist files, **build v1 outputs**:

   ```bash
   make all
   ```

3. Start the API from `inclination_score`:

   ```bash
   make api
   ```

4. Open a second terminal at the repository root:

   ```bash
   cd web
   npm install
   npm run dev
   ```

### Open the app and optional features

On all platforms, open the URL printed by Vite and keep both terminals running. Typed Live mode
and the demo work without speech transcription.

For microphone transcription or v3, install the optional dependencies from `inclination_score`:

```powershell
# Windows
uv pip install --python .venv\Scripts\python.exe -r requirements-ml.txt
```

```bash
# macOS or Linux
uv pip install --python .venv/bin/python -r requirements-ml.txt
```

The shared v3 models may require the versions used to save them: `torch==2.14.1` and
`transformers==5.20.2`. To build v3 models instead, run `.\make.ps1 train-v3`,
`.\make.ps1 export` and `.\make.ps1 eval` on Windows, or `make train-v3`, `make export` and
`make eval` on macOS/Linux. These commands overwrite exported results. GPU acceleration and a
compatible PyTorch build are recommended for v3; Whisper can also run on CPU.
