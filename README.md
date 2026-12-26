<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/MOHAMMED-GHANIM-SIDDIQUI/MOHAMMED-GHANIM-SIDDIQUI/main/assets/gencap-dark.svg"><img src="https://raw.githubusercontent.com/MOHAMMED-GHANIM-SIDDIQUI/MOHAMMED-GHANIM-SIDDIQUI/main/assets/gencap-light.svg" width="100%" alt="Image captioning"></picture>

# GEN AI Image Captioning Prototype

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Image%20Captioning-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Prototype-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)

This repository is an early Streamlit prototype for image caption generation with Keras model artifacts. It is kept as a learning project and should be treated as a model-artifact wrapper rather than a complete trained-model repository.

## Current Status

The code expects model artifacts in a local `models/` directory:

```text
models/model.keras
models/feature_extractor.keras
models/tokenizer.pkl
```

Those files are not currently committed in this repository. If you want a runnable version with committed artifacts, use or compare against the `gen-ai-captioning` repository.

## Improvements Included

- Added explicit model-artifact checks.
- Moved model paths into a `models/` directory contract.
- Cached model and tokenizer loading with `st.cache_resource`.
- Added safe error messages instead of failing with unclear file-not-found traces.
- Reduced the dependency file to direct runtime dependencies.
- Added `.gitignore` and professional setup documentation.
- Split the prototype into a `src/` package with testable artifact checks.
- Added pytest coverage and GitHub Actions CI.

## Architecture

```mermaid
flowchart LR
    A["Uploaded image"] --> B["Image preprocessing"]
    B --> C["Feature extractor"]
    C --> D["Caption model"]
    E["Tokenizer"] --> D
    D --> F["Generated caption"]
    F --> G["Streamlit UI"]
```

## Quick Start

```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
streamlit run main.py
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

## Project Structure

```text
GEN_AI/
|-- main.py
|-- requirements.txt
|-- README.md
|-- src/
|   `-- image_captioning_prototype/
|       |-- app.py
|       |-- captioner.py
|       `-- config.py
|-- tests/
|   `-- test_artifacts.py
`-- .github/workflows/ci.yml
```

## Development Workflow

```bash
set PYTHONPATH=src
pytest -q
python -m compileall main.py src
```

On macOS/Linux:

```bash
export PYTHONPATH=src
```

## Usage

1. Add the required model artifacts to `models/`.
2. Run the Streamlit app.
3. Upload a JPG, JPEG, or PNG image.
4. Review the generated caption.

## Security Notes

- `tokenizer.pkl` is a pickle file. Only load it from a trusted training workflow.
- Do not commit private datasets, credentials, or oversized local environments.
- For production, store large model artifacts in GitHub Releases, Git LFS, or cloud object storage.

## Roadmap

- Add reproducible training notebook cleanup
- Add sample image and expected output
- Add model card and evaluation metrics
- Move large artifacts outside Git history if they are added later

## License

No license file is currently included. Add a license before reusing or distributing this project.
