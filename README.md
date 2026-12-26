<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/MOHAMMED-GHANIM-SIDDIQUI/MOHAMMED-GHANIM-SIDDIQUI/main/assets/gencap-dark.svg"><img src="https://raw.githubusercontent.com/MOHAMMED-GHANIM-SIDDIQUI/MOHAMMED-GHANIM-SIDDIQUI/main/assets/gencap-light.svg" width="100%" alt="Image Captioning. An early CNN and LSTM captioning model."></picture>

# Image Captioning Prototype

An early Streamlit prototype for generating image captions with a Keras model. The trained model files are not included in this repository. A version that includes them is available in [gen-ai-captioning](https://github.com/MOHAMMED-GHANIM-SIDDIQUI/gen-ai-captioning).

The app expects these files:

```text
models/model.keras
models/feature_extractor.keras
models/tokenizer.pkl
```

## How it works

```mermaid
flowchart LR
    A["Uploaded image"] --> B["Image preprocessing"]
    B --> C["Feature extractor"]
    C --> D["Caption model"]
    E["Tokenizer"] --> D
    D --> F["Generated caption"]
    F --> G["Streamlit UI"]
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run main.py
```

To run the tests, set `PYTHONPATH=src` and run `pytest -q`.

## Project structure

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
