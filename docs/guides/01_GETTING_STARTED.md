# Getting Started

## 1. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Configure environment variables

```bash
cp .env.example .env
```

Add the provider keys you plan to use.

## 3. Run the CLI

```bash
python -m src.main "Describe the benefits of a multi-agent debate workflow."
```

## 4. Run the web interface

```bash
uvicorn src.web.api:app --reload
```

## 5. Run tests

```bash
pytest tests -v
```
