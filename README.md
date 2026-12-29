# Ask the files

Ask a question in plain words and get an answer taken from your own documents.

<img src=".github/assets/poster.svg" width="100%" alt="Ask the files. Ask a question in plain words and get an answer taken from your own documents. The documents are cut into small pieces. The pieces closest to the question are found, then sorted again. The answer is written from those pieces only.">

## How it works

1. The documents are cut into small pieces.
2. The pieces closest to the question are found, then sorted again.
3. The answer is written from those pieces only.

## What is inside

- Reads several file formats
- Search with bge-m3 vectors in Chroma, second sort with FlashRank
- Command line, Streamlit page and web interface
- Evaluation script

## Good to know

You need a key for the language model. The default is GLM-4 Flash.

## Run it

```bash
pip install -r search_engine/requirements.txt
python search_engine/main.py --help

# web interface
npm install
npm run dev        # http://localhost:3000
```

These commands come from the project files. They have not been tested again for this page.

## Built with

Python, LangChain, Chroma, FlashRank, Next.js.

## Licence

See [LICENSE](LICENSE).

---

Made by [Selma Haci](https://github.com/selmahacii).
