# 📓 My Notebook (NotebookLM-style app)

Upload PDFs, Word docs or text files, then chat with them and get summaries,
study guides, FAQs and briefings — with source citations.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Push this folder to a GitHub repo.
2. Go to https://share.streamlit.io → **New app** → pick the repo, branch `main`, file `app.py`.
3. In **Advanced settings → Secrets**, add:
   ```
   GEMINI_API_KEY = "your-key"
   ```
4. Deploy.

Free Gemini key: https://aistudio.google.com/apikey
