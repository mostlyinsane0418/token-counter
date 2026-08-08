# token-counter
token efficient prompt for usage

## Configuration

Both secrets are required. Locally, put them in `.streamlit/secrets.toml` (gitignored);
on Streamlit Community Cloud, set them in the app's Secrets settings.

```toml
GROQ_API_KEY = "your-groq-api-key"
APP_PASSWORD = "a-long-random-password"
```

`APP_PASSWORD` gates the whole app so a public deployment can't spend your Groq quota.

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
```
