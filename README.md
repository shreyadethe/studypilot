# StudyPilot

An agentic AI study buddy that plans, tests and adapts to a student's progress.
Built for HackWithUs India 2026 (Agentic AI track) by Team Alpha One.

## Run on your laptop
1. Install Python 3.10 or newer.
2. Install packages:  `pip install -r requirements.txt`
3. Set your API key:
   - Windows (PowerShell):  `$env:GEMINI_API_KEY="your-key"`
   - Mac/Linux:  `export GEMINI_API_KEY="your-key"`
4. Start the app:  `streamlit run app.py`

## Deploy (Streamlit Community Cloud)
1. Push this folder to a GitHub repo.
2. On share.streamlit.io, create an app from the repo, main file `app.py`.
3. In the app's Settings > Secrets, add:  `GEMINI_API_KEY = "your-key"`

Never put your API key in the code or in GitHub.
