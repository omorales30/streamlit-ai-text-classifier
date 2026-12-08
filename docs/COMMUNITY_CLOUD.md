# Community Cloud preparation — not deployed

These are future deployment details, not a claim of deployment or an instruction to change repository visibility. Deployment requires separate authorization.

- Repository: `omorales30/streamlit-ai-text-classifier`
- Branch: `main` after it is created and reviewed
- Main file: `app.py`
- Python: 3.12 selected in advanced settings
- Dependencies: root `requirements.txt`; clean Linux installation tested on Python 3.12
- Secrets: none required for the synthetic demonstration

Streamlit Community Cloud runs on Linux and reads Python dependencies from a recognized requirements file. Consult https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies and https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy for current settings.

If authorized later, connect the reviewed repository, choose the branch and file above, select Python in advanced settings and deploy. Verify the actual URL from a signed-out session and add only a verified link. The travel assistant accepts user-supplied provider keys at runtime; no author's API key is needed for its demo. Never place private audit reports or keys in the repository.
