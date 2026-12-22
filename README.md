# RNN language model demo

A web page that runs a small RNN language model, shows the probabilities behind each token, and draws the
network as it generates. The model runs in NumPy, so it fits within Vercel's size limit for Python apps.

**The model code and weights are not in this repository.** `backend/model.py`, `backend/network.py` and
`backend/model/` are kept private, so this repository can't run on its own. It holds the page, the API
layer, the tests and the deployment settings.

## Layout

- `public/`: the page. Vercel serves these files to anyone.
- `backend/app.py`: the API. `POST /api/story` writes a story; `GET /api/network` describes the network.
- `backend/model.py`, `backend/network.py`, `backend/model/`: private, not included.
- `vercel.json`, `pyproject.toml`, `uv.lock`: Vercel settings and dependency versions.

## Run it locally (with the private files in place)

    python3.13 -m venv .venv && .venv/bin/pip install -e ".[dev]"
    .venv/bin/uvicorn backend.app:app --port 8001

Open http://localhost:8001. Tests: `.venv/bin/python -m pytest`

## Deploy

Deploy with the Vercel command-line tool from a folder that has the private files. It uploads everything
except what `.vercelignore` lists; `.gitignore` doesn't apply, so the private files reach Vercel but never
GitHub. Builds from git pushes are turned off in `vercel.json`, because the repository alone can't build.

1. `npm install -g vercel`, then `vercel login`.
2. `vercel` creates a preview; `vercel --prod` publishes it.
3. In the Vercel dashboard, open the project's Firewall and add a rate limit rule: path starts with `/api/`,
   counted by IP address, 30 requests per 60 seconds. The limit in the code is only a backstop, because Vercel
   can run several copies of the app.
4. Confirm the server files can't be downloaded. Every line should say 404:

       for f in backend/model.py backend/app.py backend/network.py backend/model/weights.npz \
                backend/model/tokenizer.json pyproject.toml vercel.json uv.lock; do
         curl -s -o /dev/null -w "$f %{http_code}\n" https://YOUR-SITE.vercel.app/$f
       done
