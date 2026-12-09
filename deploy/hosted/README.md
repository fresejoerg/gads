# Hosted GADS (`gads.frese.ai`)

Plan and reasoning: `approach_docs/032_hosted_gads.md`. This folder is the deployment.

```
Browser ──https──▶ Cloudflare (Access login, Tunnel) ──▶ cloudflared ─┬─▶ streamlit :8003  (gads.frese.ai)
                                                                      └─▶ backend   :8001  (gads-api.frese.ai)
backend ──▶ postgres (gads DB) · litellm ──▶ cloud providers / lmstudio-home (Tailscale) · Modal sandboxes
```

| File | What it is |
|---|---|
| `compose.yaml` | The stack: postgres, litellm, backend, streamlit, cloudflared. No published ports. |
| `Dockerfile` (+ `Dockerfile.dockerignore`) | The app image (backend and UI). Code only: no research data, logs or `.env`. |
| `litellm_config.yaml` | **Generated** by `build_litellm_config.py` from `MyLocalStack/config/litellm_config.yaml`. |
| `postgres-init/` | Creates the `gads` and `litellm` databases with separate roles on first start. |
| `.env.example` | Every secret and setting. Copy to `.env` on the VM. |
| `datasets/` | Sample data offered to testers (contents not committed). |
| `local_test.py`, `compose.local-test.yaml`, `Caddyfile.local-test` | Run the whole stack on your machine first (below). |

## 1. Test locally first

Everything except Cloudflare and Tailscale is exercised: the image, compose, Postgres, the
hosted proxy config, token verification, the hosted-mode switches, uploads and a Modal run.
A small Caddy stands in for Cloudflare Access: it serves a locally generated key set and adds a
signed token to every request, and the backend verifies it as in production.

```bash
uv run python deploy/hosted/local_test.py setup      # key, key set, 12 h admin token, env file
C="docker compose -f deploy/hosted/compose.yaml -f deploy/hosted/compose.local-test.yaml \
   --env-file deploy/hosted/local-test/local-test.env"
$C up -d --build
# UI: http://localhost:8103 (you are admin@gads.test)   API: http://localhost:8101
uv run python deploy/hosted/local_test.py token tester1@gads.test   # a second user, for curl
$C down            # add -v to drop the test volumes
```

Model calls go to your **local** LiteLLM proxy with the backend's existing key (the hosted
proxy container starts too, to check its config); sandboxes run on Modal under the app
`gads-sandbox-hosted-test`. Runs cost real (small) money.

## 2. One-time setup

**Cloudflare** (free plan)
1. Add `frese.ai` to Cloudflare and switch the nameservers at Porkbun. Before switching,
   check that Cloudflare imported every existing record (MX, TXT verification records).
2. Zero Trust → Networks → Tunnels: create a tunnel (Docker connector). Copy its token to
   `CF_TUNNEL_TOKEN`. Public hostnames:
   - `gads.frese.ai` → `http://streamlit:8003`
   - `gads-api.frese.ai` → `http://backend:8001`
   Use **single-level** names (`gads-api`, not `api.gads`): the free certificate covers only
   `*.frese.ai`; a second level needs the paid Advanced Certificate Manager. In the newer
   dashboard these are "Published application" routes, and the service URL includes `http://`.
3. Zero Trust → Access → Applications: one self-hosted application covering **both**
   hostnames, policy "Allow" on an email allow-list (inviting a tester = adding an email).
   Copy its **AUD tag** to `GADS_CF_ACCESS_AUD` and the team domain
   (`<team>.cloudflareaccess.com`) to `GADS_CF_ACCESS_TEAM_DOMAIN`.

**VM** (032 suggests Hetzner, ~4 vCPU / 8 GB)
1. Docker Engine + compose plugin; unattended security upgrades.
2. Tailscale on the **host** (`tailscale up --ssh`); firewall: deny all inbound (SSH only
   over Tailscale). On the home machine, LM Studio listens on its tailnet address, and a
   Tailscale ACL lets only the VM reach port 1234. Put the home machine's `tailscale ip -4`
   in `HOME_LMSTUDIO_IP`. Leave it empty to run without `local_model`.
3. `git clone` the repo; `cp deploy/hosted/.env.example deploy/hosted/.env`; fill it in;
   `chmod 600 deploy/hosted/.env`.

## 3. First start

```bash
cd GADS
export GADS_COMMIT=$(git rev-parse --short HEAD)
docker compose -f deploy/hosted/compose.yaml up -d --build postgres litellm
# The backend's proxy key: a virtual key with a daily budget (never the master key).
docker compose -f deploy/hosted/compose.yaml exec litellm python3 -c "
import os, json, urllib.request as u
r = u.Request('http://localhost:4000/key/generate', method='POST',
    headers={'Authorization': 'Bearer ' + os.environ['LITELLM_MASTER_KEY'], 'Content-Type': 'application/json'},
    data=json.dumps({'key_alias': 'gads-backend', 'max_budget': 15, 'budget_duration': '1d',
                     'metadata': {'allowed_passthrough_routes': ['/lmstudio/api/v0/models']}}).encode())
print(json.load(u.urlopen(r))['key'])"
# put the printed key in .env as GADS_PROXY_KEY, then:
docker compose -f deploy/hosted/compose.yaml up -d --build
```

Check: `https://gads.frese.ai` asks for the Access login, then shows GADS with you as admin.
Upload a file, run it on a cloud model, then (machine on) on `local_model`.

## 4. Deploy an update

Code goes from the dev machine straight to the server over Tailscale SSH, so a deploy does
not depend on Codeberg being up. One-time setup:

```bash
# on the server: let a push update the checked-out branch (refused if the tree is dirty)
git -C /opt/GADS config receive.denyCurrentBranch updateInstead
# on the dev machine
git remote add gads root@gads:/opt/GADS
```

Then, per deploy:

```bash
git push origin main && git push gads main          # Codeberg stays the public home
ssh root@gads 'cd /opt/GADS && export GADS_COMMIT=$(git rev-parse --short HEAD) \
  && docker compose -f deploy/hosted/compose.yaml up -d --build'
```

The push only updates the files; nothing restarts until the `compose up`. Never edit files
in `/opt/GADS` by hand: a dirty tree makes the push fail. `git pull` from Codeberg on the
server still works as a fallback (its `origin` is unchanged), and so does `git pull github main`:
Codeberg push-mirrors to `https://github.com/fresejoerg/gads` (remote `github` on the server,
read-only). The mirror only updates when Codeberg is up, so the direct push stays the primary route.

A restart abandons runs in flight (the workflow is an in-process task); deploy when idle.

## 5. Tracing (approach_docs/044)

Runs are traced into the VM's own MLflow (never the home one). Who is traced: the admin's runs;
a tester's only with their opt-in ("Share traces of my runs" in Settings) **and**
`GADS_TRACE_TESTERS=true`. Everything else, follow-ups and key checks included, is sent to the
proxy with `no-log` and no `traceparent`, so no message content is recorded for it.

Enable on a running deployment (a fresh install whose `.env` already has `MLFLOW_DB_PASSWORD` gets the
`mlflow` database from `postgres-init/` and skips the CREATE):

```bash
cd /opt/GADS && export GADS_COMMIT=$(git rev-parse --short HEAD)
C="docker compose -f deploy/hosted/compose.yaml"
# 1. .env: COMPOSE_PROFILES=tracing, MLFLOW_DB_PASSWORD=<random>; let postgres pick it up
$C up -d postgres
$C exec postgres sh -c 'until pg_isready -q -U postgres; do sleep 1; done; psql -U postgres -v ON_ERROR_STOP=1 \
  -c "CREATE ROLE mlflow LOGIN PASSWORD '\''$MLFLOW_DB_PASSWORD'\''" -c "CREATE DATABASE mlflow OWNER mlflow"'
# 2. MLflow and its experiment; put the printed id in .env as GADS_MLFLOW_EXPERIMENT_ID
$C up -d --build mlflow
curl -s -X POST localhost:5000/api/2.0/mlflow/experiments/create -H 'Content-Type: application/json' \
  -d '{"name": "gads-hosted"}'
# 3. message capture on the backend's proxy key (metadata is replaced whole: keep the pass-through)
$C exec litellm python3 -c "
import os, json, urllib.request as u
H = {'Authorization': 'Bearer ' + os.environ['LITELLM_MASTER_KEY'], 'Content-Type': 'application/json'}
keys = json.load(u.urlopen(u.Request('http://localhost:4000/key/list?key_alias=gads-backend&return_full_object=true', headers=H)))['keys']
k = keys[0]['token']
meta = {'allowed_passthrough_routes': ['/lmstudio/api/v0/models'],
        'logging': [{'callback_name': 'otel', 'callback_type': 'success_and_failure', 'callback_vars': {}}]}
u.urlopen(u.Request('http://localhost:4000/key/update', method='POST', headers=H,
                    data=json.dumps({'key': k, 'metadata': meta}).encode())); print('ok')"
# 4. .env: GADS_HOSTED_TRACING=true, GADS_MLFLOW_PUBLIC_URL=http://localhost:5000; then
$C up -d --build
```

Off again: `GADS_HOSTED_TRACING=false` and `compose up -d` (every call then carries `no-log`);
to stop the proxy's timing spans as well, drop `logging` from the key's metadata.

Open MLflow (admin only), either way:

- **`https://mlflow.frese.ai`**: in the Cloudflare dashboard, add the public hostname
  `mlflow.frese.ai` -> `http://mlflow:5000` to the existing tunnel, and an Access application for
  that hostname that allows only the admin's email. In `.env`: `MLFLOW_PUBLIC_HOST=mlflow.frese.ai`
  (MLflow refuses other Host headers) and `GADS_MLFLOW_PUBLIC_URL=https://mlflow.frese.ai` (the
  Run Trace "open" link), then `compose up -d`. MLflow has no per-user permissions: the Access
  app is its only gate, so never add testers to it. Clients outside the VM that log to it need
  an Access service token (`CF-Access-Client-Id` / `CF-Access-Client-Secret` headers); give each
  other app its own experiment.
- **Port-forward**: `ssh -L 5000:localhost:5000 root@gads`, then http://localhost:5000 (MLflow
  also listens on the VM's loopback). With the home MLflow on :5000, forward to another port and
  send `Host: localhost:5000` with API calls.

Testers never reach MLflow: they see their own traces in the Run Trace view.

Retention runs inside the backend every 6 hours (log lines `[TraceRetention]`): traces that
belong to no project (the proxy's timing traces, deleted projects) are deleted after a day, a
tester's after `GADS_TRACE_RETENTION_DAYS` (default 30); the admin's are kept. Deleting a project
deletes its traces at once. See what a sweep would delete:
`docker compose -f deploy/hosted/compose.yaml exec backend python -m gads.core.trace_retention --dry-run`
(without `--dry-run` it deletes).

The UI's top bar links to the operator's homepage when `GADS_HOME_URL` is set (`https://frese.ai`).

Before `GADS_TRACE_TESTERS=true`: run one tester project with the opt-in, then search the
`mlflow` database for the tester's provider key and its last 4 characters (044 §5).

## Keeping generated files current

- `uv run python deploy/hosted/build_litellm_config.py --check` — the proxy config vs. the local one.
- `PYTHONPATH=src uv run python scripts/export_error_priors.py --check` — the error-ledger seed.

## Not yet (032 phase 4/5)

Backups (nightly `pg_dump` of both databases + the workspaces volume, off-site, 14 days;
`LITELLM_SALT_KEY` stored separately), an uptime check on `gads-api.frese.ai/health`, Modal
cost capture and per-user sandbox caps, sandbox egress policy, workspace retention.
