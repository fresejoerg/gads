"""Run the hosted stack on this machine, with real token verification (032: verify before spend).

Cloudflare Access cannot exist locally, so `compose.local-test.yaml` puts a small Caddy in its
place (`fake-access`): it serves a locally generated signing-key set and adds a token signed
with that key to every request, as Access does. The backend verifies it exactly as in
production; only the key-set URL is overridden (GADS_CF_ACCESS_CERTS_URL).

    uv run python deploy/hosted/local_test.py setup        # key, key set, admin token, env file
    uv run python deploy/hosted/local_test.py token EMAIL  # print a token for another user (curl)
    docker compose -f deploy/hosted/compose.yaml -f deploy/hosted/compose.local-test.yaml \\
        --env-file deploy/hosted/local-test/local-test.env up -d --build
    # UI: http://localhost:8103   API: http://localhost:8101

Everything generated lands in deploy/hosted/local-test/ (git-ignored, mode 600). Model calls
go to the LOCAL LiteLLM proxy with the backend's existing key (read from GADS/.env); the
sandbox is Modal (credentials read from ~/.modal.toml). Secrets are copied file to file and
never printed.
"""
import base64
import json
import os
import secrets
import sys
import time
import tomllib

import jwt
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "local-test")
REPO = os.path.normpath(os.path.join(HERE, "..", ".."))
TEAM = "gads-local-test.cloudflareaccess.com"
AUD = "gads-local-test-aud"
ADMIN = "admin@gads.test"
KID = "gads-local-test"


def _b64(n: int) -> str:
    return base64.urlsafe_b64encode(n.to_bytes((n.bit_length() + 7) // 8, "big")).rstrip(b"=").decode()


def _write(name: str, text: str) -> str:
    path = os.path.join(OUT, name)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(text)
    return path


def _key():
    with open(os.path.join(OUT, "signing_key.pem"), "rb") as f:
        return serialization.load_pem_private_key(f.read(), password=None)


def token(email: str, hours: float = 12) -> str:
    now = int(time.time())
    claims = {"aud": [AUD], "iss": f"https://{TEAM}", "email": email, "sub": email,
              "iat": now, "exp": now + int(hours * 3600), "type": "app"}
    return jwt.encode(claims, _key(), algorithm="RS256", headers={"kid": KID})


def _dotenv(path: str) -> dict:
    vals = {}
    if os.path.exists(path):
        for line in open(path):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                vals[k.strip()] = v.strip().strip('"').strip("'")
    return vals


def _modal_token() -> tuple:
    cfg = tomllib.load(open(os.path.expanduser("~/.modal.toml"), "rb"))
    prof = next((p for p in cfg.values() if isinstance(p, dict) and p.get("active")),
                next(iter(cfg.values())))
    return prof["token_id"], prof["token_secret"]


def setup():
    os.makedirs(OUT, mode=0o700, exist_ok=True)
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    _write("signing_key.pem", key.private_bytes(serialization.Encoding.PEM,
                                                serialization.PrivateFormat.PKCS8,
                                                serialization.NoEncryption()).decode())
    pub = key.public_key().public_numbers()
    jwks = {"keys": [{"kty": "RSA", "alg": "RS256", "use": "sig", "kid": KID,
                      "n": _b64(pub.n), "e": _b64(pub.e)}]}
    # Caddy (a different uid) must read the key set: it is public by definition.
    os.chmod(_write("jwks.json", json.dumps(jwks)), 0o644)

    local = _dotenv(os.path.join(REPO, ".env"))
    missing = [k for k in ("LITELLM_MASTER_KEY", "GADS_SECRET_KEY", "GADS_MODAL_IMAGE_ID") if not local.get(k)]
    if missing:
        sys.exit(f"GADS/.env lacks {missing}: the local test reuses the local stack's values")
    mid, msecret = _modal_token()
    rnd = lambda: secrets.token_urlsafe(24)  # noqa: E731
    env = {
        "GADS_COMMIT": "local-test",
        "POSTGRES_PASSWORD": rnd(), "GADS_DB_PASSWORD": rnd(), "LITELLM_DB_PASSWORD": rnd(), "MLFLOW_DB_PASSWORD": rnd(),
        # The hosted proxy container starts (config check) but GADS uses the LOCAL proxy here.
        "LITELLM_MASTER_KEY": "sk-" + rnd(), "LITELLM_SALT_KEY": "sk-" + rnd(),
        "GADS_PROXY_KEY": local["LITELLM_MASTER_KEY"],   # the backend's local virtual key
        "GADS_CF_ACCESS_TEAM_DOMAIN": TEAM, "GADS_CF_ACCESS_AUD": AUD, "GADS_ADMIN_EMAIL": ADMIN,
        "CF_TUNNEL_TOKEN": "unused-locally",
        "GADS_SECRET_KEY": local["GADS_SECRET_KEY"],
        "GADS_BACKEND_PUBLIC_URL": "http://localhost:8101",
        "MODAL_TOKEN_ID": mid, "MODAL_TOKEN_SECRET": msecret,
        "GADS_MODAL_IMAGE_ID": local["GADS_MODAL_IMAGE_ID"],
        "GADS_MODAL_APP": "gads-sandbox-hosted-test",
        # Tracing on (approach_docs/044): own MLflow in the test stack, the admin's runs exported.
        "COMPOSE_PROFILES": "tracing", "GADS_HOSTED_TRACING": "true",
        "GADS_TEST_JWT": None,  # filled below
    }
    env_path = _write("local-test.env", "")  # create with 600 before the token needs the key
    env["GADS_TEST_JWT"] = token(ADMIN)
    _write("local-test.env", "".join(f"{k}={v}\n" for k, v in env.items()))
    print(f"local test material in {OUT} (mode 600): signing key, key set, env file")
    print(f"admin login: {ADMIN} (token valid 12 h; re-run setup to renew)")
    print(f"env file: {env_path}")


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "setup":
        setup()
    elif len(sys.argv) >= 3 and sys.argv[1] == "token":
        print(token(sys.argv[2]))
    else:
        sys.exit(__doc__)
