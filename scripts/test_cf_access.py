"""Regression guard for GADS_AUTH=cf_access (approach_docs/032 §3, phase 4), no network, no DB.

1. config: cf_access needs its team domain + AUD; hosted still refuses unverified modes;
   API docs only on a local deployment.
2. tenancy.verify_cf_access against tokens signed with a locally generated RSA key: a valid
   token yields its email; expired, wrong audience/issuer, foreign key, HS256 forgery, alg
   none, no email (service token) and an empty header are all 401.
3. tenancy.current_user in cf_access mode: header → verified email → user (cached briefly).
4. ui/api: the token is forwarded verbatim; the cache key is a per-token hash, never the
   token, and 'local' without one.

    PYTHONPATH=src uv run python scripts/test_cf_access.py
"""
import os
import sys
import time
import uuid
from types import SimpleNamespace

sys.path.insert(0, "src")
os.environ.setdefault("GADS_DATABASE_URL", "postgresql://unused/unused")  # import-time guard only
for k in ("GADS_AUTH", "GADS_DEPLOYMENT", "GADS_CF_ACCESS_TEAM_DOMAIN", "GADS_CF_ACCESS_AUD"):
    os.environ.pop(k, None)

import jwt  # noqa: E402
from cryptography.hazmat.primitives.asymmetric import rsa  # noqa: E402
from fastapi import HTTPException  # noqa: E402

from gads.core import config, tenancy  # noqa: E402
from gads.ui import api as ui_api  # noqa: E402

failures = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label}{('  — ' + str(detail)) if detail and not ok else ''}")
    if not ok:
        failures.append(label)


def raises(fn, exc=Exception):
    try:
        fn()
    except exc as e:
        return e
    return None


TEAM, AUD = "frese-test.cloudflareaccess.com", "aud-gads-123"
ISS = f"https://{TEAM}"

print("1. config")
os.environ["GADS_AUTH"] = "cf_access"
check("cf_access without team domain / AUD refused", isinstance(raises(config.auth_mode, ValueError), ValueError))
os.environ["GADS_CF_ACCESS_TEAM_DOMAIN"] = f"https://{TEAM}/"
os.environ["GADS_CF_ACCESS_AUD"] = f"{AUD}, aud-other"
check("cf_access with both set", config.auth_mode() == "cf_access")
check("team domain normalised (scheme, slash)", config.cf_access_team_domain() == TEAM, config.cf_access_team_domain())
check("AUD list parsed", config.cf_access_audiences() == [AUD, "aud-other"], config.cf_access_audiences())
os.environ["GADS_DEPLOYMENT"] = "hosted"
check("hosted + cf_access accepted", config.auth_mode() == "cf_access")
check("hosted: API docs off", config.api_docs_enabled() is False)
for mode in ("single_user", "dev_header"):
    os.environ["GADS_AUTH"] = mode
    check(f"hosted + {mode} still refused", isinstance(raises(config.auth_mode, ValueError), ValueError))
os.environ["GADS_AUTH"] = "cf_access"
os.environ.pop("GADS_DEPLOYMENT")
check("local: API docs on", config.api_docs_enabled() is True)

print("2. verify_cf_access")
key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
other = rsa.generate_private_key(public_exponent=65537, key_size=2048)
tenancy._JWKS_CLIENT = SimpleNamespace(get_signing_key_from_jwt=lambda t: SimpleNamespace(key=key.public_key()))


def token(signer=key, alg="RS256", **over):
    now = int(time.time())
    claims = {"aud": [AUD], "iss": ISS, "email": "Tester@Example.com", "sub": "u1",
              "iat": now, "exp": now + 3600, "type": "app"}
    claims.update(over)
    claims = {k: v for k, v in claims.items() if v is not None}
    return jwt.encode(claims, signer, algorithm=alg, headers={"kid": "k1"})


def status(tok):
    e = raises(lambda: tenancy.verify_cf_access(tok), HTTPException)
    return e.status_code if e else 200


check("valid token -> lowercased email", tenancy.verify_cf_access(token()) == "tester@example.com")
check("second configured AUD accepted", status(token(aud=["aud-other"])) == 200)
check("expired -> 401", status(token(exp=int(time.time()) - 120)) == 401)
check("missing iat -> 401", status(token(iat=None)) == 401)
check("other application's AUD -> 401", status(token(aud=["aud-someone-else"])) == 401)
check("other team's issuer -> 401", status(token(iss="https://evil.cloudflareaccess.com")) == 401)
check("signed with a foreign key -> 401", status(token(signer=other)) == 401)
pem = key.public_key().public_bytes(
    encoding=__import__("cryptography.hazmat.primitives.serialization", fromlist=["x"]).Encoding.PEM,
    format=__import__("cryptography.hazmat.primitives.serialization", fromlist=["x"]).PublicFormat.SubjectPublicKeyInfo)
hs = raises(lambda: token(signer=pem, alg="HS256"))
check("HS256 forgery with the public key -> 401 (or refused to sign)", hs is not None or status(token(signer=pem, alg="HS256")) == 401)
unsigned = jwt.encode({"aud": [AUD], "iss": ISS, "email": "x@y.z", "iat": 1, "exp": 4102444800}, None, algorithm="none")
check("alg none -> 401", status(unsigned) == 401)
check("service token (no email) -> 401", status(token(email=None, common_name="svc.access")) == 401)
check("empty header -> 401", status("") == 401)
check("garbage -> 401", status("not.a.jwt") == 401)

print("3. current_user (cf_access)")
calls = []


def fake_user(email):
    calls.append(email)
    return tenancy.Caller(id=uuid.uuid4(), email=email, role="tester")


tenancy.get_or_create_user = fake_user
tenancy._USER_CACHE.clear()


def conn(headers):
    return SimpleNamespace(headers={k.lower(): v for k, v in headers.items()}, state=SimpleNamespace())


c = tenancy.current_user(conn({"Cf-Access-Jwt-Assertion": token()}))
check("header -> verified user", c.email == "tester@example.com" and calls == ["tester@example.com"], (c, calls))
tenancy.current_user(conn({"Cf-Access-Jwt-Assertion": token()}))
check("user cached between polls", len(calls) == 1, calls)
e = raises(lambda: tenancy.current_user(conn({"X-GADS-User": "admin@localhost"})), HTTPException)
check("dev header ignored in cf_access mode -> 401", e is not None and e.status_code == 401)
e = raises(lambda: tenancy.current_user(conn({"Cf-Access-Jwt-Assertion": token(signer=other)})), HTTPException)
check("bad token -> 401", e is not None and e.status_code == 401)

print("4. ui/api forwarding and cache keys")
t1, t2 = token(), token(email="b@example.com")
fwd = ui_api.forwarded_auth({"cf-access-jwt-assertion": t1, "Cookie": "x"})
check("token forwarded verbatim, case-insensitive, nothing else", fwd == {ui_api.CF_ACCESS_HEADER: t1}, fwd)
check("no header -> nothing forwarded", ui_api.forwarded_auth({"Host": "x"}) == {})
k1, k2 = ui_api.caller_key({ui_api.CF_ACCESS_HEADER: t1}), ui_api.caller_key({ui_api.CF_ACCESS_HEADER: t2})
check("cache key differs per caller", k1 != k2)
check("cache key is a short hash, not the token", len(k1) == 16 and k1 not in t1)
check("cache key 'local' without a token", ui_api.caller_key({}) == "local")
check("outside a Streamlit session nothing is forwarded", ui_api.auth_headers() == {})

print("\n" + "=" * 70)
if failures:
    print(f"{len(failures)} check(s) FAILED: {failures}")
    sys.exit(1)
print("All cf_access checks passed.")
