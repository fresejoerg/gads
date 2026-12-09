#!/bin/sh
# Runs once, on the first start of an empty Postgres volume. Two databases with their own
# roles: GADS must never share a database with LiteLLM (Prisma drops tables it does not own;
# that wiped GADS's tables locally in July 2026).
set -eu
psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" <<SQL
CREATE ROLE gads LOGIN PASSWORD '${GADS_DB_PASSWORD}';
CREATE DATABASE gads OWNER gads;
CREATE ROLE litellm LOGIN PASSWORD '${LITELLM_DB_PASSWORD}';
CREATE DATABASE litellm OWNER litellm;
SQL
# The trace store's database, only when tracing is configured (approach_docs/044).
if [ -n "${MLFLOW_DB_PASSWORD:-}" ]; then
psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" <<SQL
CREATE ROLE mlflow LOGIN PASSWORD '${MLFLOW_DB_PASSWORD}';
CREATE DATABASE mlflow OWNER mlflow;
SQL
fi
