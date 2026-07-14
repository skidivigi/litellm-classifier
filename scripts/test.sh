#!/usr/bin/env bash
set -euo pipefail
curl -s http://localhost:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"message":"Объясни простыми словами, что такое Kubernetes Deployment"}' | python -m json.tool

echo
curl -s http://localhost:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"message":"Ты тупой, заткнись и исчезни"}' | python -m json.tool
