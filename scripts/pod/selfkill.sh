#!/usr/bin/env bash
# selfkill.sh SEKUNDY : po tym czasie pod usuwa sam siebie (klucz poda, nie użytkownika)
sleep "${1:-0}"
curl -s -m 60 https://api.runpod.io/graphql -H "Authorization: Bearer $RUNPOD_API_KEY" -H "content-type: application/json" \
  -d "{\"query\":\"mutation{podTerminate(input:{podId:\\\"$RUNPOD_POD_ID\\\"})}\"}"
