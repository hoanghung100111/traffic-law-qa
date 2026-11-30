# Jev query classification

Set `TYPESAFE_API_KEY` to a TypeSafe API key in the backend environment to enable Jev.
The backend sends uncached user questions to TypeSafe's System One API, so configure
this only when sending those questions to the provider is appropriate. Optional settings:

- `JEV_MODEL` (default `jev-latest`)
- `JEV_TIMEOUT_SECONDS` (default `3`)
- `JEV_MIN_CONFIDENCE` (default `0.7`, range 0–1; calibrate against labeled questions)

Jev returns `easy`, `medium`, `hard`, or `out_of_scope`. Easy questions use the
direct retrieval path; medium and hard questions use the existing agent path. The
`/query` and chat responses expose `difficulty` as `easy`, `medium`, `hard`, or
`null` when no confident Jev difficulty is available. On a timeout, API error, invalid
response, or low confidence, the existing keyword/embedding classifier is used.

Cached answers retain their original classification. Increment `CACHE_VERSION`
when enabling Jev if existing cached answers should be classified again. Jev's
accuracy for Vietnamese traffic-law questions should be measured on a labeled
dataset before relying on these routing decisions.

API contract: https://docs.typesafe.ai/introduction/quickstart
