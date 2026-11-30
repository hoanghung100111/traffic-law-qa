# Traffic Law QA — Next.js Frontend

Same-origin Next.js BFF proxy and chat interface forwarding validated requests to the Hexagonal FastAPI backend (`BACKEND_URL`).

## Local Setup

1. Copy `.env.example` to `.env.local` and configure `BACKEND_URL=http://127.0.0.1:8000` plus `NEXT_PUBLIC_GOOGLE_CLIENT_ID`.
2. Install dependencies and run the development server:

```bash
npm ci
npm run dev
```

## Production Build & Integration Verification

```bash
npm run test:integration
npm run build
```
