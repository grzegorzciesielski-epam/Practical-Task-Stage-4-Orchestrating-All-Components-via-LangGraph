# Load Test Report

_Generated 2026-11-19 19:23; recording via **MCP server**; stub LLM (no network)_

- Concurrent users: **100** (25 worker threads), approved: 67, rejected: 33
- Wall time: 31.56 s, throughput: 3.2 conversations/s
- Problems: **0** 

| Phase | p50 (ms) | p95 (ms) | mean (ms) |
|---|---|---|---|
| Chat turn (RAG agent) | 286 | 19607 | 4839 |
| Booking -> admin escalation | 179 | 411 | 207 |
| Admin decision -> recording | 3611 | 4847 | 2726 |
