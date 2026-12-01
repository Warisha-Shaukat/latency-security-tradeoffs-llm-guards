# Derived numbers (from raw requests.csv)

## 1. p95 check (run1 of each config)

| config | n ok | p95 nearest-rank (summarize.py) | p95 PERCENTILE.INC | diff ms |
|---|---|---|---|---|
| ragdefender_steady_docker_cpu2 | 2138 | 491.466 | 490.965 | +0.501 |
| none_steady_docker_cpu2 | 3646 | 223.339 | 223.337 | +0.002 |
| rd_u1 | 167 | 248.510 | 248.497 | +0.013 |

## 2. Guard time and capacity

- g (mean guard compute, 1 user, 3 runs) = **22.68 ms** -> predicted ceiling 1/g = **44.1 req/s**
- Z (mean think time) = 100 ms; guard lock = 1 (one guard call at a time)

| users N | measured req/s | guard ms under load (g_N) | 1/g_N req/s | R=N*g-Z (g at 1 user) ms | R=N*g_N-Z ms | measured mean latency ms | measured p50 ms |
|---|---|---|---|---|---|---|---|
| 1 | 2.8 | 22.7 | 44.1 | -77 | -77 | 247 | 247 |
| 5 | 14.1 | 22.9 | 43.6 | 13 | 15 | 250 | 247 |
| 10 | 27.5 | 23.4 | 42.7 | 127 | 134 | 258 | 251 |
| 20 | 36.4 | 27.4 | 36.4 | 354 | 449 | 445 | 443 |
| 40 | 36.9 | 27.0 | 37.0 | 807 | 980 | 973 | 976 |

R = N*g - Z only applies once the guard lock is saturated (N*g > service time without queueing + Z); below that the response time is ~ retrieval + guard + LLM.

## 3. 20 users, steady

- p99: RAGDefender 509.8 ms vs none 224.4 ms -> ratio **2.27x**
- throughput: 36.4 vs 61.3 req/s -> **41% lower**
- mean latency added by the guard = 222.8 ms; mean queue wait = 194.0 ms; mean guard compute = 27.4 ms
- queue-wait share of added latency = **87%** (guard compute share 12%)
