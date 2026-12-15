# UOCA-v3.2 Token Usage and Cost Report

## Run Summary

- **Run ID**: `uoca_uoca-v3.2_122fab931f_050660db`
- **Mode**: `live_cold_cache`
- **Is Mock**: `False`
- **Providers**: gemini
- **Models**: gemini-3.1-flash-lite, gemini-3.5-flash-lite
- **Requests in Run**: 500
- **Model Calls**: 582 (live=582, cache_hits=0, mock=0)
- **Input Tokens**: 1530696
- **Output Tokens**: 365608
- **Total Tokens**: 1896304
- **Average Tokens per Request**: 3792.6080
- **Average Latency / Call**: 2046.837 ms
- **Estimated Total Cost (USD)**: $0.000000
- **Estimated Cost per Request (USD)**: $0.000000

## Per-Model Breakdown

| Provider | Model | Calls | Cache Hits | Input Tokens | Output Tokens | Total Tokens | Estimated Cost (USD) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| gemini | `gemini-3.1-flash-lite` | 102 | 0 | 333815 | 25902 | 359717 | $0.000000 |
| gemini | `gemini-3.5-flash-lite` | 480 | 0 | 1196881 | 339706 | 1536587 | $0.000000 |

## Per-Workload Breakdown

| Workload ID | Calls | Items Processed | Cache Hits | Input Tokens | Output Tokens | Total Tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `AI-01-L` | 9 | 55 | 0 | 18160 | 23841 | 42001 |
| `AI-01-Q` | 61 | 429 | 0 | 160910 | 164329 | 325239 |
| `AI-02a` | 75 | 75 | 0 | 241847 | 20368 | 262215 |
| `AI-02b` | 45 | 174 | 0 | 101792 | 37166 | 138958 |
| `AI-02c` | 27 | 27 | 0 | 91968 | 5534 | 97502 |
| `AI-03` | 365 | 365 | 0 | 916019 | 114370 | 1030389 |
