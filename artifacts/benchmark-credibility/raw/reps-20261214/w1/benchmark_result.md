# PROXICORD BENCHMARK PROFILE
Dataset: sift1m
Timestamp: 20261214-201312

## Environment and Architecture
* Build Profile: release
* Execution Pool: 1 worker threads
* Measurement Protocol: burst (1000 queries x 3 passes, 2000 ms settle gaps)

## Indexing and Graph Construction Metrics
* index_build_time_sec: 59.52
* vectors_processed_per_sec: 16800.04
* kmeans_training_iterations: 12
* opq_rotation_time_sec: 0.41
* quantization_error_mse: 117.7244
* total_centroids_created: 2048

## System and Memory Resource Consumption
* rss_peak_mb: 779.64
* rss_final_mb: 199.31
* raw_dataset_bytes: 516000000
* resident_index_bytes: 170334740
* effective_compression_ratio: 3.03
* cpu_utilization_pct_peak: 63.25

## Query Performance Telemetry

| Pass | QPS | p50 (us) | p95 (us) | p99 (us) | min (us) | max (us) | Recall@1 | Recall@10 | Recall@100 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Pass 1 | 1355 | 660 | 1169 | 1297 | 333 | 1454 | 0.9900 | 0.9983 | 0.9921 |
| Pass 2 | 1847 | 514 | 844 | 1078 | 328 | 1386 | 0.9900 | 0.9983 | 0.9921 |
| Pass 3 | 1521 | 562 | 1123 | 1275 | 357 | 1429 | 0.9900 | 0.9983 | 0.9921 |
| **MEDIAN** | **1521** | **562** | **1123** | **1275** | **357** | **1429** | **0.9900** | **0.9983** | **0.9921** |

## Search and Retrieval Latency Profiles (Median)
* throughput_qps: 1521
* p50_latency_us: 562
* p95_latency_us: 1123
* p99_latency_us: 1275
* min_latency_us: 357
* max_latency_us: 1429
* average_distance_kernel_time_us: 521
* average_routing_time_us: 42
* average_reranking_time_us: 73
* mean_visited_elements_per_query: 96
