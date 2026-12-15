# PROXICORD BENCHMARK PROFILE
Dataset: sift1m
Timestamp: 20261214-201016

## Environment and Architecture
* Build Profile: release
* Execution Pool: 14 worker threads
* Measurement Protocol: burst (1000 queries x 3 passes, 2000 ms settle gaps)

## Indexing and Graph Construction Metrics
* index_build_time_sec: 58.15
* vectors_processed_per_sec: 17197.28
* kmeans_training_iterations: 12
* opq_rotation_time_sec: 0.40
* quantization_error_mse: 117.7244
* total_centroids_created: 2048

## System and Memory Resource Consumption
* rss_peak_mb: 779.73
* rss_final_mb: 202.89
* raw_dataset_bytes: 516000000
* resident_index_bytes: 170334740
* effective_compression_ratio: 3.03
* cpu_utilization_pct_peak: 61.57

## Query Performance Telemetry

| Pass | QPS | p50 (us) | p95 (us) | p99 (us) | min (us) | max (us) | Recall@1 | Recall@10 | Recall@100 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Pass 1 | 8049 | 987 | 3499 | 8227 | 393 | 20902 | 0.9900 | 0.9983 | 0.9921 |
| Pass 2 | 9595 | 943 | 4501 | 9428 | 381 | 18759 | 0.9900 | 0.9983 | 0.9921 |
| Pass 3 | 9525 | 1080 | 3639 | 7203 | 394 | 10262 | 0.9900 | 0.9983 | 0.9921 |
| **MEDIAN** | **9525** | **987** | **3639** | **8227** | **394** | **10262** | **0.9900** | **0.9983** | **0.9921** |

## Search and Retrieval Latency Profiles (Median)
* throughput_qps: 9525
* p50_latency_us: 987
* p95_latency_us: 3639
* p99_latency_us: 8227
* min_latency_us: 394
* max_latency_us: 10262
* average_distance_kernel_time_us: 1131
* average_routing_time_us: 95
* average_reranking_time_us: 147
* mean_visited_elements_per_query: 96
