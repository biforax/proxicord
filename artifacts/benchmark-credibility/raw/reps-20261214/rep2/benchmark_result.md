# PROXICORD BENCHMARK PROFILE
Dataset: sift1m
Timestamp: 20261214-200617

## Environment and Architecture
* Build Profile: release
* Execution Pool: 14 worker threads
* Measurement Protocol: burst (1000 queries x 3 passes, 2000 ms settle gaps)

## Indexing and Graph Construction Metrics
* index_build_time_sec: 67.79
* vectors_processed_per_sec: 14751.05
* kmeans_training_iterations: 12
* opq_rotation_time_sec: 0.68
* quantization_error_mse: 117.7244
* total_centroids_created: 2048

## System and Memory Resource Consumption
* rss_peak_mb: 779.85
* rss_final_mb: 205.52
* raw_dataset_bytes: 516000000
* resident_index_bytes: 170334740
* effective_compression_ratio: 3.03
* cpu_utilization_pct_peak: 59.29

## Query Performance Telemetry

| Pass | QPS | p50 (us) | p95 (us) | p99 (us) | min (us) | max (us) | Recall@1 | Recall@10 | Recall@100 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Pass 1 | 8665 | 1252 | 3199 | 5366 | 599 | 19171 | 0.9900 | 0.9983 | 0.9921 |
| Pass 2 | 10010 | 849 | 1810 | 4086 | 458 | 11987 | 0.9900 | 0.9983 | 0.9921 |
| Pass 3 | 12989 | 849 | 1781 | 2785 | 439 | 5813 | 0.9900 | 0.9983 | 0.9921 |
| **MEDIAN** | **10010** | **849** | **1810** | **4086** | **458** | **11987** | **0.9900** | **0.9983** | **0.9921** |

## Search and Retrieval Latency Profiles (Median)
* throughput_qps: 10010
* p50_latency_us: 849
* p95_latency_us: 1810
* p99_latency_us: 4086
* min_latency_us: 458
* max_latency_us: 11987
* average_distance_kernel_time_us: 965
* average_routing_time_us: 87
* average_reranking_time_us: 147
* mean_visited_elements_per_query: 96
