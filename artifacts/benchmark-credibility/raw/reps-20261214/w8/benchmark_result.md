# PROXICORD BENCHMARK PROFILE
Dataset: sift1m
Timestamp: 20261214-201157

## Environment and Architecture
* Build Profile: release
* Execution Pool: 8 worker threads
* Measurement Protocol: burst (1000 queries x 3 passes, 2000 ms settle gaps)

## Indexing and Graph Construction Metrics
* index_build_time_sec: 59.24
* vectors_processed_per_sec: 16879.40
* kmeans_training_iterations: 12
* opq_rotation_time_sec: 0.40
* quantization_error_mse: 117.7244
* total_centroids_created: 2048

## System and Memory Resource Consumption
* rss_peak_mb: 779.62
* rss_final_mb: 201.60
* raw_dataset_bytes: 516000000
* resident_index_bytes: 170334740
* effective_compression_ratio: 3.03
* cpu_utilization_pct_peak: 56.50

## Query Performance Telemetry

| Pass | QPS | p50 (us) | p95 (us) | p99 (us) | min (us) | max (us) | Recall@1 | Recall@10 | Recall@100 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Pass 1 | 7806 | 932 | 2241 | 2829 | 350 | 3434 | 0.9900 | 0.9983 | 0.9921 |
| Pass 2 | 7493 | 955 | 2272 | 2733 | 348 | 2919 | 0.9900 | 0.9983 | 0.9921 |
| Pass 3 | 6743 | 966 | 2271 | 2649 | 376 | 3177 | 0.9900 | 0.9983 | 0.9921 |
| **MEDIAN** | **7493** | **955** | **2271** | **2733** | **348** | **2919** | **0.9900** | **0.9983** | **0.9921** |

## Search and Retrieval Latency Profiles (Median)
* throughput_qps: 7493
* p50_latency_us: 955
* p95_latency_us: 2271
* p99_latency_us: 2733
* min_latency_us: 348
* max_latency_us: 2919
* average_distance_kernel_time_us: 840
* average_routing_time_us: 68
* average_reranking_time_us: 122
* mean_visited_elements_per_query: 96
