# PROXICORD BENCHMARK PROFILE
Dataset: sift1m
Timestamp: 20261214-200903

## Environment and Architecture
* Build Profile: release
* Execution Pool: 14 worker threads
* Measurement Protocol: burst (1000 queries x 3 passes, 2000 ms settle gaps)

## Indexing and Graph Construction Metrics
* index_build_time_sec: 72.59
* vectors_processed_per_sec: 13775.98
* kmeans_training_iterations: 12
* opq_rotation_time_sec: 0.68
* quantization_error_mse: 117.7244
* total_centroids_created: 2048

## System and Memory Resource Consumption
* rss_peak_mb: 779.91
* rss_final_mb: 202.72
* raw_dataset_bytes: 516000000
* resident_index_bytes: 170334740
* effective_compression_ratio: 3.03
* cpu_utilization_pct_peak: 76.82

## Query Performance Telemetry

| Pass | QPS | p50 (us) | p95 (us) | p99 (us) | min (us) | max (us) | Recall@1 | Recall@10 | Recall@100 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Pass 1 | 4176 | 1401 | 9102 | 17081 | 901 | 21334 | 0.9900 | 0.9983 | 0.9921 |
| Pass 2 | 8254 | 1011 | 3686 | 10223 | 369 | 23989 | 0.9900 | 0.9983 | 0.9921 |
| Pass 3 | 9555 | 963 | 5065 | 8912 | 409 | 15236 | 0.9900 | 0.9983 | 0.9921 |
| **MEDIAN** | **8254** | **1011** | **5065** | **10223** | **369** | **23989** | **0.9900** | **0.9983** | **0.9921** |

## Search and Retrieval Latency Profiles (Median)
* throughput_qps: 8254
* p50_latency_us: 1011
* p95_latency_us: 5065
* p99_latency_us: 10223
* min_latency_us: 369
* max_latency_us: 23989
* average_distance_kernel_time_us: 1427
* average_routing_time_us: 106
* average_reranking_time_us: 189
* mean_visited_elements_per_query: 96
