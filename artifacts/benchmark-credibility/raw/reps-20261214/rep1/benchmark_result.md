# PROXICORD BENCHMARK PROFILE
Dataset: sift1m
Timestamp: 20261214-200456

## Environment and Architecture
* Build Profile: release
* Execution Pool: 14 worker threads
* Measurement Protocol: burst (1000 queries x 3 passes, 2000 ms settle gaps)

## Indexing and Graph Construction Metrics
* index_build_time_sec: 72.03
* vectors_processed_per_sec: 13883.92
* kmeans_training_iterations: 12
* opq_rotation_time_sec: 0.95
* quantization_error_mse: 117.7244
* total_centroids_created: 2048

## System and Memory Resource Consumption
* rss_peak_mb: 779.53
* rss_final_mb: 205.52
* raw_dataset_bytes: 516000000
* resident_index_bytes: 170334740
* effective_compression_ratio: 3.03
* cpu_utilization_pct_peak: 71.58

## Query Performance Telemetry

| Pass | QPS | p50 (us) | p95 (us) | p99 (us) | min (us) | max (us) | Recall@1 | Recall@10 | Recall@100 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Pass 1 | 6829 | 1186 | 2730 | 12811 | 591 | 24625 | 0.9900 | 0.9983 | 0.9921 |
| Pass 2 | 10670 | 905 | 2562 | 5790 | 418 | 23947 | 0.9900 | 0.9983 | 0.9921 |
| Pass 3 | 11102 | 949 | 2392 | 3677 | 422 | 8410 | 0.9900 | 0.9983 | 0.9921 |
| **MEDIAN** | **10670** | **949** | **2562** | **5790** | **418** | **23947** | **0.9900** | **0.9983** | **0.9921** |

## Search and Retrieval Latency Profiles (Median)
* throughput_qps: 10670
* p50_latency_us: 949
* p95_latency_us: 2562
* p99_latency_us: 5790
* min_latency_us: 418
* max_latency_us: 23947
* average_distance_kernel_time_us: 1069
* average_routing_time_us: 91
* average_reranking_time_us: 156
* mean_visited_elements_per_query: 96
