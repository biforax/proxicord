# PROXICORD BENCHMARK PROFILE
Dataset: sift1m
Timestamp: 20261214-200736

## Environment and Architecture
* Build Profile: release
* Execution Pool: 14 worker threads
* Measurement Protocol: burst (1000 queries x 3 passes, 2000 ms settle gaps)

## Indexing and Graph Construction Metrics
* index_build_time_sec: 64.94
* vectors_processed_per_sec: 15399.12
* kmeans_training_iterations: 12
* opq_rotation_time_sec: 0.66
* quantization_error_mse: 117.7244
* total_centroids_created: 2048

## System and Memory Resource Consumption
* rss_peak_mb: 778.79
* rss_final_mb: 203.59
* raw_dataset_bytes: 516000000
* resident_index_bytes: 170334740
* effective_compression_ratio: 3.03
* cpu_utilization_pct_peak: 57.77

## Query Performance Telemetry

| Pass | QPS | p50 (us) | p95 (us) | p99 (us) | min (us) | max (us) | Recall@1 | Recall@10 | Recall@100 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Pass 1 | 10238 | 979 | 2565 | 5670 | 542 | 17749 | 0.9900 | 0.9983 | 0.9921 |
| Pass 2 | 10949 | 880 | 2137 | 4875 | 486 | 12303 | 0.9900 | 0.9983 | 0.9921 |
| Pass 3 | 12072 | 905 | 1907 | 4817 | 419 | 13416 | 0.9900 | 0.9983 | 0.9921 |
| **MEDIAN** | **10949** | **905** | **2137** | **4875** | **486** | **12303** | **0.9900** | **0.9983** | **0.9921** |

## Search and Retrieval Latency Profiles (Median)
* throughput_qps: 10949
* p50_latency_us: 905
* p95_latency_us: 2137
* p99_latency_us: 4875
* min_latency_us: 486
* max_latency_us: 12303
* average_distance_kernel_time_us: 941
* average_routing_time_us: 85
* average_reranking_time_us: 148
* mean_visited_elements_per_query: 96
