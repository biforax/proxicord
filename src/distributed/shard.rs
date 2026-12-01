//! Shard assignment logic for distributed vector search.
//!
//! Vectors are partitioned across shards by `vector_id % num_shards`.
//! This provides uniform distribution and deterministic routing:
//! the coordinator can compute which shard to query without any lookup.

use super::config::ShardId;

/// Returns the shard ID for a given global vector ID.
///
/// Uses simple modulo partitioning: `id % num_shards`.
/// This is O(1), deterministic, and provides uniform distribution
/// when IDs are roughly sequential.
#[inline]
pub fn assign_shard(vector_id: u32, num_shards: usize) -> ShardId {
    (vector_id as usize) % num_shards
}

/// Returns the range of global vector IDs that belong to a shard.
///
/// For `shard_id` in a `num_shards` partition, the IDs are:
/// `shard_id, shard_id + num_shards, shard_id + 2*num_shards, ...`
///
/// This is an iterator because the range is sparse (not contiguous).
pub fn shard_id_range(shard_id: ShardId, num_shards: usize, total_vectors: u32) -> Vec<u32> {
    (shard_id as u32..total_vectors)
        .step_by(num_shards)
        .collect()
}

/// Maps global vector IDs to local indices within a shard.
///
/// Given a list of global IDs and a shard assignment, returns the
/// local index for each ID in its respective shard.
pub fn global_to_local(global_ids: &[u32], num_shards: usize) -> Vec<Vec<u32>> {
    let mut per_shard: Vec<Vec<u32>> = vec![Vec::new(); num_shards];
    for &id in global_ids {
        let shard = assign_shard(id, num_shards);
        per_shard[shard].push(id);
    }
    per_shard
}

/// Converts global IDs to local IDs within a single shard.
///
/// `global_ids` should already be filtered to IDs belonging to this shard.
/// Returns a mapping from local index → global ID.
pub fn build_local_id_map(global_ids: &[u32], num_shards: usize) -> Vec<(u32, usize)> {
    global_ids
        .iter()
        .enumerate()
        .map(|(local_idx, &global_id)| {
            debug_assert_eq!(
                assign_shard(global_id, num_shards),
                assign_shard(global_ids[0], num_shards),
                "all IDs must belong to the same shard"
            );
            (global_id, local_idx)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shard_assignment_basic() {
        assert_eq!(assign_shard(0, 4), 0);
        assert_eq!(assign_shard(1, 4), 1);
        assert_eq!(assign_shard(2, 4), 2);
        assert_eq!(assign_shard(3, 4), 3);
        assert_eq!(assign_shard(4, 4), 0); // wraps around
        assert_eq!(assign_shard(5, 4), 1);
    }

    #[test]
    fn shard_assignment_single_shard() {
        for i in 0..100 {
            assert_eq!(assign_shard(i, 1), 0);
        }
    }

    #[test]
    fn shard_id_range_covers_all() {
        let num_shards = 4;
        let total = 20u32;
        let mut all: Vec<u32> = (0..num_shards)
            .flat_map(|s| shard_id_range(s, num_shards, total))
            .collect();
        all.sort();
        let expected: Vec<u32> = (0..total).collect();
        assert_eq!(all, expected);
    }

    #[test]
    fn global_to_local_partitioning() {
        let ids: Vec<u32> = (0..10).collect();
        let per_shard = global_to_local(&ids, 3);
        assert_eq!(per_shard[0], vec![0, 3, 6, 9]);
        assert_eq!(per_shard[1], vec![1, 4, 7]);
        assert_eq!(per_shard[2], vec![2, 5, 8]);
    }
}
