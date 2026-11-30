#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_rejects_duplicate_codes() {
        let mut builder = OperationRegistryBuilder::new();
        builder
            .register(OperationMeta::simple("engine_a", "op1", 0x1000))
            .unwrap();
        let result = builder.register(OperationMeta::simple("engine_b", "op1", 0x1000));
        assert!(result.is_err());
        match result {
            Err(RegistryError::DuplicateCode { code, owner, engine }) => {
                assert_eq!(code, 0x1000);
                assert_eq!(owner, "engine_a");
                assert_eq!(engine, "engine_b");
            }
            _ => panic!("expected DuplicateCode error"),
        }
    }

    #[test]
    fn registry_rejects_duplicate_operation_names_in_same_engine() {
        let mut builder = OperationRegistryBuilder::new();
        builder
            .register(OperationMeta::simple("engine_a", "op1", 0x1000))
            .unwrap();
        let result = builder.register(OperationMeta::simple("engine_a", "op1", 0x2000));
        assert!(result.is_err());
        match result {
            Err(RegistryError::DuplicateOperation {
                engine_name,
                operation_name,
            }) => {
                assert_eq!(engine_name, "engine_a");
                assert_eq!(operation_name, "op1");
            }
            _ => panic!("expected DuplicateOperation error"),
        }
    }

    #[test]
    fn registry_allows_different_engines_different_codes() {
        let mut builder = OperationRegistryBuilder::new();
        builder
            .register(OperationMeta::simple("engine_a", "execute", 0x1000))
            .unwrap();
        builder
            .register(OperationMeta::simple("engine_b", "execute", 0x2000))
            .unwrap();
        let registry = builder.build();
        assert_eq!(registry.len(), 2);
    }

    #[test]
    fn registry_lookup_by_code() {
        let mut builder = OperationRegistryBuilder::new();
        builder
            .register(OperationMeta::simple("engine_a", "op1", 0x1000))
            .unwrap();
        let registry = builder.build();
        let meta = registry.get_by_code(0x1000).unwrap();
        assert_eq!(meta.id.engine_name, "engine_a");
        assert_eq!(meta.id.operation_name, "op1");
    }

    #[test]
    fn registry_lookup_by_name() {
        let mut builder = OperationRegistryBuilder::new();
        builder
            .register(OperationMeta::simple("engine_a", "op1", 0x1000))
            .unwrap();
        let registry = builder.build();
        let meta = registry.get_by_name("engine_a", "op1").unwrap();
        assert_eq!(meta.id.code, 0x1000);
    }

    #[test]
    fn registry_engine_operations() {
        let mut builder = OperationRegistryBuilder::new();
        builder
            .register(OperationMeta::simple("engine_a", "op1", 0x1000))
            .unwrap();
        builder
            .register(OperationMeta::simple("engine_a", "op2", 0x1001))
            .unwrap();
        builder
            .register(OperationMeta::simple("engine_b", "op3", 0x2000))
            .unwrap();
        let registry = builder.build();
        let ops = registry.get_engine_operations("engine_a");
        assert_eq!(ops.len(), 2);
    }

    #[test]
    fn registry_collision_detection() {
        let mut builder1 = OperationRegistryBuilder::new();
        builder1
            .register(OperationMeta::simple("engine_a", "op1", 0x1000))
            .unwrap();
        let registry1 = builder1.build();

        let mut builder2 = OperationRegistryBuilder::new();
        builder2
            .register(OperationMeta::simple("engine_b", "op1", 0x1000))
            .unwrap();
        builder2
            .register(OperationMeta::simple("engine_b", "op2", 0x3000))
            .unwrap();
        let registry2 = builder2.build();

        let collisions = registry1.detect_collisions(&registry2);
        assert_eq!(collisions.len(), 1);
        assert_eq!(collisions[0].0, 0x1000);
        assert_eq!(collisions[0].1, "engine_a");
        assert_eq!(collisions[0].2, "engine_b");
    }

    #[test]
    fn canonical_operation_codes_have_no_collisions() {
        let mut builder = OperationRegistryBuilder::new();
        // Register all canonical codes
        let codes: Vec<(u16, &str, &str)> = vec![
            (MM_EXECUTE, "memory_manager", "execute"),
            (POLICY_DECIDE, "policy_engine", "decide"),
            (DSS_CALCULATE, "dss_engine", "calculate"),
            (CB_SELECT, "context_budget", "select"),
            (MB_ADMIT, "memory_budget", "admit"),
            (CONSOLIDATE, "consolidation_engine", "consolidate"),
            (SEC_AUTHENTICATE, "security_engine", "authenticate"),
            (L2_SEARCH, "proxicord", "search"),
            (PNG_STATUS, "png_engine", "status"),
            (SYNC_EXECUTE, "synchronization_engine", "execute"),
            (TEMPORAL_INGEST, "temporal_engine", "ingest"),
            (ACCEL_L2_DISTANCE, "acceleration_engine", "l2_distance"),
            (TRUTH_EXECUTE, "truth_engine", "execute"),
            (REPLAY_EXECUTE, "neural_replay_engine", "execute"),
            (INGEST_EXECUTE, "ingestion_engine", "execute"),
            (COG_RETRIEVE, "cognitive_retrieval_engine", "retrieve"),
            (NEMO_GRAPH_OP, "nemotryx_engine", "graph_op"),
            (FAILSAFE_SAFETY_CHECK, "failsafe_engine", "safety_check"),
            (OBS_METRICS, "observability_engine", "metrics"),
        ];
        for (code, engine, op) in &codes {
            let result = builder.register(OperationMeta::simple(engine, op, *code));
            assert!(
                result.is_ok(),
                "Failed to register 0x{:04x} for {}::{}: {:?}",
                code,
                engine,
                op,
                result
            );
        }
        let registry = builder.build();
        assert_eq!(registry.len(), codes.len());
    }
}
