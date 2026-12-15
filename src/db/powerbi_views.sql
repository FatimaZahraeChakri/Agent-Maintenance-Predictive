-- ==============================================================================
-- Vues SQL analytiques pour Power BI Desktop (PostgreSQL 16)
-- Exécuter ce script une fois sur la base PostgreSQL après création des tables.
-- ==============================================================================

-- 1. Vue détaillée des prédictions et diagnostics pour les graphiques temporels
CREATE OR REPLACE VIEW v_powerbi_predictions_kpi AS
SELECT
    sp.id AS prediction_id,
    sp.machine_id,
    m.machine_type,
    m.location,
    sp.air_temperature,
    sp.process_temperature,
    sp.rotational_speed,
    sp.torque,
    sp.tool_wear,
    sp.temp_diff_k,
    sp.power_w,
    sp.wear_torque_min_nm,
    sp.is_failure_predicted,
    sp.failure_probability,
    sp.is_anomaly_detected,
    sp.anomaly_score,
    sp.severity,
    sp.interpretation_source,
    sp.created_at
FROM sensor_predictions sp
JOIN machines m ON m.machine_id = sp.machine_id;

-- 2. Vue synthétique de l'état actuel de chaque machine (dernier diagnostic)
CREATE OR REPLACE VIEW v_powerbi_machine_health AS
SELECT DISTINCT ON (m.machine_id)
    m.machine_id,
    m.machine_type,
    m.location,
    sp.severity AS latest_severity,
    sp.failure_probability AS latest_failure_probability,
    sp.anomaly_score AS latest_anomaly_score,
    sp.is_anomaly_detected AS latest_is_anomaly,
    sp.tool_wear AS latest_tool_wear,
    sp.created_at AS last_check_at
FROM machines m
LEFT JOIN sensor_predictions sp ON sp.machine_id = m.machine_id
ORDER BY m.machine_id, sp.created_at DESC, sp.id DESC;

-- 3. Vue des ordres de travail et suivi des validations humaines
CREATE OR REPLACE VIEW v_powerbi_work_orders AS
SELECT
    wo.work_order_id,
    wo.machine_id,
    m.machine_type,
    m.location,
    wo.priority,
    wo.status,
    wo.recommended_action,
    wo.operator_comment,
    sp.failure_probability,
    sp.anomaly_score,
    sp.severity,
    wo.created_at,
    wo.updated_at
FROM work_orders wo
JOIN machines m ON m.machine_id = wo.machine_id
JOIN sensor_predictions sp ON sp.id = wo.prediction_id;

