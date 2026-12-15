"""Orchestration de l'agent de maintenance prédictive avec LangGraph."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Dict, Literal
import uuid

_PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from src.agent.llm import generate_maintenance_interpretation
from src.agent.state import MaintenanceAgentState
from src.agent.tools import (
    analyze_physical_risks,
    create_work_order_draft,
    evaluate_machine_ml,
)


def node_collect_and_predict_ml(state: MaintenanceAgentState) -> Dict[str, Any]:
    """Nœud 1 : Exécute le pipeline ML (prétraitement + Isolation Forest + Random Forest)."""
    readings = state["sensor_readings"]
    ml_result = evaluate_machine_ml(
        machine_type=str(readings["Type"]),
        air_temperature=float(readings["air_temperature"]),
        process_temperature=float(readings["process_temperature"]),
        rotational_speed=int(readings["rotational_speed"]),
        torque=float(readings["torque"]),
        tool_wear=int(readings["tool_wear"]),
    )
    return {"ml_prediction": ml_result}


def node_diagnose_physical_causes(state: MaintenanceAgentState) -> Dict[str, Any]:
    """Nœud 2 : Croise les scores ML avec les lois physiques AI4I et fixe la sévérité."""
    risk_analysis = analyze_physical_risks(
        sensor_readings=state["sensor_readings"],
        ml_prediction=state["ml_prediction"],
    )
    update: Dict[str, Any] = {
        "suspected_modes": risk_analysis["suspected_modes"],
        "diagnostic_findings": risk_analysis["diagnostic_findings"],
        "severity": risk_analysis["severity"],
        "requires_work_order": risk_analysis["requires_work_order"],
    }
    if not risk_analysis["requires_work_order"]:
        update["work_order"] = None
        update["approval_status"] = "NOT_REQUIRED"
    return update


def node_generate_recommendations(state: MaintenanceAgentState) -> Dict[str, Any]:
    """Nœud 3 : Rédige le diagnostic humain et les recommandations (Gemini ou fallback)."""
    return generate_maintenance_interpretation(
        machine_id=state["machine_id"],
        sensor_readings=state["sensor_readings"],
        ml_prediction=state["ml_prediction"],
        suspected_modes=state["suspected_modes"],
        diagnostic_findings=state["diagnostic_findings"],
        severity=state["severity"],
    )


def route_after_recommendations(
    state: MaintenanceAgentState,
) -> Literal["draft_work_order", "__end__"]:
    """Arête conditionnelle : prépare un ordre de travail uniquement si nécessaire."""
    if state.get("requires_work_order", False):
        return "draft_work_order"
    return "__end__"


def node_draft_work_order(state: MaintenanceAgentState) -> Dict[str, Any]:
    """Nœud 4 : Prépare un ordre de travail simulé en attente de validation."""
    recommendations = state.get("recommendations", [])
    primary_action = (
        recommendations[0]
        if recommendations
        else "Inspection technique immédiate de la machine."
    )
    work_order = create_work_order_draft(
        machine_id=state["machine_id"],
        severity=state["severity"],
        suspected_modes=state["suspected_modes"],
        recommended_action=primary_action,
    )
    return {
        "work_order": work_order,
        "approval_status": "PENDING_APPROVAL",
    }


def node_human_approval_gate(state: MaintenanceAgentState) -> Dict[str, Any]:
    """Nœud 5 (Human-in-the-Loop) : Met l'agent en pause jusqu'à décision de l'opérateur."""
    work_order = state["work_order"]
    human_response = interrupt(
        {
            "message": (
                f"Validation requise pour l'ordre de travail {work_order['work_order_id']} "
                f"sur la machine {state['machine_id']} (sévérité : {state['severity']})."
            ),
            "work_order": work_order,
            "diagnosis_summary": state.get("diagnosis_summary", ""),
            "recommendations": state.get("recommendations", []),
        }
    )

    if isinstance(human_response, dict):
        raw_decision = str(human_response.get("decision", "rejected")).strip().lower()
        comment = str(human_response.get("comment", "")).strip() or None
    else:
        raw_decision = str(human_response).strip().lower()
        comment = None

    is_approved = raw_decision in {"approved", "approve", "oui", "valider", "yes"}
    final_status = "APPROVED" if is_approved else "REJECTED"

    updated_work_order = dict(work_order)
    updated_work_order["status"] = final_status
    updated_work_order["operator_comment"] = comment

    return {
        "work_order": updated_work_order,
        "approval_status": final_status,
        "operator_decision": final_status,
        "operator_comment": comment,
    }


def build_maintenance_graph(checkpointer: Any | None = None) -> Any:
    """Construit et compile le graphe d'état LangGraph avec mémoire de checkpoint."""
    workflow = StateGraph(MaintenanceAgentState)

    workflow.add_node("collect_and_predict_ml", node_collect_and_predict_ml)
    workflow.add_node("diagnose_physical_causes", node_diagnose_physical_causes)
    workflow.add_node("generate_recommendations", node_generate_recommendations)
    workflow.add_node("draft_work_order", node_draft_work_order)
    workflow.add_node("human_approval_gate", node_human_approval_gate)

    workflow.add_edge(START, "collect_and_predict_ml")
    workflow.add_edge("collect_and_predict_ml", "diagnose_physical_causes")
    workflow.add_edge("diagnose_physical_causes", "generate_recommendations")
    workflow.add_conditional_edges(
        "generate_recommendations",
        route_after_recommendations,
        {
            "draft_work_order": "draft_work_order",
            "__end__": END,
        },
    )
    workflow.add_edge("draft_work_order", "human_approval_gate")
    workflow.add_edge("human_approval_gate", END)

    memory = checkpointer if checkpointer is not None else MemorySaver()
    return workflow.compile(checkpointer=memory)


def run_diagnosis(
    machine_id: str,
    sensor_readings: Dict[str, Any],
    thread_id: str | None = None,
    graph: Any | None = None,
) -> Dict[str, Any]:
    """Lance une analyse complète d'une machine.

    Si une intervention est requise, le graphe s'interrompt dans `human_approval_gate`
    et renvoie la clé `__interrupt__` dans le résultat.
    """
    compiled_graph = graph if graph is not None else build_maintenance_graph()
    tid = thread_id or f"thread-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": tid}}

    initial_state: MaintenanceAgentState = {
        "machine_id": machine_id,
        "sensor_readings": sensor_readings,
    }
    result = compiled_graph.invoke(initial_state, config=config)
    return {"thread_id": tid, "state": result}


def resume_work_order_approval(
    graph: Any,
    thread_id: str,
    decision: str,
    comment: str = "",
) -> Dict[str, Any]:
    """Reprend un graphe en pause après validation ou rejet par un opérateur humain."""
    config = {"configurable": {"thread_id": thread_id}}
    resumed_state = graph.invoke(
        Command(resume={"decision": decision, "comment": comment}),
        config=config,
    )
    return {"thread_id": thread_id, "state": resumed_state}


def _demo_cli() -> None:
    """Démonstration en ligne de commande sur 3 scénarios industriels réalistes."""
    graph = build_maintenance_graph()

    scenarios = [
        (
            "M-101 (Fonctionnement nominal)",
            "M-101",
            {
                "Type": "M",
                "air_temperature": 298.5,
                "process_temperature": 309.0,
                "rotational_speed": 1520,
                "torque": 40.0,
                "tool_wear": 45,
            },
            None,
        ),
        (
            "M-204 (Surcharge OSF + Surchauffe HDF)",
            "M-204",
            {
                "Type": "L",
                "air_temperature": 303.0,
                "process_temperature": 311.0,
                "rotational_speed": 1300,
                "torque": 62.0,
                "tool_wear": 195,
            },
            ("approved", "Intervention planifiée équipe matin."),
        ),
        (
            "M-309 (Usure outil critique TWF >= 200 min)",
            "M-309",
            {
                "Type": "H",
                "air_temperature": 299.0,
                "process_temperature": 309.5,
                "rotational_speed": 1500,
                "torque": 38.0,
                "tool_wear": 225,
            },
            ("rejected", "Pièce en fin de série, changement prévu dans 20 min."),
        ),
    ]

    for title, machine_id, readings, human_action in scenarios:
        print("=" * 72)
        print(f"SCÉNARIO : {title}")
        res = run_diagnosis(machine_id=machine_id, sensor_readings=readings, graph=graph)
        state = res["state"]
        ml = state["ml_prediction"]

        print(f"Source d'interprétation : {state['interpretation_source']}")
        print(
            f"ML -> Panne prob: {ml['failure_probability']:.2%} | "
            f"Anomalie: {ml['is_anomaly_detected']} (score {ml['anomaly_score']:.2%})"
        )
        print(f"Sévérité : {state['severity']} | Modes : {state['suspected_modes']}")
        print(f"Diagnostic : {state['diagnosis_summary']}")
        for idx, rec in enumerate(state["recommendations"], 1):
            print(f"  {idx}. {rec}")

        if "__interrupt__" in state and human_action is not None:
            decision, comment = human_action
            print(
                f"-> PAUSE HUMAN-IN-THE-LOOP : Ordre {state['work_order']['work_order_id']} "
                f"({state['work_order']['status']})"
            )
            resumed = resume_work_order_approval(
                graph=graph,
                thread_id=res["thread_id"],
                decision=decision,
                comment=comment,
            )
            final_wo = resumed["state"]["work_order"]
            print(
                f"-> REPRISE OPÉRATEUR : {final_wo['work_order_id']} -> "
                f"Statut = {final_wo['status']} | Note = {final_wo['operator_comment']}"
            )


if __name__ == "__main__":
    _demo_cli()
