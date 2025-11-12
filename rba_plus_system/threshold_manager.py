# -*- coding: utf-8 -*-
"""
Gestor de umbrales adaptativos por account_hash.

Carga estadísticas de entrenamiento (p95, media, desv_std) y proporciona
métodos para evaluar si una distancia es "normal" o "anómala" para cada cliente.
"""
import json
import logging
from typing import Dict, Optional, Any
from pathlib import Path

logger = logging.getLogger("threshold_manager")


class ThresholdManager:
    """
    Gestiona umbrales adaptativos de distancia por account_hash y tipo de centroide.
    
    Permite definir políticas de decisión basadas en estadísticas de entrenamiento.
    """
    
    def __init__(self, stats_path: str = "rba_plus_system/data_test/threshold_stats.json"):
        """
        Carga las estadísticas de distancias de entrenamiento.
        
        Args:
            stats_path: Ruta al archivo JSON con las estadísticas por account_hash
        """
        self.stats_path = Path(stats_path)
        self.threshold_stats: Dict[str, Dict[str, Any]] = {}
        
        if self.stats_path.exists():
            with open(self.stats_path, "r", encoding="utf-8") as f:
                self.threshold_stats = json.load(f)
            logger.info(f"Umbrales cargados para {len(self.threshold_stats)} clientes")
        else:
            logger.warning(f"No se encontró archivo de umbrales en {stats_path}")
    
    def get_thresholds_for_account(self, account_hash: str, centroid_type: str) -> Optional[Dict[str, float]]:
        """
        Devuelve los umbrales (p95, mean, std) para un account_hash y tipo específico.
        
        Args:
            account_hash: Hash de la cuenta
            centroid_type: Tipo de centroide ('safe_centroid', 'fraud_centroid', etc)
        
        Returns:
            Dict con claves: p95, p75, mean, std, max, count
            None si no hay datos para esa combinación
        """
        if account_hash not in self.threshold_stats:
            logger.warning(f"No hay umbrales para account_hash={account_hash}")
            return None
        
        type_stats = self.threshold_stats[account_hash].get(centroid_type)
        if not type_stats:
            logger.warning(f"No hay umbrales para {account_hash}/{centroid_type}")
            return None
        
        # Si hay múltiples clusters para este tipo, consolidar estadísticas
        # (usar el máximo p95 para ser conservador)
        if isinstance(type_stats, list) and len(type_stats) > 0:
            consolidated = {
                "p95": max([c["p95"] for c in type_stats]),
                "p75": max([c["p75"] for c in type_stats]),
                "mean": sum([c["mean"] for c in type_stats]) / len(type_stats),
                "std": sum([c["std"] for c in type_stats]) / len(type_stats),
                "max": max([c["max"] for c in type_stats]),
                "count": sum([c["count"] for c in type_stats]),
                "n_clusters": len(type_stats)
            }
            return consolidated
        
        return None
    
    def evaluate_distance(self,
                         distance: float,
                         account_hash: str,
                         centroid_type: str,
                         percentile_threshold: str = "p95") -> Dict[str, Any]:
        """
        Evalúa si una distancia es anómala basándose en umbrales adaptativos.
        
        Args:
            distance: Distancia euclidiana calculada
            account_hash: Hash de la cuenta
            centroid_type: Tipo de centroide
            percentile_threshold: Qué percentil usar como umbral ('p95', 'p75', 'mean+2*std')
        
        Returns:
            Dict con:
                - is_anomaly: bool (True si la distancia está fuera del rango esperado)
                - threshold: float (el valor de umbral usado)
                - distance: float (la distancia evaluada)
                - reasoning: str (explicación)
                - confidence: float (0-1, qué tan seguro estamos)
        """
        thresholds = self.get_thresholds_for_account(account_hash, centroid_type)
        
        # Si no hay umbrales, ser conservador y marcar como anómala
        if thresholds is None:
            return {
                "is_anomaly": True,
                "threshold": None,
                "distance": distance,
                "reasoning": f"Sin umbrales de referencia para {account_hash}/{centroid_type}",
                "confidence": 0.5,
                "policy": "unknown_account"
            }
        
        # Seleccionar el umbral según la política
        if percentile_threshold == "p95":
            threshold = thresholds["p95"]
            policy_name = "p95"
        elif percentile_threshold == "p75":
            threshold = thresholds["p75"]
            policy_name = "p75"
        elif percentile_threshold == "mean+2*std":
            threshold = thresholds["mean"] + 2 * thresholds["std"]
            policy_name = "mean+2*std"
        else:
            threshold = thresholds["p95"]
            policy_name = "p95 (default)"
        
        # Evaluación
        is_anomaly = distance > threshold
        
        # Calcular confianza basada en qué tan lejos está del umbral
        if not is_anomaly:
            # Si está dentro, confianza = qué tan cerca del centro está (1 = muy cerca, 0.5 = cerca del umbral)
            confidence = 0.5 + 0.5 * (1.0 - (distance / threshold)) if threshold > 0 else 0.95
        else:
            # Si está fuera, confianza = qué tan lejos está del umbral
            ratio = distance / threshold if threshold > 0 else 1.0
            confidence = min(0.95, 0.5 + 0.45 * min(ratio / 2.0, 1.0))  # Máx 0.95 para ser conservador
        
        confidence = max(0.0, min(1.0, confidence))  # Clamp a [0, 1]
        
        # Construir reasoning
        if is_anomaly:
            reasoning = (f"Distancia {distance:.2f} supera umbral {percentile_threshold}={threshold:.2f} "
                        f"({(distance/threshold - 1)*100:.1f}% más allá)")
        else:
            reasoning = (f"Distancia {distance:.2f} dentro de umbral {percentile_threshold}={threshold:.2f} "
                        f"({(1 - distance/threshold)*100:.1f}% del margen)")
        
        return {
            "is_anomaly": is_anomaly,
            "threshold": threshold,
            "distance": distance,
            "reasoning": reasoning,
            "confidence": confidence,
            "policy": policy_name,
            "stats": thresholds
        }
    
    def decide_with_adaptive_thresholds(self,
                                       distance: float,
                                       account_hash: str,
                                       centroid_type: str,
                                       safe_percentile: str = "p95",
                                       fraud_percentile: str = "p75") -> Dict[str, Any]:
        """
        Toma una decisión final usando umbrales adaptativos diferenciados por tipo.
        
        Args:
            distance: Distancia euclidiana
            account_hash: Hash de la cuenta
            centroid_type: Tipo de centroide
            safe_percentile: Percentil para safe_centroid (más tolerante)
            fraud_percentile: Percentil para fraud_centroid (más estricto)
        
        Returns:
            Dict con:
                - decision: "CONFIABLE" | "DESAFIAR"
                - distance: float
                - centroid_type: str
                - evaluation: dict con detalles
                - message: str explicativo
        """
        # Seleccionar percentil según tipo
        if "fraud" in centroid_type.lower():
            percentile_to_use = fraud_percentile
        else:
            percentile_to_use = safe_percentile
        
        evaluation = self.evaluate_distance(
            distance=distance,
            account_hash=account_hash,
            centroid_type=centroid_type,
            percentile_threshold=percentile_to_use
        )
        
        if centroid_type == "fraud_centroid":
            # Fraud es siempre desafío
            return {
                "decision": "DESAFIAR",
                "distance": distance,
                "centroid_type": centroid_type,
                "evaluation": evaluation,
                "message": "Patrón de fraude conocido."
            }
        
        elif centroid_type == "safe_centroid":
            if evaluation["is_anomaly"]:
                return {
                    "decision": "DESAFIAR",
                    "distance": distance,
                    "centroid_type": centroid_type,
                    "evaluation": evaluation,
                    "message": f"Anomalía detectada: {evaluation['reasoning']}"
                }
            else:
                return {
                    "decision": "CONFIABLE",
                    "distance": distance,
                    "centroid_type": centroid_type,
                    "evaluation": evaluation,
                    "message": f"Comportamiento normal: {evaluation['reasoning']}"
                }
        
        else:
            # Tipo desconocido
            return {
                "decision": "DESAFIAR",
                "distance": distance,
                "centroid_type": centroid_type,
                "evaluation": evaluation,
                "message": f"Tipo de centroide desconocido: {centroid_type}"
            }
