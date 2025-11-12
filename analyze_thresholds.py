#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Script de análisis para visualizar distribuciones de distancia por account_hash.

Carga threshold_stats.json y genera reportes y gráficos.
"""
import json
import argparse
from pathlib import Path
from typing import Dict, List, Optional

try:
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    HAS_PLOTTING = True
except ImportError:
    HAS_PLOTTING = False
    print("[WARN] Pandas/Matplotlib no disponibles. Solo modo texto.")


def load_threshold_stats(path: str) -> Dict:
    """Carga el archivo de estadísticas."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def print_summary(stats: Dict) -> None:
    """Imprime resumen de las estadísticas."""
    print("\n" + "="*80)
    print("RESUMEN DE UMBRALES ADAPTATIVOS")
    print("="*80)
    
    total_accounts = len(stats)
    total_clusters = sum(
        len(clusters)
        for account_stats in stats.values()
        for clusters in account_stats.values()
        if isinstance(clusters, list)
    )
    
    print(f"\nClientes (account_hash): {total_accounts}")
    print(f"Clusters totales: {total_clusters}")
    
    print("\n" + "-"*80)
    print("Detalles por cliente:")
    print("-"*80)
    
    for account_hash, account_data in sorted(stats.items()):
        print(f"\n📊 {account_hash}")
        
        for centroid_type, clusters_list in sorted(account_data.items()):
            if not isinstance(clusters_list, list):
                continue
            
            n_clusters = len(clusters_list)
            
            # Consolidar estadísticas
            p95_values = [c["p95"] for c in clusters_list]
            p75_values = [c["p75"] for c in clusters_list]
            means = [c["mean"] for c in clusters_list]
            stds = [c["std"] for c in clusters_list]
            max_vals = [c["max"] for c in clusters_list]
            counts = [c["count"] for c in clusters_list]
            
            max_p95 = max(p95_values)
            avg_p95 = sum(p95_values) / len(p95_values)
            max_mean = max(means)
            avg_mean = sum(means) / len(means)
            total_count = sum(counts)
            
            print(f"  ├─ {centroid_type} (clusters: {n_clusters})")
            print(f"  │  ├─ P95 máximo: {max_p95:.2f}")
            print(f"  │  ├─ P95 promedio: {avg_p95:.2f}")
            print(f"  │  ├─ Distancia media máxima: {max_mean:.2f}")
            print(f"  │  ├─ Distancia media promedio: {avg_mean:.2f}")
            print(f"  │  └─ Transacciones de entrenamiento: {total_count}")


def print_detailed_report(stats: Dict) -> None:
    """Imprime reporte detallado cluster por cluster."""
    print("\n" + "="*80)
    print("REPORTE DETALLADO POR CLUSTER")
    print("="*80)
    
    for account_hash, account_data in sorted(stats.items()):
        print(f"\n📍 Account: {account_hash}")
        
        for centroid_type, clusters_list in sorted(account_data.items()):
            if not isinstance(clusters_list, list):
                continue
            
            print(f"\n  Tipo: {centroid_type}")
            print(f"  {'Cluster':<8} {'P95':<10} {'P75':<10} {'Media':<10} {'Std':<10} {'Max':<10} {'Count':<8}")
            print(f"  {'-'*66}")
            
            for i, cluster_stat in enumerate(clusters_list):
                print(f"  {i:<8} {cluster_stat['p95']:<10.2f} {cluster_stat['p75']:<10.2f} "
                      f"{cluster_stat['mean']:<10.2f} {cluster_stat['std']:<10.2f} "
                      f"{cluster_stat['max']:<10.2f} {cluster_stat['count']:<8}")


def generate_plots(stats: Dict, output_dir: str = ".") -> None:
    """Genera gráficos de distribución."""
    if not HAS_PLOTTING:
        print("[WARN] Matplotlib no disponible. Saltando gráficos.")
        return
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Gráfico 1: Distribución de P95 por account_hash
    p95_data = []
    for account_hash, account_data in stats.items():
        for centroid_type, clusters_list in account_data.items():
            if isinstance(clusters_list, list):
                for cluster in clusters_list:
                    p95_data.append({
                        "account_hash": account_hash[:8] + "...",  # Truncar para legibilidad
                        "centroid_type": centroid_type,
                        "p95": cluster["p95"],
                        "mean": cluster["mean"],
                        "std": cluster["std"]
                    })
    
    if p95_data:
        df = pd.DataFrame(p95_data)
        
        # Gráfico de cajas por tipo
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        sns.boxplot(data=df, x="centroid_type", y="p95", ax=axes[0])
        axes[0].set_title("Distribución de P95 por Tipo de Centroide")
        axes[0].set_ylabel("P95 (distancia)")
        
        sns.boxplot(data=df, x="centroid_type", y="mean", ax=axes[1])
        axes[1].set_title("Distribución de Media por Tipo de Centroide")
        axes[1].set_ylabel("Media (distancia)")
        
        plt.tight_layout()
        output_file = output_path / "threshold_distribution.png"
        plt.savefig(output_file, dpi=100)
        print(f"✅ Gráfico guardado: {output_file}")
        plt.close()
        
        # Gráfico de scatter: P95 vs Media
        fig, ax = plt.subplots(figsize=(10, 6))
        for centroid_type in df["centroid_type"].unique():
            data = df[df["centroid_type"] == centroid_type]
            ax.scatter(data["mean"], data["p95"], label=centroid_type, alpha=0.6, s=100)
        
        ax.set_xlabel("Distancia Media")
        ax.set_ylabel("P95")
        ax.set_title("Relación entre Media y P95")
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        output_file = output_path / "p95_vs_mean.png"
        plt.savefig(output_file, dpi=100)
        print(f"✅ Gráfico guardado: {output_file}")
        plt.close()


def export_to_csv(stats: Dict, output_file: str = "threshold_stats_export.csv") -> None:
    """Exporta estadísticas a CSV."""
    if not HAS_PLOTTING:
        print("[WARN] Pandas no disponible. Saltando exportación a CSV.")
        return
    
    rows = []
    for account_hash, account_data in stats.items():
        for centroid_type, clusters_list in account_data.items():
            if isinstance(clusters_list, list):
                for i, cluster in enumerate(clusters_list):
                    rows.append({
                        "account_hash": account_hash,
                        "centroid_type": centroid_type,
                        "cluster_id": i,
                        "p95": cluster["p95"],
                        "p75": cluster["p75"],
                        "mean": cluster["mean"],
                        "std": cluster["std"],
                        "max": cluster["max"],
                        "count": cluster["count"]
                    })
    
    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(output_file, index=False)
        print(f"✅ CSV guardado: {output_file}")


def main():
    parser = argparse.ArgumentParser(
        description="Analiza y visualiza distribuciones de distancia por account_hash"
    )
    parser.add_argument(
        "--stats",
        default="rba_plus_system/data_test/threshold_stats.json",
        help="Ruta al archivo threshold_stats.json"
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Mostrar resumen"
    )
    parser.add_argument(
        "--detailed",
        action="store_true",
        help="Mostrar reporte detallado"
    )
    parser.add_argument(
        "--plots",
        action="store_true",
        help="Generar gráficos"
    )
    parser.add_argument(
        "--csv",
        action="store_true",
        help="Exportar a CSV"
    )
    parser.add_argument(
        "--output-dir",
        default=".",
        help="Directorio para guardar gráficos"
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Ejecutar todos los análisis"
    )
    
    args = parser.parse_args()
    
    # Cargar stats
    stats_path = Path(args.stats)
    if not stats_path.exists():
        print(f"❌ Archivo no encontrado: {args.stats}")
        return
    
    stats = load_threshold_stats(str(stats_path))
    print(f"✅ Cargadas estadísticas para {len(stats)} clientes")
    
    # Ejecutar análisis
    if args.all or args.summary:
        print_summary(stats)
    
    if args.all or args.detailed:
        print_detailed_report(stats)
    
    if args.all or args.plots:
        generate_plots(stats, args.output_dir)
    
    if args.all or args.csv:
        export_to_csv(stats)


if __name__ == "__main__":
    main()
