# run_pipeline.py
"""
Master Pipeline Orchestrator for:
Machine Learning-Based Bottleneck Prediction and Lean Optimization of a Manufacturing Production Line

Usage:
    python run_pipeline.py --all           # Run data gen, training, eval, and print demo
    python run_pipeline.py --dashboard     # Launch interactive Streamlit decision dashboard
    python run_pipeline.py --demo          # Run quick terminal inference demo
"""

import sys
import argparse
import subprocess
from pathlib import Path
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

console = Console()

def run_command(cmd, desc):
    console.print(f"\n[bold cyan]➔ {desc}...[/bold cyan]")
    res = subprocess.run(cmd, shell=True)
    if res.returncode != 0:
        console.print(f"[bold red]❌ Failed: {desc}[/bold red]")
        sys.exit(res.returncode)
    console.print(f"[bold green]✔ Completed: {desc}[/bold green]")

def run_terminal_demo():
    console.print(Panel.fit(
        "[bold green]SmartLean AI: Automotive Manufacturing Bottleneck Predictor[/bold green]\n"
        "[italic]Machine Learning + Lean Manufacturing Decision Support System[/italic]",
        border_style="green"
    ))
    
    from src.data_pipeline import prepare_train_test_data
    from src.ml.predictor import BottleneckPredictor
    from src.lean.vsm_generator import generate_value_stream_map
    from src.lean.line_balancer import optimize_workload_rebalancing
    from config import WORKSTATIONS, TAKT_TIME_TARGET
    
    _, test_df = prepare_train_test_data()
    latest_ts = test_df["timestamp"].max()
    snapshot = test_df[test_df["timestamp"] == latest_ts]
    
    predictor = BottleneckPredictor()
    pred_res = predictor.predict_line_bottleneck(snapshot)
    
    # 1. Predictions Table
    table = Table(title=f"Shop-Floor Workstation Status & 2-Hour ML Bottleneck Predictions (Snapshot: {latest_ts})")
    table.add_column("Station ID", style="cyan")
    table.add_column("Station Name", style="bold white")
    table.add_column("Current C/T (min)", justify="right")
    table.add_column("Util (%)", justify="right")
    table.add_column("Buffer (%)", justify="right")
    table.add_column("ML Prediction (2h)", style="bold")
    table.add_column("High-Risk Prob", justify="right")
    table.add_column("Early Warning Alert", style="yellow")
    
    for st in pred_res["station_details"]:
        risk = st["prediction"]
        risk_style = "[bold red]High Risk[/bold red]" if risk == "High Risk" else (
            "[bold yellow]Medium Risk[/bold yellow]" if risk == "Medium Risk" else "[bold green]Normal[/bold green]"
        )
        alert = "🚨 RISK IN 2H" if st["is_early_warning"] else "OK"
        table.add_row(
            st["workstation_id"],
            st["workstation_name"],
            f"{st['current_cycle_time']:.2f}",
            f"{st['machine_utilization_pct']:.1f}%",
            f"{st['buffer_fill_pct']:.1f}%",
            risk_style,
            f"{st['p_high']:.1f}%",
            alert
        )
        
    console.print(table)
    
    # 2. Line Critical Alert
    console.print(Panel(
        f"[bold red]CRITICAL BOTTLENECK ALERT (2 Hours Lead Time):[/bold red]\n"
        f"Station: [bold white]{pred_res['predicted_bottleneck_station_name']}[/bold white] "
        f"(Risk Probability: [bold red]{pred_res['probability_pct']}%[/bold red])\n"
        f"Primary Trigger: Actual cycle time creeping above Takt Time with buffer saturation.",
        title="⚠️ Early Warning Dispatch",
        border_style="red"
    ))
    
    # 3. Prescriptive Kaizen Actions
    console.print("\n[bold yellow]PRESCRIBED LEAN KAIZEN ACTIONS:[/bold yellow]")
    crit_st_data = next(s for s in pred_res["station_details"] if s["workstation_name"] == pred_res["predicted_bottleneck_station_name"])
    for idx, r in enumerate(crit_st_data["kaizen_recommendations"]):
        console.print(f"  [bold cyan]Action {idx+1} ({r['lean_tool']}):[/bold cyan] {r['action']}")
        console.print(f"  [dim green]↳ Expected Impact:[/dim green] {r['expected_impact']}\n")
        
    # 4. Line Balancing Optimization
    cts = {row["workstation_id"]: row["actual_cycle_time"] for _, row in snapshot.iterrows()}
    rebal = optimize_workload_rebalancing(cts, target_takt_time=TAKT_TIME_TARGET)
    console.print(Panel(
        f"[bold green]Line Balancing Optimization Impact:[/bold green]\n"
        f"Line Efficiency: [bold]{rebal['before_metrics']['line_efficiency_pct']}%[/bold] ➔ [bold green]{rebal['after_metrics']['line_efficiency_pct']}%[/bold green] (+{rebal['efficiency_improvement_pts']} pts)\n"
        f"Balance Delay:   {rebal['before_metrics']['balance_delay_pct']}% ➔ [bold green]{rebal['after_metrics']['balance_delay_pct']}%[/bold green]\n"
        f"Throughput:      {rebal['throughput_units_per_hour_before']} UPH ➔ [bold green]{rebal['throughput_units_per_hour_after']} UPH[/bold green] ([bold green]+{rebal['throughput_gain_pct']}%[/bold green])",
        title="📐 Lean Workload Leveling",
        border_style="blue"
    ))

def main():
    parser = argparse.ArgumentParser(description="Bottleneck Prediction & Lean Optimization Pipeline")
    parser.add_argument("--generate-data", action="store_true", help="Generate synthetic manufacturing logs")
    parser.add_argument("--train", action="store_true", help="Train ML models (RF, XGBoost, CT Forecaster)")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate models and generate SHAP plots")
    parser.add_argument("--demo", action="store_true", help="Run interactive terminal demo")
    parser.add_argument("--dashboard", action="store_true", help="Launch Streamlit web dashboard")
    parser.add_argument("--all", action="store_true", help="Run full pipeline end-to-end")
    
    args = parser.parse_args()
    
    # If no arguments provided, show help and run demo
    if not any(vars(args).values()):
        parser.print_help()
        console.print("\nRunning quick demo by default...\n")
        run_terminal_demo()
        return

    if args.all or args.generate_data:
        run_command("python data/synthetic_generator.py", "Generating synthetic production logs")
        run_command("python src/data_pipeline.py", "Engineering manufacturing features")

    if args.all or args.train:
        run_command("python src/ml/train.py", "Training Machine Learning models")

    if args.all or args.evaluate:
        run_command("python src/ml/evaluate.py", "Evaluating models and generating SHAP diagnostic plots")

    if args.all or args.demo:
        run_terminal_demo()

    if args.dashboard:
        console.print("\n[bold green]Launching Streamlit Dashboard...[/bold green]")
        subprocess.run("streamlit run dashboard/app.py", shell=True)

if __name__ == "__main__":
    main()

