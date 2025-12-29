"""
Command-Line Interface

CLI for XAI-PE Analyzer.
"""

import json
import os
import sys
from pathlib import Path
from typing import Optional

import click
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

from .analyzer import XAIPEAnalyzer
from .model.config import ModelConfig, ModelType


console = Console()


def get_default_model_path() -> Path:
    """Get path to default model directory."""
    # Check for model in package directory first
    pkg_dir = Path(__file__).parent
    model_dir = pkg_dir / "models" / "default"
    
    if model_dir.exists():
        return model_dir
    
    # Check user directory
    user_model_dir = Path.home() / ".xai_pe" / "models" / "default"
    if user_model_dir.exists():
        return user_model_dir
    
    return model_dir  # Return even if doesn't exist


@click.group()
@click.version_option(version="0.1.0", prog_name="XAI-PE Analyzer")
def main():
    """
    XAI-PE Analyzer: Explainable Malware Detection for PE Files
    
    Provides static analysis and explainable predictions for Windows executables.
    """
    pass


@main.command()
@click.argument("path", type=click.Path(exists=True))
@click.option("--explain/--no-explain", default=True, help="Generate SHAP explanations")
@click.option("--output", "-o", type=click.Path(), help="Output file for results (JSON)")
@click.option("--html", type=click.Path(), help="Generate HTML report")
@click.option("--model", "-m", type=click.Path(exists=True), help="Path to trained model")
@click.option("--demo", is_flag=True, help="Use demo model (trains on synthetic data)")
def scan(path: str, explain: bool, output: Optional[str], html: Optional[str], 
         model: Optional[str], demo: bool):
    """
    Scan a PE file or directory for malware.
    
    Examples:
    
        xai-pe scan suspicious.exe
        
        xai-pe scan ./samples/ --output results.json
        
        xai-pe scan malware.exe --html report.html
    """
    path = Path(path)
    
    # Initialize analyzer
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
        transient=True,
    ) as progress:
        progress.add_task("Initializing analyzer...", total=None)
        
        if model:
            analyzer = XAIPEAnalyzer(model_path=model)
        else:
            analyzer = XAIPEAnalyzer()
            
            if demo or not analyzer.classifier.is_fitted:
                progress.add_task("Training demo model...", total=None)
                console.print("[yellow]No trained model found. Training on demo data...[/]")
                analyzer.train_demo(n_samples=5000)
    
    # Scan
    if path.is_file():
        # Single file
        console.print(f"\n🔍 Scanning: [cyan]{path.name}[/]")
        
        try:
            result = analyzer.analyze(str(path), explain=explain, output_html=html)
            analyzer.print_report(result)
            
            if output:
                with open(output, "w") as f:
                    # Clean up for JSON
                    result_clean = {k: v for k, v in result.items() 
                                   if k != "explanation" or not isinstance(v, dict)}
                    if "explanation" in result:
                        result_clean["explanation"] = {
                            k: v for k, v in result["explanation"].items()
                            if k != "shap_values"
                        }
                    json.dump(result_clean, f, indent=2)
                console.print(f"📄 Results saved to [cyan]{output}[/]")
            
            if html:
                console.print(f"📊 HTML report saved to [cyan]{html}[/]")
                
        except Exception as e:
            console.print(f"[red]Error: {e}[/]")
            sys.exit(1)
    
    else:
        # Directory - batch scan
        pe_files = list(path.glob("**/*.exe")) + list(path.glob("**/*.dll"))
        
        if not pe_files:
            console.print("[yellow]No PE files (.exe, .dll) found in directory[/]")
            return
        
        console.print(f"\n🔍 Found {len(pe_files)} PE files to scan")
        
        results = analyzer.analyze_batch(
            [str(f) for f in pe_files],
            explain=explain,
            output_json=output
        )
        
        # Summary
        malware_count = sum(1 for r in results if r.get("prediction") == 1)
        benign_count = sum(1 for r in results if r.get("prediction") == 0)
        error_count = sum(1 for r in results if "error" in r)
        
        console.print(f"\n📊 Scan Complete:")
        console.print(f"   [red]Malware: {malware_count}[/]")
        console.print(f"   [green]Benign: {benign_count}[/]")
        if error_count:
            console.print(f"   [yellow]Errors: {error_count}[/]")


@main.command()
@click.argument("file_path", type=click.Path(exists=True))
@click.option("--output", "-o", type=click.Path(), default="explanation.html",
              help="Output HTML file path")
@click.option("--model", "-m", type=click.Path(exists=True), help="Path to trained model")
@click.option("--demo", is_flag=True, help="Use demo model")
def explain(file_path: str, output: str, model: Optional[str], demo: bool):
    """
    Generate detailed explanation report for a PE file.
    
    Creates an HTML report with SHAP visualizations explaining the prediction.
    
    Examples:
    
        xai-pe explain suspicious.exe --output report.html
    """
    # Initialize analyzer
    if model:
        analyzer = XAIPEAnalyzer(model_path=model)
    else:
        analyzer = XAIPEAnalyzer()
        if demo or not analyzer.classifier.is_fitted:
            console.print("[yellow]Training demo model...[/]")
            analyzer.train_demo(n_samples=5000)
    
    console.print(f"\n🔍 Analyzing: [cyan]{Path(file_path).name}[/]")
    
    try:
        result = analyzer.analyze(file_path, explain=True, output_html=output)
        analyzer.print_report(result)
        console.print(f"\n📊 HTML report saved to [cyan]{output}[/]")
        
    except Exception as e:
        console.print(f"[red]Error: {e}[/]")
        sys.exit(1)


@main.command()
@click.option("--demo", is_flag=True, help="Train on synthetic demo data")
@click.option("--data-dir", "-d", type=click.Path(exists=True), 
              help="Path to EMBER dataset directory")
@click.option("--output", "-o", type=click.Path(), default="./models/trained",
              help="Output directory for trained model")
@click.option("--gpu/--no-gpu", default=True, help="Use GPU acceleration")
@click.option("--samples", "-n", type=int, default=10000, 
              help="Number of samples for demo training")
@click.option("--model-type", type=click.Choice(["xgboost", "lightgbm"]), 
              default="xgboost", help="Model type to train")
def train(demo: bool, data_dir: Optional[str], output: str, gpu: bool, 
          samples: int, model_type: str):
    """
    Train a malware classifier.
    
    Can train on synthetic demo data (--demo) or the EMBER dataset (--data-dir).
    
    Examples:
    
        xai-pe train --demo --output ./models/demo
        
        xai-pe train --data-dir ./ember2018/ --gpu --output ./models/ember
    """
    # Configuration
    config = ModelConfig(
        model_type=ModelType.XGBOOST if model_type == "xgboost" else ModelType.LIGHTGBM,
        use_gpu=gpu,
    )
    
    analyzer = XAIPEAnalyzer(config=config)
    
    if demo:
        console.print(f"\n🧪 Training on synthetic demo data ({samples:,} samples)")
        metrics = analyzer.train_demo(n_samples=samples)
        
    elif data_dir:
        console.print(f"\n📚 Training on EMBER dataset from {data_dir}")
        metrics = analyzer.train_ember(data_dir, use_gpu=gpu)
        
    else:
        console.print("[red]Error: Specify --demo or --data-dir[/]")
        sys.exit(1)
    
    # Save model
    analyzer.save_model(output)
    console.print(f"\n✅ Model saved to [cyan]{output}[/]")
    
    # Print metrics
    console.print("\n📊 Training Results:")
    if "train" in metrics:
        console.print(f"   Train AUC: {metrics['train'].get('train_auc', 'N/A'):.4f}")
    if "test" in metrics:
        console.print(f"   Test AUC: {metrics['test'].get('auc', 'N/A'):.4f}")
        console.print(f"   Test Accuracy: {metrics['test'].get('accuracy', 'N/A'):.4f}")
        console.print(f"   Test F1: {metrics['test'].get('f1', 'N/A'):.4f}")


@main.command()
@click.option("--model", "-m", type=click.Path(exists=True), help="Model to inspect")
@click.option("--top", "-n", type=int, default=20, help="Number of top features to show")
@click.option("--demo", is_flag=True, help="Use demo model")
def features(model: Optional[str], top: int, demo: bool):
    """
    Show top important features from a trained model.
    
    Examples:
    
        xai-pe features --model ./models/trained --top 20
    """
    if model:
        analyzer = XAIPEAnalyzer(model_path=model)
    else:
        analyzer = XAIPEAnalyzer()
        if demo or not analyzer.classifier.is_fitted:
            console.print("[yellow]Training demo model...[/]")
            analyzer.train_demo(n_samples=5000)
    
    from rich.table import Table
    
    table = Table(title="Top Feature Importance")
    table.add_column("#", style="dim", width=4)
    table.add_column("Feature", style="cyan")
    table.add_column("Importance", justify="right")
    
    top_features = analyzer.get_feature_importance(top)
    
    for i, (name, importance) in enumerate(top_features, 1):
        table.add_row(str(i), name, f"{importance:.4f}")
    
    console.print(table)


@main.command()
def info():
    """
    Show system and package information.
    """
    import platform
    
    console.print("\n[bold]XAI-PE Analyzer Information[/]")
    console.print("=" * 40)
    
    console.print(f"\nSystem:")
    console.print(f"  Python: {platform.python_version()}")
    console.print(f"  OS: {platform.system()} {platform.release()}")
    
    console.print(f"\nPackages:")
    
    packages = [
        ("pefile", "pefile"),
        ("xgboost", "xgboost"),
        ("lightgbm", "lightgbm"),
        ("shap", "shap"),
        ("numpy", "numpy"),
        ("sklearn", "scikit-learn"),
    ]
    
    for name, display in packages:
        try:
            mod = __import__(name)
            version = getattr(mod, "__version__", "unknown")
            console.print(f"  {display}: {version}")
        except ImportError:
            console.print(f"  {display}: [red]not installed[/]")
    
    # GPU status
    console.print(f"\nGPU Status:")
    try:
        import xgboost as xgb
        config = ModelConfig(use_gpu=True)
        try:
            xgb.XGBClassifier(tree_method="gpu_hist", device="cuda")
            console.print("  XGBoost GPU: [green]Available[/]")
        except Exception:
            console.print("  XGBoost GPU: [yellow]Not available[/]")
    except ImportError:
        console.print("  XGBoost: [red]Not installed[/]")
    
    console.print()


if __name__ == "__main__":
    main()
