"""
Master Pipeline Runner

Starts all ML pipeline components in a single terminal:
- Data Producer (fetches & pushes to Redis)
- Stream Processor (consumes & engineers features)
- Model Training (trains on accumulated data)
- API Server (serves predictions)
- Drift Detector (monitors data drift)
- Scheduler (triggers retraining on drift)
- MLflow UI (visualizes model metrics)

Usage:
    python run_all.py [components]

Examples:
    python run_all.py                              # Run all components
    python run_all.py producer processor api       # Run specific components
    python run_all.py full                         # Full pipeline with scheduler

Available components:
    - producer: Data fetcher and Redis pusher
    - processor: Redis consumer and feature engineer
    - trainer: XGBoost model trainer
    - api: FastAPI prediction server
    - detector: Drift detection analyzer
    - scheduler: Automated retraining trigger
    - mlflow_ui: MLflow dashboard
    - all: All components (default)
    - full: All + scheduler + mlflow_ui
"""

import os
import sys
import time
import subprocess
import signal
from pathlib import Path
from datetime import datetime
import threading

# Project root
PROJECT_ROOT = Path(__file__).parent.absolute()

# Component info
COMPONENTS = {
    "producer": {
        "name": "📊 Data Producer",
        "script": "data_producer/producer.py",
        "port": None,
        "startup_time": 2
    },
    "processor": {
        "name": "⚙️ Stream Processor",
        "script": "stream_processor/processor.py",
        "port": None,
        "startup_time": 3
    },
    "trainer": {
        "name": "🤖 Model Trainer",
        "script": "model_training/train.py",
        "port": None,
        "startup_time": 5,
        "one_shot": True  # Runs once on startup
    },
    "api": {
        "name": "🌐 API Server",
        "script": "api/main.py",
        "port": 8000,
        "startup_time": 3
    },
    "detector": {
        "name": "🔍 Drift Detector",
        "script": "drift_detector/detector.py",
        "port": None,
        "startup_time": 2,
        "one_shot": True  # Runs once on startup
    },
    "scheduler": {
        "name": "⏰ Retraining Scheduler",
        "script": "retraining_trigger/scheduler.py",
        "port": None,
        "startup_time": 2
    },
    "mlflow_ui": {
        "name": "📈 MLflow Dashboard",
        "script": None,  # Special handling
        "port": 5000,
        "startup_time": 3,
        "command": "mlflow ui --backend-store-uri ./mlruns"
    }
}

# Color codes
class Colors:
    HEADER = '\033[95m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    END = '\033[0m'
    BOLD = '\033[1m'

processes = {}
lock = threading.Lock()

def print_header():
    """Print startup header"""
    print("\n" + "="*80)
    print(Colors.BOLD + Colors.CYAN + "🚀 ML PIPELINE - UNIFIED RUNNER" + Colors.END)
    print("="*80)
    print(f"Project Root: {PROJECT_ROOT}")
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80 + "\n")

def print_component_status(component, status, message=""):
    """Print component status"""
    with lock:
        status_color = {
            "starting": Colors.YELLOW,
            "running": Colors.GREEN,
            "stopped": Colors.RED,
            "error": Colors.RED,
            "ready": Colors.GREEN
        }.get(status, Colors.BLUE)
        
        status_symbol = {
            "starting": "⏳",
            "running": "✅",
            "stopped": "⛔",
            "error": "❌",
            "ready": "✓"
        }.get(status, "•")
        
        comp_info = COMPONENTS.get(component, {})
        comp_name = comp_info.get("name", component)
        
        msg = f"{status_symbol} [{component:12}] {comp_name}"
        if message:
            msg += f" | {message}"
        if comp_info.get("port"):
            msg += f" (Port: {comp_info['port']})"
        
        print(f"{status_color}{msg}{Colors.END}")

def start_component(component):
    """Start a single component"""
    comp_info = COMPONENTS[component]
    print_component_status(component, "starting")
    
    try:
        # Special handling for mlflow_ui
        if component == "mlflow_ui":
            cmd = comp_info["command"].split()
            process = subprocess.Popen(
                cmd,
                cwd=PROJECT_ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
            )
        else:
            script_path = PROJECT_ROOT / comp_info["script"]
            if not script_path.exists():
                print_component_status(component, "error", f"Script not found: {script_path}")
                return False
            
            # Use the virtual environment's Python executable
            python_exe = PROJECT_ROOT / "gpu_env" / "Scripts" / "python.exe"
            if not python_exe.exists():
                python_exe = "python"  # Fallback to system Python
            
            cmd = [str(python_exe), "-u", str(script_path)]
            process = subprocess.Popen(
                cmd,
                cwd=PROJECT_ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                universal_newlines=True
            )
        
        processes[component] = process
        
        # Special handling for one-shot components
        if comp_info.get("one_shot"):
            print_component_status(component, "running", "Running once...")
            # Wait for completion
            stdout, _ = process.communicate(timeout=300)
            if stdout:
                with lock:
                    print(stdout)
            print_component_status(component, "stopped", "One-time execution completed")
            del processes[component]
            return True
        else:
            # Give it time to start and check if it's still running
            time.sleep(comp_info["startup_time"])
            
            if process.poll() is None:
                print_component_status(component, "running")
                return True
            else:
                stdout, stderr = process.communicate()
                error_msg = stdout or stderr
                print_component_status(component, "error", f"Failed to start: {error_msg[:50]}")
                return False
    
    except Exception as e:
        print_component_status(component, "error", str(e)[:50])
        return False

def monitor_components():
    """Monitor running components and print output"""
    while True:
        for component, process in list(processes.items()):
            if process and process.poll() is None:
                # Process still running, read output
                try:
                    line = process.stdout.readline() if hasattr(process, 'stdout') and process.stdout else None
                    if line:
                        with lock:
                            print(f"[{component:12}] {line.rstrip()}")
                except:
                    pass
            else:
                # Process ended
                if component in processes:
                    print_component_status(component, "stopped")
                    del processes[component]
        
        time.sleep(0.1)

def get_startup_order(components_list):
    """Determine startup order - dependencies first"""
    order = []
    
    # Producer -> Processor -> Others
    if "producer" in components_list:
        order.append("producer")
    if "processor" in components_list:
        order.append("processor")
    if "trainer" in components_list:
        order.append("trainer")
    if "detector" in components_list:
        order.append("detector")
    if "api" in components_list:
        order.append("api")
    if "scheduler" in components_list:
        order.append("scheduler")
    if "mlflow_ui" in components_list:
        order.append("mlflow_ui")
    
    return order

def get_components_from_args():
    """Parse command line arguments"""
    if len(sys.argv) < 2:
        return ["producer", "processor", "api"]
    
    arg = sys.argv[1].lower()
    
    if arg == "all":
        return ["producer", "processor", "trainer", "detector", "api"]
    elif arg == "full":
        return ["producer", "processor", "trainer", "detector", "api", "scheduler", "mlflow_ui"]
    elif arg == "quick":
        return ["producer", "processor", "api"]
    elif arg == "monitoring":
        return ["api", "scheduler", "detector", "mlflow_ui"]
    else:
        # Custom list of components
        return [c for c in sys.argv[1:] if c in COMPONENTS]

def print_status_table(components_list):
    """Print table of running components"""
    print("\n" + Colors.BOLD + "📋 PIPELINE COMPONENTS" + Colors.END)
    print("-" * 80)
    for component in components_list:
        comp = COMPONENTS[component]
        port_info = f" → http://localhost:{comp['port']}" if comp.get("port") else ""
        print(f"  {component:15} {comp['name']:30} {port_info}")
    print("-" * 80 + "\n")

def print_help():
    """Print help information"""
    print(__doc__)

def signal_handler(sig, frame):
    """Handle Ctrl+C gracefully"""
    print(f"\n\n{Colors.YELLOW}⏹  Shutting down pipeline...{Colors.END}")
    
    # Terminate all processes
    for component, process in list(processes.items()):
        if process:
            try:
                process.terminate()
                process.wait(timeout=5)
                print_component_status(component, "stopped", "Terminated")
            except:
                process.kill()
                print_component_status(component, "stopped", "Killed")
    
    print(f"\n{Colors.GREEN}✓ All components stopped{Colors.END}\n")
    sys.exit(0)

def main():
    """Main entry point"""
    if "--help" in sys.argv or "-h" in sys.argv:
        print_help()
        return
    
    # Setup signal handler for graceful shutdown
    signal.signal(signal.SIGINT, signal_handler)
    
    print_header()
    
    # Parse components to run
    components_list = get_components_from_args()
    
    if not components_list:
        print(f"{Colors.RED}❌ No valid components specified{Colors.END}")
        print_help()
        sys.exit(1)
    
    print_status_table(components_list)
    
    # Get startup order
    startup_order = get_startup_order(components_list)
    
    print(f"{Colors.CYAN}Starting {len(startup_order)} components...{Colors.END}\n")
    
    # Start components in order
    for component in startup_order:
        if not start_component(component):
            print(f"{Colors.YELLOW}⚠️  Component {component} failed to start but continuing...{Colors.END}\n")
        time.sleep(1)
    
    # Print access information
    print("\n" + "="*80)
    print(Colors.BOLD + "🌐 SERVICE ENDPOINTS" + Colors.END)
    print("="*80)
    for component in startup_order:
        comp = COMPONENTS[component]
        if comp.get("port"):
            print(f"  {comp['name']:30} → http://localhost:{comp['port']}")
    print("="*80 + "\n")
    
    print(f"{Colors.GREEN}✓ Pipeline running! Press Ctrl+C to stop{Colors.END}\n")
    print(f"{Colors.CYAN}📊 Data Flow:{Colors.END}")
    print(f"  Producer → Redis → Processor → PostgreSQL → Trainer → MLflow → API → Monitor")
    print()
    
    # Monitor components
    try:
        monitor_components()
    except KeyboardInterrupt:
        signal_handler(None, None)

if __name__ == "__main__":
    main()
