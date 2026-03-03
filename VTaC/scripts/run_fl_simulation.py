"""
Federated Learning Simulation for VTaC
Runs the complete federated learning process with multiple hospital clients
Supports ablation study for Focal Loss and RBR Sampler
Includes Dynamic Threshold Optimization for Medical Objective
"""
import subprocess
import sys
import os
import time
import argparse


def run_client(hospital_id, mode, focal=False, rbr=False, fn_penalty=5.0, fp_penalty=1.0):
    """Run a client for a specific hospital"""
    print(f"Starting Client for Hospital {hospital_id} (Mode: {mode}, Focal: {focal}, RBR: {rbr}, FN: {fn_penalty}, FP: {fp_penalty})...")
    script_path = os.path.join("scripts", "run_client.py")
    cmd = [sys.executable, script_path, str(hospital_id), "--mode", mode]
    if focal:
        cmd.append("--focal")
    if rbr:
        cmd.append("--rbr")
    if fn_penalty != 5.0:
        cmd.extend(["--fn-penalty", str(fn_penalty)])
    if fp_penalty != 1.0:
        cmd.extend(["--fp-penalty", str(fp_penalty)])
    return subprocess.Popen(cmd, cwd=os.getcwd())


def run_simulation(mode, focal, rbr, strategy="fedavg", rounds=10, fn_penalty=5.0, fp_penalty=1.0):
    """Run a single FL simulation with specific parameters"""
    print("=" * 80)
    print(f"RUNNING SIMULATION: Mode={mode}, Strategy={strategy}, Focal={focal}, RBR={rbr}, Rounds={rounds}, FN={fn_penalty}")
    print("=" * 80)

    # Start server
    server_script = os.path.join("src", "fl", "server.py")
    server_cmd = [sys.executable, server_script, "--rounds", str(rounds), "--strategy", strategy]
    print(f"Launching Server: {' '.join(server_cmd)}")
    server_process = subprocess.Popen(server_cmd, cwd=os.getcwd())
    
    # Give server time to start and check if it's still alive
    time.sleep(5) 
    if server_process.poll() is not None:
        print("ERROR: Server process died immediately after starting!")
        return

    # Start clients
    client_processes = []
    for i in range(1, 4):
        client_process = run_client(i, mode, focal, rbr, fn_penalty, fp_penalty)
        client_processes.append(client_process)
        time.sleep(2) # Increased delay between clients

    # Wait for all processes to complete
    print(f"Waiting for FL rounds to complete...")
    try:
        for process in client_processes:
            process.wait()
    except KeyboardInterrupt:
        print("\nInterrupted by user. Shutting down...")
        for process in client_processes:
            process.terminate()

    # Stop server
    if server_process.poll() is None:
        server_process.terminate()
        server_process.wait()
    
    print("-" * 80)
    print(f"Simulation Finished: Mode={mode}, Strategy={strategy}, Focal={focal}, RBR={rbr}")
    print("-" * 80)


def main():
    """Main simulation function"""
    parser = argparse.ArgumentParser(description="VTaC Federated Learning Simulation")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["cnn", "hybrid"],
        default="hybrid",
        help="Model type to use (default: hybrid)"
    )
    parser.add_argument(
        "--strategy",
        type=str,
        choices=["fedavg", "fedprox"],
        default="fedavg",
        help="FL strategy to use (default: fedavg)"
    )
    parser.add_argument("--focal", action="store_true", help="Use Focal Loss")
    parser.add_argument("--rbr", action="store_true", help="Use RBR Sampler")
    parser.add_argument("--rounds", type=int, default=10, help="Number of FL rounds")
    parser.add_argument("--ablation", action="store_true", help="Run complete ablation study")
    parser.add_argument("--fn-penalty", type=float, default=5.0, help="False Negative penalty")
    parser.add_argument("--fp-penalty", type=float, default=1.0, help="False Positive penalty")
    
    args = parser.parse_args()
    
    # Check if data exists
    for i in range(1, 4):
        data_dir = f"data/hospitals/hospital_{i:02d}"
        if not os.path.exists(data_dir):
            print(f"Error: Hospital data not found at {data_dir}")
            print("Please run 'python shard_data.py' first to create hospital data.")
            return

    if args.ablation:
        print(f"Starting Complete Ablation Study with Strategy={args.strategy} and Dynamic Thresholding...")
        configs = [
            ("Baseline", False, False),
            ("Focal Only", True, False),
            ("RBR Only", False, True),
            ("Both (Focal + RBR)", True, True)
        ]
        
        for name, focal, rbr in configs:
            print(f"\n>>> Running Ablation Case: {name}")
            run_simulation(args.mode, focal, rbr, strategy=args.strategy, rounds=args.rounds, fn_penalty=args.fn_penalty, fp_penalty=args.fp_penalty)
            time.sleep(5)  # Rest between runs
            
        print("\n" + "=" * 80)
        print("Ablation Study Complete!")
        print("Results reflect dynamically optimized thresholds per client.")
        print("=" * 80)
    else:
        run_simulation(args.mode, args.focal, args.rbr, strategy=args.strategy, rounds=args.rounds, fn_penalty=args.fn_penalty, fp_penalty=args.fp_penalty)


if __name__ == "__main__":
    main()