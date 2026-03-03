"""
Federated Learning Server for VTaC CNN Model
Coordinates training across multiple hospital clients using FedAvg or FedProx
"""
import flwr as fl
import os
import argparse
from typing import List, Tuple, Optional, Dict, Any
import numpy as np


def weighted_average(metrics: List[Tuple[int, Dict[str, Any]]]) -> Dict[str, Any]:
    """Aggregate metrics weighted by the number of samples for AUC, TPR, TNR, ACC, and Score"""
    if not metrics:
        return {}

    # Extract weights and metrics
    total_weight = sum([num_samples for num_samples, _ in metrics])

    # Initialize aggregated metrics for specific keys
    aggregated = {}
    target_keys = ['AUC', 'TPR', 'TNR', 'ACC', 'Score', 'Threshold']

    for num_samples, metric_dict in metrics:
        for key in target_keys:
            if key in metric_dict:
                if key not in aggregated:
                    aggregated[key] = 0.0
                # Weight by the number of samples
                aggregated[key] += (metric_dict[key] * num_samples) / total_weight

    return aggregated


def fit_config(server_round: int):
    """Return training configuration dict for each round"""
    config = {
        "server_round": server_round,
        "local_epochs": 1,  # One epoch per round
    }
    return config


def evaluate_config(server_round: int):
    """Return evaluation configuration dict for each round"""
    return {"server_round": server_round}


class VTaCServer:
    def __init__(self, num_rounds=10, num_clients=3, strategy_name="fedavg", proximal_mu=0.1, fraction_fit=1.0, fraction_evaluate=1.0, min_fit_clients=3, min_evaluate_clients=3, min_available_clients=3):
        self.num_rounds = num_rounds
        self.num_clients = num_clients

        # Define strategy
        if strategy_name.lower() == "fedprox":
            print(f"Server: Initializing FedProx strategy (mu={proximal_mu})")
            self.strategy = fl.server.strategy.FedProx(
                proximal_mu=proximal_mu,
                fraction_fit=fraction_fit,
                fraction_evaluate=fraction_evaluate,
                min_fit_clients=min_fit_clients,
                min_evaluate_clients=min_evaluate_clients,
                min_available_clients=min_available_clients,
                evaluate_metrics_aggregation_fn=weighted_average,
                fit_metrics_aggregation_fn=weighted_average,
                on_fit_config_fn=fit_config,
                on_evaluate_config_fn=evaluate_config,
            )
        else:
            print(f"Server: Initializing FedAvg strategy (min_fit={min_fit_clients})")
            self.strategy = fl.server.strategy.FedAvg(
                fraction_fit=fraction_fit,
                fraction_evaluate=fraction_evaluate,
                min_fit_clients=min_fit_clients,
                min_evaluate_clients=min_evaluate_clients,
                min_available_clients=min_available_clients,
                evaluate_metrics_aggregation_fn=weighted_average,
                fit_metrics_aggregation_fn=weighted_average,
                on_fit_config_fn=fit_config,
                on_evaluate_config_fn=evaluate_config,
            )

    def start_server(self, server_address="0.0.0.0:8080"):
        """Start the federated learning server"""
        print("=" * 60)
        print("VTaC Federated Learning Server Runner")
        print("=" * 60)
        print(f"Rounds: {self.num_rounds}")
        print(f"Required Clients: {self.num_clients}")
        print(f"Listening on: {server_address}")
        print("=" * 60)

        # Start Flower server
        try:
            fl.server.start_server(
                server_address=server_address,
                config=fl.server.ServerConfig(num_rounds=self.num_rounds),
                strategy=self.strategy,
            )
        except Exception as e:
            print(f"CRITICAL ERROR in server: {str(e)}")
            raise e


def main():
    """Main function to run the FL server"""
    parser = argparse.ArgumentParser(description="VTaC FL Server")
    parser.add_argument("--rounds", type=int, default=10, help="Number of FL rounds")
    parser.add_argument("--clients", type=int, default=3, help="Number of expected clients")
    parser.add_argument("--strategy", type=str, choices=["fedavg", "fedprox"], default="fedavg", help="FL strategy to use")
    parser.add_argument("--mu", type=float, default=0.1, help="Proximal mu for FedProx")
    parser.add_argument("--address", type=str, default="0.0.0.0:8080", help="Server address")
    
    args = parser.parse_args()

    # Create and start server
    server = VTaCServer(
        num_rounds=args.rounds,
        num_clients=args.clients,
        strategy_name=args.strategy,
        proximal_mu=args.mu,
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=args.clients,
        min_evaluate_clients=args.clients,
        min_available_clients=args.clients
    )

    server.start_server(server_address=args.address)


if __name__ == "__main__":
    main()
