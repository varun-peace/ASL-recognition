# ASL Recognition Performance Monitor

import psutil
import time
import json
import requests
import logging
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import numpy as np

class PerformanceMonitor:
    """Monitor system and application performance"""

    def __init__(self, api_url="http://localhost:8000", log_file="performance.log"):
        self.api_url = api_url
        self.log_file = log_file
        self.setup_logging()

        # Metrics storage
        self.metrics = {
            "timestamps": [],
            "cpu_percent": [],
            "memory_percent": [],
            "memory_mb": [],
            "prediction_latency": [],
            "prediction_success_rate": [],
            "api_response_time": []
        }

    def setup_logging(self):
        """Setup logging configuration"""
        logging.basicConfig(
            filename=self.log_file,
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)

    def get_system_metrics(self):
        """Get current system metrics"""
        cpu_percent = psutil.cpu_percent(interval=1)
        memory = psutil.virtual_memory()
        memory_percent = memory.percent
        memory_mb = memory.used / (1024 * 1024)  # Convert to MB

        return {
            "cpu_percent": cpu_percent,
            "memory_percent": memory_percent, 
            "memory_mb": memory_mb,
            "timestamp": datetime.now()
        }

    def test_api_performance(self, num_requests=10):
        """Test API performance with multiple requests"""
        latencies = []
        success_count = 0

        for i in range(num_requests):
            # Generate test landmarks
            landmarks = [[np.random.random(), np.random.random(), np.random.normal(0, 0.01)] 
                        for _ in range(21)]

            try:
                start_time = time.time()
                response = requests.post(f"{self.api_url}/predict", 
                                       json={"landmarks": landmarks}, 
                                       timeout=5.0)
                latency = (time.time() - start_time) * 1000  # Convert to ms

                if response.status_code == 200:
                    success_count += 1
                    latencies.append(latency)

            except requests.exceptions.RequestException as e:
                self.logger.error(f"API request failed: {e}")

        success_rate = (success_count / num_requests) * 100
        avg_latency = np.mean(latencies) if latencies else 0

        return {
            "avg_latency": avg_latency,
            "success_rate": success_rate,
            "latencies": latencies
        }

    def health_check(self):
        """Check API health status"""
        try:
            response = requests.get(f"{self.api_url}/health", timeout=5.0)
            response_time = response.elapsed.total_seconds() * 1000  # ms

            if response.status_code == 200:
                return {
                    "status": "healthy",
                    "response_time": response_time,
                    "data": response.json()
                }
            else:
                return {
                    "status": "unhealthy", 
                    "response_time": response_time,
                    "status_code": response.status_code
                }
        except requests.exceptions.RequestException as e:
            self.logger.error(f"Health check failed: {e}")
            return {
                "status": "unreachable",
                "error": str(e)
            }

    def collect_metrics(self, duration_minutes=60, interval_seconds=30):
        """Collect metrics for specified duration"""
        print(f"Collecting metrics for {duration_minutes} minutes...")
        print(f"Sampling every {interval_seconds} seconds")

        end_time = datetime.now() + timedelta(minutes=duration_minutes)

        while datetime.now() < end_time:
            timestamp = datetime.now()

            # System metrics
            sys_metrics = self.get_system_metrics()

            # API performance
            api_metrics = self.test_api_performance(num_requests=5)

            # Health check
            health = self.health_check()

            # Store metrics
            self.metrics["timestamps"].append(timestamp)
            self.metrics["cpu_percent"].append(sys_metrics["cpu_percent"])
            self.metrics["memory_percent"].append(sys_metrics["memory_percent"])
            self.metrics["memory_mb"].append(sys_metrics["memory_mb"])
            self.metrics["prediction_latency"].append(api_metrics["avg_latency"])
            self.metrics["prediction_success_rate"].append(api_metrics["success_rate"])
            self.metrics["api_response_time"].append(health.get("response_time", 0))

            # Log metrics
            self.logger.info(
                f"CPU: {sys_metrics['cpu_percent']:.1f}%, "
                f"Memory: {sys_metrics['memory_percent']:.1f}%, "
                f"API Latency: {api_metrics['avg_latency']:.1f}ms, "
                f"Success Rate: {api_metrics['success_rate']:.1f}%"
            )

            # Print progress
            remaining = end_time - datetime.now()
            print(f"\r{timestamp.strftime('%H:%M:%S')} - "
                  f"CPU: {sys_metrics['cpu_percent']:5.1f}% | "
                  f"Memory: {sys_metrics['memory_percent']:5.1f}% | "
                  f"API: {api_metrics['avg_latency']:5.1f}ms | "
                  f"Remaining: {str(remaining).split('.')[0]}", 
                  end='', flush=True)

            time.sleep(interval_seconds)

        print("\nMetric collection completed!")
        return self.metrics

    def generate_report(self):
        """Generate performance report"""
        if not self.metrics["timestamps"]:
            print("No metrics collected yet")
            return

        # Calculate statistics
        stats = {
            "collection_period": {
                "start": min(self.metrics["timestamps"]).strftime("%Y-%m-%d %H:%M:%S"),
                "end": max(self.metrics["timestamps"]).strftime("%Y-%m-%d %H:%M:%S"),
                "duration_minutes": len(self.metrics["timestamps"]) * 0.5  # Assuming 30s intervals
            },
            "system_performance": {
                "avg_cpu_percent": np.mean(self.metrics["cpu_percent"]),
                "max_cpu_percent": np.max(self.metrics["cpu_percent"]),
                "avg_memory_percent": np.mean(self.metrics["memory_percent"]),
                "max_memory_percent": np.max(self.metrics["memory_percent"]),
                "avg_memory_mb": np.mean(self.metrics["memory_mb"])
            },
            "api_performance": {
                "avg_prediction_latency": np.mean(self.metrics["prediction_latency"]),
                "max_prediction_latency": np.max(self.metrics["prediction_latency"]),
                "min_prediction_latency": np.min(self.metrics["prediction_latency"]),
                "avg_success_rate": np.mean(self.metrics["prediction_success_rate"]),
                "avg_response_time": np.mean(self.metrics["api_response_time"])
            }
        }

        # Print report
        print("\n" + "="*60)
        print("PERFORMANCE REPORT")
        print("="*60)

        print(f"Collection Period: {stats['collection_period']['start']} to {stats['collection_period']['end']}")
        print(f"Duration: {stats['collection_period']['duration_minutes']:.1f} minutes\n")

        print("SYSTEM PERFORMANCE:")
        print(f"  CPU Usage:    Avg: {stats['system_performance']['avg_cpu_percent']:5.1f}%  Max: {stats['system_performance']['max_cpu_percent']:5.1f}%")
        print(f"  Memory Usage: Avg: {stats['system_performance']['avg_memory_percent']:5.1f}%  Max: {stats['system_performance']['max_memory_percent']:5.1f}%")
        print(f"  Memory (MB):  Avg: {stats['system_performance']['avg_memory_mb']:7.1f} MB\n")

        print("API PERFORMANCE:")
        print(f"  Prediction Latency: Avg: {stats['api_performance']['avg_prediction_latency']:5.1f}ms  Max: {stats['api_performance']['max_prediction_latency']:5.1f}ms")
        print(f"  Success Rate:       Avg: {stats['api_performance']['avg_success_rate']:5.1f}%")
        print(f"  Response Time:      Avg: {stats['api_performance']['avg_response_time']:5.1f}ms\n")

        # Save report
        report_file = f"performance_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(report_file, 'w') as f:
            json.dump(stats, f, indent=2, default=str)

        print(f"Detailed report saved to: {report_file}")

        return stats

    def create_plots(self):
        """Create performance visualization plots"""
        if not self.metrics["timestamps"]:
            print("No metrics to plot")
            return

        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('ASL Recognition Performance Metrics', fontsize=16)

        timestamps = [t.strftime('%H:%M') for t in self.metrics["timestamps"]]

        # CPU and Memory Usage
        axes[0, 0].plot(timestamps, self.metrics["cpu_percent"], label='CPU %', color='blue')
        axes[0, 0].plot(timestamps, self.metrics["memory_percent"], label='Memory %', color='red')
        axes[0, 0].set_title('System Resource Usage')
        axes[0, 0].set_ylabel('Percentage')
        axes[0, 0].legend()
        axes[0, 0].tick_params(axis='x', rotation=45)
        axes[0, 0].grid(True, alpha=0.3)

        # API Latency
        axes[0, 1].plot(timestamps, self.metrics["prediction_latency"], label='Prediction Latency', color='green')
        axes[0, 1].set_title('API Response Time')
        axes[0, 1].set_ylabel('Latency (ms)')
        axes[0, 1].legend()
        axes[0, 1].tick_params(axis='x', rotation=45)
        axes[0, 1].grid(True, alpha=0.3)

        # Success Rate
        axes[1, 0].plot(timestamps, self.metrics["prediction_success_rate"], label='Success Rate', color='orange')
        axes[1, 0].set_title('API Success Rate')
        axes[1, 0].set_ylabel('Success Rate (%)')
        axes[1, 0].set_ylim(0, 105)
        axes[1, 0].legend()
        axes[1, 0].tick_params(axis='x', rotation=45)
        axes[1, 0].grid(True, alpha=0.3)

        # Memory Usage (MB)
        axes[1, 1].plot(timestamps, self.metrics["memory_mb"], label='Memory Usage', color='purple')
        axes[1, 1].set_title('Memory Usage (MB)')
        axes[1, 1].set_ylabel('Memory (MB)')
        axes[1, 1].legend()
        axes[1, 1].tick_params(axis='x', rotation=45)
        axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()

        # Save plot
        plot_file = f"performance_plots_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.show()

        print(f"Performance plots saved to: {plot_file}")

def main():
    """Main function for performance monitoring"""
    import argparse

    parser = argparse.ArgumentParser(description='ASL Recognition Performance Monitor')
    parser.add_argument('--duration', type=int, default=10,
                       help='Monitoring duration in minutes (default: 10)')
    parser.add_argument('--interval', type=int, default=30,
                       help='Sampling interval in seconds (default: 30)')
    parser.add_argument('--api-url', default='http://localhost:8000',
                       help='API base URL (default: http://localhost:8000)')
    parser.add_argument('--plot', action='store_true',
                       help='Generate performance plots')

    args = parser.parse_args()

    monitor = PerformanceMonitor(api_url=args.api_url)

    try:
        # Collect metrics
        metrics = monitor.collect_metrics(
            duration_minutes=args.duration,
            interval_seconds=args.interval
        )

        # Generate report
        monitor.generate_report()

        # Create plots if requested
        if args.plot:
            monitor.create_plots()

    except KeyboardInterrupt:
        print("\nMonitoring interrupted by user")
        if monitor.metrics["timestamps"]:
            monitor.generate_report()
    except Exception as e:
        print(f"\nMonitoring failed: {e}")

if __name__ == "__main__":
    main()
