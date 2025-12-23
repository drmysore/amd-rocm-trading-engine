# AMD ROCm Trading Engine

High-performance algorithmic trading engine built on AMD ROCm platform. Leverages AMD Instinct GPUs for parallel order book processing, real-time risk calculations, and ML inference with HIP kernels.

## Overview

A production-grade trading system optimized for AMD GPUs:

- **ROCm Acceleration**: Native HIP kernels for maximum performance
- **Order Book Engine**: Lock-free matching with GPU-accelerated updates
- **Risk Engine**: Real-time VaR and Greeks on AMD Instinct
- **ML Inference**: ROCm-optimized PyTorch for signal generation

## Key Features

### HIP Kernels
- Parallel order book reconstruction
- SIMD-optimized price level aggregation
- Warp-level primitives for atomic operations
- Shared memory order matching

### Supported Hardware
- AMD Instinct MI250X, MI210, MI100
- AMD Radeon Pro W6800, W7900
- ROCm 5.6+ compatible GPUs

### Trading Features
- Sub-10 microsecond order processing
- Multi-venue order routing
- Smart order routing with ML
- Real-time P&L and risk monitoring

## Installation

```bash
# Requires ROCm 5.6+
pip install rocm-trading-engine

# From source
git clone https://github.com/drmysore/amd-rocm-trading-engine.git
cd amd-rocm-trading-engine
mkdir build && cd build
cmake -DCMAKE_PREFIX_PATH=/opt/rocm ..
make -j$(nproc)
```

## Quick Start

```cpp
#include <rocm_trading/engine.hpp>
#include <rocm_trading/order_book.hpp>

int main() {
    // Initialize ROCm trading engine
    rocm::TradingEngine engine("config/production.yaml");

    // Create GPU-accelerated order book
    rocm::OrderBook book("AAPL", rocm::Device::GPU_0);

    // Register strategy
    engine.register_strategy<MomentumStrategy>();

    // Start trading
    engine.run();
}
```

## Architecture

```
rocm_trading/
    core/           # Core engine components
    network/        # Network I/O with GPU direct
    strategy/       # Strategy framework
    kernels/        # HIP kernel implementations
```

## HIP Kernel Example

```cpp
// Order book update kernel
__global__ void update_order_book(
    PriceLevel* levels,
    const Order* orders,
    int n_orders
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid < n_orders) {
        Order order = orders[tid];
        int level_idx = price_to_level(order.price);

        atomicAdd(&levels[level_idx].quantity, order.quantity);
        atomicAdd(&levels[level_idx].order_count, 1);
    }
}
```

## Performance

Benchmarked on AMD MI250X:

| Operation | Latency | Throughput |
|-----------|---------|------------|
| Order book update | 0.8 us | 15M/sec |
| Risk calculation | 2.1 us | 5M/sec |
| ML inference | 50 us | 20K/sec |

## License

MIT License

## Author

Dr. Supreeth Mysore
