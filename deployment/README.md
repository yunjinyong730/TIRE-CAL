# Arduino Nano 33 BLE Sense deployment

Target: Nano 33 BLE Sense / Sense Rev2, nRF52840. Board family: https://docs.arduino.cc/hardware/nano-33-ble-sense/ . 1 MB flash and 256 KB SRAM device capacity, not free application memory.

## Model

PyTorch 278→24→16→3 MLP; per-output-channel symmetric INT8 weights, float bias/scale and float activations. No TFLite interpreter. C++ native dense layers, circular buffer, no heap allocation in inference. 7,104 MACs per wheel, 28,416 MACs per four-wheel timestep. Learned arrays 7,448 bytes; polynomial coefficients 168 bytes additional. The actual full sketch flash/SRAM and latency are not measured here. Feature / ring-buffer storage is static; compiler and board-core overhead separate.

## Upload and benchmark

1. Install Arduino IDE 2.x and Arduino Mbed OS Nano Boards in Boards Manager. Select Nano 33 BLE / Sense variant appropriate to actual board. Open `arduino/TireCal/TireCal.ino` (headers in same directory).
2. Verify and upload. Copy compilation summary for program storage and dynamic memory into experiment notes. Actual board/toolchain unavailable in development environment, so target compilation is not claimed.
3. Close Serial Monitor. Run from project root:

```bash
python deployment/replay_arduino.py --port /dev/cu.usbmodemXXXX
```

Windows: `--port COM3` (use actual port). `pyserial` is included in requirements. 100 Hz paced USB serial; input format `seq,omega[4],mask[4],drive[4],brake[4],imu`; invalid omega samples must be forward-filled by the sender. First 20 frames return WARMUP. Sequence discontinuity clears ring buffer. Output `seq,force_FL,force_FR,force_RL,force_RR,kernel_us`. Timer covers feature extraction and model, not parsing or serial I/O. Host reports round-trip time and schedule misses separately. Results saved to `artifacts/mcu_measured.json`, reload Edge dashboard to see board metrics. For meaningful timing, repeat on longer trials and collect multiple runs.

## Host parity

```bash
python -m tirecal.export_edge
python deployment/check_host.py
```

Requires g++ or compatible compiler. Native C++ test compiles same `edge.h` and exported weights, then compares 280×4 outputs with Python mixed-precision implementation. Max diff 0.00147 N (tolerance 0.05 N). This is host numerical parity, not proof of board compilation, real-time operation or hardware validation.
