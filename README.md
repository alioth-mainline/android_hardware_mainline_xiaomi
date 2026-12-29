# hardware/mainline/xiaomi

Mainline Android hardware HALs and shims for Xiaomi Snapdragon devices
(initially POCO F3 / `alioth_mainline`, SM8250-AC).

## Contents

- `aidl/fingerprint/` — AIDL fingerprint HAL over FPC1540 TEE (`qcomtee`)
- `camera/opencl/` — CPU-backed `libOpenCL` stub for Xiaomi CamX/CHI nodes
- `camera/shims/` — `libcamhidl_shim` (IMapper5/PostProc/UBWC/platform shims),
  `libqti-perfd-client` stub, and `android.hardware.camera.provider@2.4-service_64.alioth`
