# SteamVR D24S8 allocation workaround

This optional Vulkan layer works around device loss during dedicated D24S8
allocation with nvdriver on the RTX 3090 (PCI device ID 10de:2204).
It uses ordinary allocations for eligible optimal-tiled images. The Vulkan
driver then uses separate GPU mappings for initialization and depth access.
Allocations that require dedicated memory and allocations with external
memory parameters retain their original behavior.

Build with the Vulkan development headers installed:

```sh
cd tools/steamvr-depth-layer
cc -std=c11 -Wall -Wextra -Werror -O2 -shared -fPIC -pthread \
  depth.c -o libnvdriver_depth_probe.so
```

Pass these environment variables to the SteamVR compositor process:

```sh
export VK_ADD_LAYER_PATH="$PWD"
export VK_LOADER_LAYERS_ENABLE=VK_LAYER_NVDRIVER_depth_probe
```

The layer prints a diagnostic when it replaces an allocation. The standalone
dedicated 4× MSAA D24S8 allocation and clear passed with the layer enabled.
SteamVR streamed to the Galaxy XR with nvdriver and the layer. The kernel
driver's dedicated depth allocation still needs a fix.
