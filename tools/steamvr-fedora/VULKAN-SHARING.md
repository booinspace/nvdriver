# Shared Vulkan image test

Build the diagnostic with the Vulkan development libraries installed.

```sh
cc -std=c11 -O2 -Wall -Wextra -Werror tools/steamvr-fedora/vulkan-shared-frame.c \
  -lvulkan -o /tmp/nvdriver-vulkan-shared-frame
sudo timeout 18s unshare --mount --propagation private sh \
  tools/steamvr-fedora/sys-module-view "$(id -un)" env \
  VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.x86_64.json \
  /tmp/nvdriver-vulkan-shared-frame
```

The test exports a dedicated sRGB image and a timeline semaphore and passes
both descriptors to a second process. The second process waits on the
semaphore on the GPU and verifies a pixel from the shared image. The test
passed on the RTX 3090 with nvdriver. VRChat in VR still reproduces a separate
SteamVR compositor time-out.
