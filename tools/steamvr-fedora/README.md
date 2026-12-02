# Starting SteamVR on Fedora with nvdriver

Build the [Vulkan layer](../steamvr-depth-layer/README.md), then run
`tools/steamvr-fedora/start-steamvr` as your desktop user and connect from Steam
Link. The launcher expects SteamVR and LegacySteamRuntime in Steam's default
library and uses sudo to give SteamVR a private view of the nvdriver module.
Set `NVDRIVER_STEAMVR_LAYER_DIR` if the built layer lives elsewhere.

The launcher selects the RTX GPU for SteamVR's dashboard browser before the
compositor starts. It saves `dashboard.allowVRGamepadUI=false` in
`steamvr.vrsettings` so SteamVR opens its built-in Quick Launch panel. This was
tested with a Galaxy XR, an RTX 3090, and a GNOME Wayland desktop on AMD.
