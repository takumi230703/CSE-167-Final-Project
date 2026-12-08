# Run the Final Project

Open this folder in a terminal. With uv installed, render the included test scene:

```bash
uv run python storm.py --output frame.png
```

The starter shader fills the frame with the test scene's dark blue background. Keep your scene JSON and any mesh files in this folder. To load another scene, pass its path with `--scene`. Once the shader accepts a `uniform float time` parameter, use `--animate` for the live preview.

The bundled rendering utilities and starter shader are from the [Balboa course repository](https://github.com/BachiLi/balboa_slang_public). The license is included.
