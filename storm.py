"""Launch the storm shader using the bundled Balboa renderer utilities."""

import argparse
from pathlib import Path


def main() -> None:
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scene", type=Path, default=project_root / "scenes" / "smoke-test.json",
        help="Path to a scene JSON file (defaults to the included test scene)",
    )
    parser.add_argument("--shader", type=Path, default=project_root / "storm.slang")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--output", type=Path, help="Save one PNG instead of opening a window")

    timing = parser.add_mutually_exclusive_group()
    timing.add_argument("--time", type=float, help="Set the shader's time uniform in seconds")
    timing.add_argument("--animate", action="store_true", help="Send elapsed time to the shader")

    args = parser.parse_args()
    if args.width <= 0 or args.height <= 0:
        parser.error("--width and --height must be positive")
    if args.animate and args.output is not None:
        parser.error("--animate uses the preview window. Use --time to save a specific frame.")
    for path in (args.scene, args.shader):
        if not path.is_file():
            parser.error(f"File not found: {path}")

    import slangpy as spy
    import buffer
    import device
    import lightning
    import image
    from renderer import scene

    shader_path = args.shader.resolve()
    slang_device = spy.create_device(include_paths=[shader_path.parent, project_root / "renderer"])
    shader = device.load_compute_shader(slang_device, str(shader_path))
    texture = buffer.create_texture_2d(slang_device, args.width, args.height)
    bindings, _, _ = scene.upload_scene(str(args.scene), shader.module, slang_device)
    points = lightning.bolt_points()
    bindings["bolt_points"] = buffer.structured_typed_buffer_from_numpy(slang_device, points, 'float3')
    bindings["progress"] = 0.0
    bindings["num_bolt_segments"] = len(points) // 2

    if args.time is not None:
        bindings["time"] = args.time

    def render(command_encoder, frame_bindings, output_texture):
        shader.kernel.dispatch(
            thread_count=[args.width, args.height, 1],
            command_encoder=command_encoder,
            image=output_texture,
            **frame_bindings,
        )

    def update(elapsed_seconds, frame_bindings):
                return {**frame_bindings, "time": elapsed_seconds, "progress": lightning.progress(elapsed_seconds)}

    if args.output is None:
        import window

        app = window.App(slang_device, texture)
        app.run(bindings, render, update if args.animate else None)
        return

    encoder = slang_device.create_command_encoder()
    render(encoder, bindings, texture)
    submission = slang_device.submit_command_buffer(encoder.finish())
    slang_device.wait_for_submit(submission)
    image.save_png(str(args.output), texture.to_numpy())


if __name__ == "__main__":
    main()
