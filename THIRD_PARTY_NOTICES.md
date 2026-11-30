# Third-party assets and software

The Franka Emika Panda model and meshes in `vendor/franka_emika_panda/` come from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), pinned at
commit `370c43965323c0944b433b202aac5058b5f907a9`. Their Apache 2.0 license is retained
in [vendor/franka_emika_panda/LICENSE](vendor/franka_emika_panda/LICENSE), with the
upstream README and changelog. The exact vendored asset list is in
[vendor/SOURCE.json](vendor/SOURCE.json). Preserve these notices when redistributing
the robot assets. This notice does not assign a new license to the project's own code.

MuJoCo, NumPy, SciPy, Gymnasium, Stable Baselines3, PyTorch, Pillow, ImageIO,
imageio-ffmpeg, Matplotlib, OpenCV and psutil are installed separately and retain
their respective licenses. The Python environment and downloaded packages are not
included in the repository.

Portfolio footage is recorded from the project's physical simulations. No external
music is included in the final film. Generated box-label textures are included in
`assets/portfolio_textures/`. Fonts are resolved from the local system when rendering
and are not redistributed as font files.
