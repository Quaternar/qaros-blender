# Changelog

Changes to the QAROS ANARI Streaming add-on that a user sees or must act on.
Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). The version is the file `VERSION`, equal
to `bl_info["version"]`, and the release tag `vX.Y.Z`; how a version is released is in
[docs/DEVELOPING.md](docs/DEVELOPING.md#releasing).

## [Unreleased]

## [0.17.1] - 2026-12-25

### Fixed

- The headset's **Blender** panel made narrower no longer hides tabs past its right edge: tabs and
  choice buttons wrap onto another row.

## [0.17.0] - 2026-12-22

### Added

- Image textures read through **Texture Coordinate** **Generated** and **Object** (the object
  itself or a named one, through a **Mapping**) and the Image Texture projections **Sphere**,
  **Tube** and **Box** now stream; they used to be drawn through the UV map as Flat. The stream
  works them out per vertex: Box gives each face one side (as Blend 0, with a note for a higher
  Blend), and Generated follows the surface after its modifiers.
- A material's images may read two UV maps (or a UV map and Generated or Object coordinates); they
  used to be drawn through the first. A third is still drawn through the first, with a note.

## [0.16.3] - 2026-12-22

### Fixed

- Streamed images take less of Blender's memory. Once an image has been sent, the add-on keeps
  only its mean colour, not its texels, and it no longer makes extra copies of the texels while
  encoding and uploading them. On Windows the freed texels also go back to the system after each
  upload; Blender's allocator used to keep them. 50 images of 2048 × 2048 now cost about 0.9 GB
  (VisGL) to 1 GB (VisRTX) less.

## [0.16.2] - 2026-12-17

### Fixed

- Starting the stream of a scene with many images sends all of them again. Since 0.16.1 the images
  the first capture left for later were read only after the next change in Blender, so a scene
  left untouched streamed its textured inputs as constants.

## [0.16.1] - 2026-12-17

### Fixed

- Starting the stream of a scene with many images no longer freezes Blender while they are read:
  the images are read a few at a time, with Blender redrawing in between, and each textured input
  shows its constant value until its image arrives. With 50 images of 2048 × 2048, Blender stopped
  for 1.4 s in one go; now no single stop is longer than about 0.1 s.

## [0.16.0] - 2026-12-17

### Changed

- **Painting** an image no longer makes the stream stutter, and Blender stays responsive while you
  paint. While the brush moves, the stream shows the painted image at up to 1024 pixels a side; about
  a second after the last stroke it shows it at full size again. On a 4096 × 4096 image the stream
  used to drop about two frames per update (or, with **Compress textures**, show each stroke almost a
  second late), and Blender spent about half a second reading the image each time.
- Reading images no longer holds up Blender: Blender copies an image's pixels out and the add-on
  decodes them in the background. A scene with 50 images of 2048 × 2048 starts streaming after
  1.4 s of Blender time instead of 6.5 s.
- Where a renderer cannot draw an image, the colour it shows instead is now the image's average in
  linear light. Before, a large image was first averaged down in display values, which came out
  darker for detailed images.

## [0.15.0] - 2026-12-05

### Added

- **Bump** and the material's **Displacement** now show relief in QAROS on VisGL and VisRTX: the
  height image (also through Color Ramp, Math and the other nodes worked out per pixel) becomes a
  normal map with Blender's strength, distance, invert and Mapping. A Bump over a Normal Map bends
  that normal map. Displacement shows as Cycles' Bump Only; with Displacement or Both the geometry
  stays flat, with a note. Before, both were left out and the surface was drawn flat.
- **Bake Unsupported Inputs** now bakes **Normal** too, with Cycles' tangent-space Normal pass: an
  Object-space Normal Map, a Bump or Displacement with a procedural height, and Displacement under a
  Bump. A World-space Normal Map is never baked (it changes as the object turns).

## [0.14.2] - 2026-12-05

### Fixed

- Nodes on images that mix images of different sizes no longer take about three times as long as
  one image: a 1024 x 1024 image mixed onto a 4096 x 4096 one shows after about 1.5 s instead of
  4.5 s.

## [0.14.1] - 2026-12-05

### Fixed

- Ticking **Bake Unsupported Inputs** now takes effect at once. Before, Blender did not report the
  change, so the stream baked nothing until the material was edited again, and a stream started or
  resynced after the tick still treated it as off.

## [0.14.0] - 2026-12-05

### Changed

- **Nodes on images** stream about four times sooner after an edit: a Color Ramp and Hue/Saturation
  on a 4096 × 4096 image shows after about 2 s instead of 7 s, a 2048 × 2048 one after 0.4 s. The
  image is worked out on up to 8 cores in the background, and Blender no longer pauses for it (it
  paused up to about a second for a 4096 × 4096 image).

## [0.13.0] - 2026-12-05

### Added

- **Color Ramp, Hue/Saturation, Gamma, Curves, Map Range, every Math, two images mixed** and node
  groups of these now stream on image inputs: the nodes are worked out pixel by pixel into an image
  of their own, where the input used to keep its constant value. Clamping Mix, Math and
  Bright/Contrast chains are worked out the same way.
- **Bake Unsupported Inputs** (Material Properties → QAROS, off by default): procedural textures,
  coordinates other than UV maps, geometry and attributes are baked into an image with Cycles and
  baked again a moment after the material changes. Blender waits for each bake; the new **Bake
  size** preference (512, 1024, 2048) sets its resolution. Needs a UV map; a material on several
  objects is baked only when its nodes read UVs alone.

## [0.12.0] - 2026-12-05

### Added

- **Transmission** and **Thin Film** stream: Transmission Weight (a constant or an image) shows glass
  that refracts what is behind it, tinted by Base Color; Thin Film Thickness and Thin Film IOR give
  soap-bubble colours. On VisRTX, and on VisGL from QAROS 0.10.0 (with an older QAROS
  **Diagnostics** says they are not drawn). On VisGL glass is a thin wall and does not show other
  glass behind it.

## [0.11.0] - 2026-12-05

### Added

- **Coat** and **Sheen** stream: Coat Weight and Coat Roughness, Sheen Weight × Sheen Tint and Sheen
  Roughness, as constants or images, on VisRTX and on VisGL (QAROS 0.10.0 or newer; with an older
  QAROS **Diagnostics** says they are not drawn). Coat Tint and Coat IOR are not streamed: the coat
  is clear at IOR 1.5, with a note.
- **Specular Tint** now shows on VisGL too (QAROS 0.10.0 or newer).

## [0.10.0] - 2026-12-05

### Added

- **Compress textures** preference (off by default; applies when streaming starts): image textures
  are sent block-compressed (BC7; BC6H for emission images with values above 1), a quarter of the
  graphics memory, a sixteenth for bright emission images. For scenes with many large images. On
  VisGL, textures far away shimmer (no smaller mip levels). Needs VisGL or VisRTX from a QAROS that
  supports it; elsewhere images stay uncompressed. Images are compressed in the background, about
  0.2 s for a 2048 × 2048 image.

## [0.9.0] - 2026-12-03

### Added

- **Diagnostics** says what happens to special image kinds: a UDIM image streams its first tile, a
  movie its first frame, and an EXR or other float image outside **Emission Color** draws values
  above 1 at 1. An image sequence is not streamed: its input keeps its constant value, with a
  note. Packed images and 16-bit PNGs stream as before.
- An EXR or other float image on **Emission Color** glows above 1 as in Blender, instead of being
  cut to 1. Such an image takes four times the memory and is averaged down to at most 2048 pixels
  a side; on other inputs, values above 1 are still drawn at 1.
- A **Normal Map** node's **Strength** carries over: a value other than 1 bends the relief as in
  Blender, instead of being drawn at 1. A linked Strength is still drawn at 1, with a note.
- **Texture size** preference (1024, 2048 or 4096; 4096 as before): the longest side image
  textures are averaged down to, to save graphics memory with many large images. A change applies
  at once, also while streaming.
- More nodes between an image and its input carry over: **Invert**, **Bright/Contrast**, **Mix**
  in Add, Subtract and Screen, **Math** Add, Subtract, Multiply, Divide and Multiply Add with
  constants, and **Clamp**, each where it does not cut the image's values. A Math result into a
  colour input is drawn grey, as in Blender.

### Fixed

- Mirrored objects (a negative scale on one axis) that stand still among many others showed
  unlit on VisGL when smooth shaded. Mirrored objects drawn on their own still do; the
  [user guide](docs/user-guide.md#limitations) says so.
- A glTF import with a normal map no longer warns that its images read different UV maps.
- An Image Texture with **Clip** extension draws black outside the image, as Blender does,
  instead of repeating its edge pixels.
- Non-metals reflect on VisRTX: the stream never set VisRTX's specular, which defaults to none,
  so plastic, paint and wood showed no highlights there. **IOR**, **Specular IOR Level** and, on
  VisRTX, **Specular Tint** now carry over on VisGL and VisRTX.

## [0.8.1] - 2026-12-03

### Fixed

- A normal map on **VisGL** with a QAROS older than 0.10.0 no longer streams silently without
  relief: the add-on leaves it out and **Diagnostics** says to update QAROS or choose VisRTX.

## [0.8.0] - 2026-12-02

### Added

- Image textures stream. An Image Texture on the Principled shader's **Base Color**, **Metallic**,
  **Roughness**, **Alpha** (cut-outs), **Emission Color** or, through a **Normal Map** node,
  **Normal** shows in QAROS, through the UV map a UV Map node names or the mesh's active render UV
  map. **Mapping**, **Separate Color** (roughness/metallic packed in one image, as glTF imports
  make), a **Mix** with a constant colour and **Emission Strength** carry over; Closest
  interpolation and the Extend and Mirror extensions too. Painting an image updates the stream
  within a moment. Solid shading with **Color: Texture** shows the Base Color image.
- What each renderer draws: VisGL and VisRTX all of them (VisGL normal maps need a QAROS whose
  VisGL draws them); Helide Base Color only. An input a renderer cannot draw shows the image's average, with a note in
  **Diagnostics**. Images are averaged down to at most 4096 pixels a side. Other nodes between an
  image and its input (ramps, math, procedural textures) are not followed: the input keeps its
  constant value, and **Diagnostics** names the node.

## [0.7.1] - 2026-12-01

### Fixed

- A two-hand zoom of the view keeps one speed: every 30 cm the hands move apart scales the scene by
  2.7x, at any zoom. It used to start slow and then run away (zooming out) or stall (zooming in),
  and its speed depended on the current zoom. A one-hand pan follows the hand at any zoom and turn,
  and an Object selection drag, scale or turn moves the object by the hands' travel. Needs a QAROS
  that keeps a reported gesture's deltas under the view it began with.

## [0.7.0] - 2026-12-01

### Changed

- Blender 5.3 and every later Blender 5 release are supported: the add-on starts there, and
  `manifest.json` names 5.99.99 as the newest Blender, so the QAROS Visualizer's Blender tile offers
  Install, Update and Launch for them. The 5.3 crash reported for 0.5.1 does not reproduce. Blender 6
  is still refused until it is tested.

## [0.6.4] - 2026-11-25

### Fixed

- **Active Object** no longer says the selection is outlined in the headset on VisGL, which draws no
  outline: there it reads **Streamed, selected (VisGL draws no outline)**. VisRTX, OSPRay and Helide
  keep **Streamed, outlined in the headset**.

## [0.6.3] - 2026-11-25

### Fixed

- **Active Object** reads **Streamed, outlined in the headset** again for every object the stream
  outlines: the selected object and, for a model's root, each of its parts. Since 0.5.2 it read
  only **Streamed** ([#10](https://github.com/Quaternar/qaros-blender/issues/10)).

## [0.6.2] - 2026-11-19

### Fixed

- Blender 5 no longer prints a `use_nodes` deprecation warning while the add-on reads materials and
  the World: from Blender 5 every material and World is shaded by its nodes, so the add-on reads
  `use_nodes` only on Blender 4.5. Prepares for Blender 6.0, which removes it.

## [0.6.1] - 2026-11-19

- No use_nodes deprecation warning on Blender 5 ([7c9e823d](https://github.com/Quaternar/qaros-blender/commit/7c9e823d3f2b902aa43815ab390ab2caa13acfe6))

## [0.6.0] - 2026-11-19

### Added

- Metal reflects its surroundings in the headset on VisGL, as in Blender's Material Preview and
  EEVEE, instead of showing only the lamps' highlights. The stream lights the scene with the World's
  environment image, and in Material Preview (and Rendered with the viewport's World option off)
  with the viewport's studio HDRI, its intensity and rotation. Needs a QAROS whose VisGL has the
  environment light; with an older one the stream looks as before.

## [0.5.2] - 2026-11-17

### Fixed

- A double tap in the headset selects the whole model, not the part it hit: the top of the part's
  parent chain becomes the selected and active object (a glTF that imports as an empty with child
  meshes is selected by the empty, its parts show selected in Blender), and a one-hand drag on any
  part moves the whole model, and the stream outlines the whole model. A click with Object
  selection still selects the single part.
- Blender no longer crashes when you select or move objects while the controls panel pushes an undo
  step. The step was pushed from a timer through a window that could be a file browser or in the middle
  of a viewport move or an import; it is now pushed only through a freshly found, ready window, and
  waits for the next tick when there is none.
- Switching the Renderer to VisRTX while streaming no longer freezes Blender. VisRTX compiles its GPU
  programs on its first start, which takes about two minutes while the NVIDIA OptiX cache is empty
  (a new PC or driver, a cleared cache) and under a second afterwards. The add-on now prepares VisRTX
  in the background, keeps streaming on the current renderer meanwhile ("Starting VisRTX... the first
  start can take a few minutes" in the QAROS tab), and restarts on it when it is ready. If VisRTX
  fails or does not answer within ten minutes, the stream stays on the renderer it had and the tab
  says why. Choosing VisRTX while not streaming prepares it in the background too, so Start is quick.

## [0.5.1] - 2026-11-17

### Fixed

- Blender 5.3 crashes with the add-on (an access violation in the GPU driver's OpenGL library), so the supported range is Blender 4.5 to 5.2. On Blender 5.3
  or newer the add-on refuses to start and says why, and `manifest.json` names the newest Blender
  (`max_blender_version`) so the QAROS Visualizer's Blender tile does not offer it.

## [0.5.0] - 2026-11-17

### Added

- **Render rate** preference (frames per second per user, 1 to 120, default 30) replaces
  **Frame rate**, and applies at once, also while streaming. A lower rate leaves the renderer time
  for more users; scene changes then show later, head motion stays smooth. A Frame rate you had
  set is not carried over: set Render rate again.
- **Tools** tab, first on the controls panel in the headset, and **Tool** in the QAROS tab and the
  preferences: **Navigation** (the default; hand gestures pan, zoom and turn the whole scene) or
  **Object selection** (a click selects what the hand's ray hits by Blender's ray cast; one-hand
  drags, two-hand spreads and turns move only the selected object, and with nothing selected do
  nothing). One tool for every user.
- A double tap (two clicks of one hand within half a second) selects what the ray hits, with
  either tool.
- A hand's ray turns solid green while it pinches for a click and for a moment after.
- Two hands scale or turn the selected object about its origin. A two-hand turn about the vertical
  now works at all (QAROS's default rules had none).
- The selected object is outlined in the headset, in Blender's orange, as in Blender's viewport:
  selected in the headset or in Blender. Needs a QAROS whose ANARI device draws the selection
  outline, and a backend that renders object ids (VisRTX, OSPRay, Helide; not VisGL).
- The stream follows the 3D viewport's shading: **Wireframe** streams mesh edges as thin lines,
  **Solid** matte surfaces in the viewport colour, **Material Preview** and **Rendered** the
  exported materials, with the scene's lamps and World as the viewport's options say. The QAROS
  tab's **View** panel can fix one shading instead.
- **Renderer** in the QAROS tab: choose VisGL, VisRTX, OSPRay, Helide or Automatic; while
  streaming, the stream restarts on the new one. No Blender restart.
- **Active Object** in the QAROS tab follows Blender's selection: what the stream does with the
  object, its **Stream to QAROS** setting (also in **Properties → Object → QAROS**), the material
  values the stream uses and its transform. **Select an object** when nothing is selected.
- **Stream to QAROS** per object: off, the object stays in Blender only. Saved with the `.blend`.

### Changed

- The QAROS tab is Blender-style: collapsible sub-panels (Active Object, View, Renderer, Streams
  To, Headset, Diagnostics), icons for the status and on buttons, help in tooltips. Material
  notes and objects left out moved to **Diagnostics**, closed by default.
- **Backend** preference is now **Renderer** and applies at the next Start instead of after a
  Blender restart.

- Blender decides what every hand gesture in the app volume does; QAROS only reports gestures and
  draws the rays. While streaming the add-on replaces the volume's gesture rules, and restores them
  when it stops.
- One selection for every user, Blender's: the controls panel shows the object selected in the
  headset as well as in Blender, and a click on empty space no longer clears it.

## [0.4.1] - 2026-11-15

### Added

- **Streams to** in the QAROS tab chooses the devices the scene streams to: **All devices** (the
  default, as before) or a checkbox per connected headset and Visualizer receiver, following devices
  as they join and leave, applied at once and saved with the `.blend`. A Blender started from QAROS
  without a file streams to every device. Needs a QAROS whose ANARI device takes `qar.targets`; an
  older one keeps streaming to every device and the tab says so.
- **VisRTX materials** preference: **Physically based (metal, grain)**, the default, or **Matte
  (smooth)**. Before, VisRTX always streamed matte materials.
- The scene's World (an equirectangular Environment Texture with its strength and Mapping
  rotation, or a plain colour) becomes an environment light on a backend that can light with an
  environment it does not draw. None of today's backends can: VisGL has no environment light,
  OSPRay's streaming renderer ignores it and VisRTX draws it behind the scene, so the World is
  left out there without an error (console: `world: not streamed`).

### Changed

- Gaussian splats, point cloud objects and meshes without faces are not streamed. The tab and the
  console now say so once per object, and **Fit scene to volume** frames only what is streamed.
- **Automatic** backend tries VisGL first, then VisRTX, OSPRay and Helide. Needs a QAROS whose
  ANARI device reads `QAR_ANARI_BACKEND_ORDER`; an older one keeps starting with VisRTX.
- VisRTX streams physically based materials (metal, highlights, emission) by default, with grain
  on faces lit by the ambient light in a moving view.

### Fixed

- Moving, turning or scaling the app volume's content only changes the view, never Blender's
  scene: after a click selected an object, a one-hand drag moves that object only when it grabs
  it. A drag anywhere else (the controls panel's title bar, empty space, another object) moves the
  view, or nothing, and leaves Blender's objects where they are.

## [0.4.0] - 2026-11-15

### Added

- Streams the open scene into a QAROS app volume through the QAROS ANARI device: VisGL, OSPRay and
  Helide backends, constant Principled material inputs, lights in Cycles units, culling outside
  the app volume, batching of static objects.
- App volume naming per Blender ("Blender", "Blender 2", ...) and **Fit scene to volume**.
- Controls panel in the headset: Object, Material, Frame and Panels tabs, undo and redo; tabs and
  Blender panels chosen in the preferences.
- Pointing into the app volume selects an object and moves it with a one-hand drag.
- **File → Import → USD for QAROS** keeps shape materials, opacity and light radii of USD scenes.
- A Blender started from QAROS quits when QAROS stops it, saving `quit.blend` first.
- A Blender the QAROS Visualizer's Blender tile starts streams by itself: with
  `QAR_BLENDER_AUTO_START=1` (also `true`, `on`, `yes`) the add-on presses **Start streaming** once
  after Blender has loaded. Off words (`0`, `false`, `off`, `no`) or no value keep the button; other
  text is off with a warning. A failed start is not retried.
- A Blender started with `--addons qaros_anari` alone (QAROS starts Blender so) streams with the
  preferences' defaults when Blender's preferences do not list the add-on, as in a portable or
  never-started Blender, instead of failing with `key "qaros_anari" not found`.
- Releases on GitHub: `qaros_blender_anari-<version>.zip` for **Install from Disk** and a `manifest.json`
  from which the QAROS Visualizer's Blender tile installs the latest add-on. The first release is
  0.4.0, above the 0.3.1 that QAROS builds carried, so those installs are offered the update.
- With **ANARI folder** empty, the add-on loads the ANARI device of the QAROS that started Blender
  (`QAR_ANARI_FOLDER`), else the first folder on the system `PATH` holding `anari.dll` and
  `anari_library_qaros.dll`.
