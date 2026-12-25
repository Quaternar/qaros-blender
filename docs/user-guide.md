# Blender user guide

The **QAROS ANARI Streaming** add-on streams the scene open in Blender into an app volume, live, to every headset and visualizer in the session. You keep working in Blender as usual: moving an object, editing a mesh or changing a material shows up in the room within a moment. Blender's own viewport and renderers are not involved; the picture comes from an [ANARI](https://www.khronos.org/anari/) renderer (the *backend*) that QAROS runs inside Blender.

```mermaid
flowchart LR
    B[Blender scene] -->|add-on| D[QAROS ANARI device]
    D -->|renders with| R[backend: VisGL, OSPRay or Helide]
    D -->|stream| H[Hub]
    H --> T[headsets and visualizers]
```

## Requirements

| What | Needed |
|---|---|
| QAROS | installed with the **ANARI device** component (setup section **ANARI applications**, or `/ANARI`; see [Installation](https://docs.quaternar.com/docs/operator-guide/installation))) |
| OSPRay backend | optional: the setup's **OSPRay backend (CPU)** section (`/OSPRay`) |
| Blender | 4.5 LTS to 5.x, on the QAROS PC (Windows). Blender 6 is not supported yet |
| GPU | OpenGL 4.3 for the VisGL backend; the CPU backends need none |

## Set up

1. Install the add-on, one of:
   - **QAROS Visualizer:** the **Blender** tile in Source Applications downloads the latest release of the add-on and starts Blender with it (see [Start Blender from QAROS](#start-blender-from-qaros)).
   - **Install from Disk:** download `qaros_blender_anari-<version>.zip` from this repository's [latest release](https://github.com/Quaternar/qaros-blender/releases/latest) and install it in Blender: **Edit → Preferences → Add-ons**, then **Install from Disk** and pick the ZIP. Enable **QAROS ANARI Streaming**. To update, install a newer ZIP the same way.
2. Leave **ANARI folder** in the add-on's preferences empty: the add-on then uses the ANARI device QAROS installed.
3. Optionally choose a **Renderer** in the QAROS tab (see [Backends](#backends)). **Automatic** is right for most PCs.

## Stream a scene

1. In the 3D View, open the sidebar (`N`) and its **QAROS** tab.
2. Optionally type an **App volume** name (see [App volume](#app-volume)); empty means **Blender**.
3. Click **Start Streaming**.
4. The first time, QAROS asks **"Allow Blender to join QAROS?"**: check the publisher and path, then click **Allow** (see [Approved local apps](https://docs.quaternar.com/docs/operator-guide/source-applications#approved-local-apps)). Later starts join at once.
5. The scene appears in its app volume. Click **Stop** to end it; Blender keeps running. The refresh button beside **Stop** restarts the stream.

### The QAROS tab

The tab is a panel with collapsible sub-panels, like Blender's own. Hover over a button or field for what it does.

| Panel | What it holds |
|---|---|
| **QAROS** | the status (icon in the header too: unlinked when off, a clock while joining or stopping, linked while streaming, a warning sign on an error), **Start Streaming** or **Stop** and restart, the **App volume** name |
| **Active Object** | the object Blender's selection makes active, selected in Blender or in the headset (see [Active object](#active-object)); **Select an object** when nothing is |
| **View** | the [stream shading](#stream-shading) and **Fit Scene to Volume** |
| **Renderer** | the [backend](#backends) and the settings read when streaming starts (frame rate, resolution, VisRTX materials) |
| **Streams To** | the devices that get the stream (see [Choose devices](#choose-devices)) |
| **Headset** | the [tool](#pointing-into-the-volume) hand gestures use, and whether the controls panel opened |
| **Diagnostics** (closed) | objects and triangles streamed, objects outside the volume, and every material approximation or object left out (also in Blender's console); a warning sign in its header when there is one |

### Active object

**Active Object** follows Blender's selection: click an object in the viewport, the outliner or the headset and the panel shows it.

- The eye button beside its name is the object's **Stream to QAROS** setting: off, the object stays in Blender only and leaves the stream at once. It is saved with the `.blend` and also sits in **Properties → Object → QAROS** (the checkbox in the panel header). Off on an object that instances a collection leaves out the whole instance.
- The line below says what the stream does with it: streamed, outlined in the headset (the selection), left out, hidden in the viewport, or why it cannot be streamed.
- Its active material, with the values the stream uses: the Principled BSDF's **Base Color**, **Metallic**, **Roughness** and **Alpha**, or in **Solid** shading the material's **Viewport Color**. A linked input is shown as not streamed.
- **Transform** (closed) holds location, rotation and scale: what the headset's **Object** tab edits.

### Stream shading

The headsets see the scene shaded like Blender's 3D viewport: switch the viewport's shading (`Z`, or the buttons in its header) and the stream follows within a quarter of a second. The row of buttons in **View** chooses instead: the first (a chain link, **Follow Viewport**, the default) follows the largest 3D viewport; the others fix one shading for the stream whatever the viewport shows. The line below names the shading in use.

| Shading | The stream shows |
|---|---|
| **Wireframe** | each mesh's edges as thin light grey lines (a quad shows its four sides), lit by the studio light; the faces are empty |
| **Solid** | matte surfaces in Blender's solid colour: the material's **Viewport Display → Color** (Blender's default **Material** colour), or the viewport's **Single** colour; grey for faces without a material and for Object, Random, Attribute and Texture colours. Lit by the studio light |
| **Material Preview** | the exported materials ([Materials](#materials)); the scene's lamps and World only when the viewport's **Scene Lights** and **Scene World** options are on, otherwise the studio light |
| **Rendered** | the exported materials with the scene's lamps and World (the viewport's own Scene Lights and Scene World options for Rendered, on by default). The stream before this release |

- A change rebuilds the whole scene in the new shading, which takes a moment on a large scene.
- The studio light is one sun from above and in front, plus the **Ambient light**; Blender's studio lights, MatCaps and HDRI previews are not streamed.
- Wire width is a thousandth of the scene's size when Wireframe starts.

### Choose devices

By default the scene streams to every device in QAROS: every headset and every receiver of a Visualizer, also those that join later. **Streams to** in the **QAROS** tab narrows that, like **Streams to** of an app in the Visualizer's Source Applications:

1. Start streaming. Once it runs, the tab lists the connected devices, each with a checkbox; the list follows devices as they join and leave.
2. Untick a device to stop streaming to it, or untick **All devices** and tick the ones you want. A dot beside a device means it is receiving the stream now.
3. Tick **All devices** to stream to everyone again.

- A change applies at once; no Stop or Start.
- Unticking **All devices** keeps every connected device ticked until you untick one.
- A chosen device that leaves stays in the list as *not connected* and gets the stream again when it comes back.
- Unticking every device streams to nobody; the app volume stays.
- The choice is saved with the `.blend` file, like the **App volume** name. A new scene, and a Blender started from QAROS without a file, streams to every device. A file saved on another QAROS lists its devices as *not connected*.
- **Users** (preferences) is the most devices served at once, 2 by default; the tab warns when more are chosen.
- An older QAROS cannot choose: the tab says so and streams to every device.

### Start Blender from QAROS

The visualizer's **Blender** tile in [Source Applications](https://docs.quaternar.com/docs/operator-guide/source-applications) starts Blender with the add-on enabled, and the add-on clicks **Start Streaming** by itself once Blender has loaded (`QAR_BLENDER_AUTO_START=1`). If that start fails, for example because the first-run approval was declined, it is not repeated: click **Start Streaming** yourself.

You can also add Blender to the visualizer's [Source Applications](https://docs.quaternar.com/docs/operator-guide/source-applications) and start it from there:

1. Switch the visualizer to the **Developer** UI mode (Settings).
2. **+ Add source app** → **QAROS API app**, **Executable** `blender.exe` (for example `C:\Program Files\Blender Foundation\Blender 4.5\blender.exe`). **Arguments** are passed to Blender, one per line, for example a `.blend` file to open.
3. Launch the new tile, then click **Start Streaming** in the add-on.

**Stop** in the visualizer quits that Blender at once, without a save prompt. Blender saves the session to `quit.blend` first: **File → Recover → Last Session** brings unsaved work back. A Blender you started yourself is never closed by QAROS.

## App volume

The scene streams into one app volume. Its name is the **App volume** field in the **QAROS** tab, saved with the `.blend` file.

| Field | Volume |
|---|---|
| empty (default) | **Blender**, or **Blender 2**, **Blender 3**, … when another Blender on this PC already shows one; the tab says which |
| a name | that volume only; if another Blender already shows it, streaming does not start and the tab asks for another name |

Change the name while stopped: **Stop**, edit, **Start Streaming**. Move, rotate and scale the volume like any other app volume.

**Moving the content is a view change.** Moving, turning or scaling the scene in its volume (gestures in a headset, the Visualizer's mouse, **Fit Scene to Volume**) moves every user's camera over the scene: Blender's objects, and so its file and undo history, stay as they are. Only edits made on purpose change the scene: the panel's sliders, and the gestures of the **Object selection** tool (below).

- **Placement:** the world origin of the scene sits at the centre of the app volume. Blender's Z-up becomes the room's up. **Fit Scene to Volume** (QAROS tab) places and scales the scene to fill the volume instead; it is not repeated when the scene changes.
- **Size:** **Scale** (preferences) is room metres per Blender unit, 0.25 by default: a 4 m Blender scene fills a 1 m volume. It applies when the volume is first created. A volume that already exists keeps its own scale and position, including changes made in the room, across Blender restarts; to start over with the preference, stream into a new **App volume** name.
- **Outside the volume:** objects whose bounds lie entirely outside the app volume are not streamed. They come back as soon as the volume moves or grows to include them.

## Controls panel in the headset

While streaming, every user sees a **Blender** panel beside the app volume. It edits the **active** object, whether it was selected in the headset or in Blender, and follows each new selection at once:

| Tab | Edits |
|---|---|
| **Tools** | what hand gestures in the volume do: **Navigation** or **Object selection** ([below](#pointing-into-the-volume)) |
| **Object** | location, rotation (degrees), scale |
| **Material** | Principled base colour, roughness, metallic |
| **Frame** | current frame, play |
| **Panels** | Blender's own panels (Transform, Relations, Visibility by default), with Blender's labels and limits |

- Undo and redo buttons on the panel; a released slider drag is one undo step in Blender.
- Name, Parent and Parent Bone are typed on the headset's virtual keyboard; file paths stay read-only.
- Several users editing the same value: the last edit wins.
- Which tabs and which Blender panels the controls panel offers is set in the add-on's preferences (**Controls panel in the headset**); a hidden tab's edits are refused. The QAROS tab's **Headset** panel says whether it opened.
- When QAROS cannot show the panel, streaming goes on without it and the tab says **No controls panel**.

### Pointing into the volume

The tool decides what a gesture does. Choose it on the panel's **Tools** tab, or in the QAROS tab's
**Headset** panel and the add-on's preferences (**Tool**); all three show the same tool, which holds
for every user.

| Gesture | Navigation (the default) | Object selection |
|---|---|---|
| Click an object | nothing | selects it and makes it active |
| Double tap an object (two clicks of one hand within half a second) | selects its whole model (the top of its parent chain) and makes it active | selects its whole model and makes it active |
| One-hand drag | pans the view (the scene in its volume) | moves the selected object, when the drag starts on it |
| Two hands apart or together | zooms the view about the volume's centre | scales the selected object about its origin |
| Two hands turning | turns the view about the volume's centre | turns the selected object about its origin, around the vertical |

- Selecting picks with Blender's own ray cast against the scene, along the hand's ray. The object
  becomes Blender's selected and active object: the viewport and outliner show it, and the panel
  shows its values. A double tap takes the whole model: a glTF that imports as an empty with child parts selects the empty, and moving it moves every part (the parts show selected in Blender). A click with **Object selection** takes the single part it hits. A child moves in world space and keeps its parent; a collection instance
  selects and moves the object that instances it.
- A click or double tap on empty space keeps the selection: a pinch on the panel itself must not
  take its object away. Deselect in Blender.
- With **Object selection**, a gesture never moves the view. With nothing selected, or a one-hand
  drag that does not start on the selected object (empty space, another object, a panel's title
  bar), it does nothing, and Blender's console says why.
- In the Visualizer, these gestures come from its simulated hand: hold **Space**, point, and press
  the left button briefly to click (a pinch shorter than 0.3 s) or hold it to drag. The mouse alone
  is the Visualizer's own control and moves the view: its clicks carry no aim and select nothing.
- While a hand pinches for a click, and for a moment after, its ray turns solid green; then it is
  the dotted white pointer again. A drag or two-hand gesture draws a darker green.
- The selected object is outlined in the headset as in Blender's viewport, in Blender's orange,
  whether it was selected in the headset or in Blender. On **VisGL** the stream shows no outline:
  that backend renders no object ids. VisRTX, OSPRay and Helide outline it.
- Moving a panel never moves the scene in Blender: panels stay where you put them, beside the
  volume when they first open.

## USD files

Use **File → Import → USD for QAROS (.usd\*)**. It runs Blender's USD import with **Import All Materials** and corrects what that import leaves out of the stream:

- primitive shapes (sphere, cube, cylinder, cone, capsule, plane) get the material bound to them;
- preview-surface opacity becomes **Alpha**, not transmission;
- sphere light radii are scaled with the stage's units;
- materials nothing uses are removed.

Blender's own **File → Import → Universal Scene Description** gets the first two corrections too, while the add-on is enabled. Faces without a material stream their colour attribute (for example USD `displayColor`).

## Backends

| Backend | Runs on | Look | Speed in a headset | Use it for |
|---|---|---|---|---|
| **VisGL** | GPU (OpenGL 4.3) | lit, with shadows; colour, metallic, roughness, emission, transparency | 30 fps for scenes of thousands of objects | headsets: the default choice |
| **OSPRay** (Intel) | CPU | flat shading with hard shadows; colour and transparency only | about 20 fps for a scene that fills the view | PCs without a usable GPU |
| **Helide** | CPU | simple reference shading; no transparency | a few fps | checking a result against a second renderer |
| **VisRTX** (NVIDIA, where installed) | NVIDIA RTX GPU | ray traced, with shadows; metallic, roughness and emission with grain in a moving view, or smooth matte (**VisRTX materials**) | 30 fps for the cube scene | comparing with a ray tracer |

- Choose it with **Renderer** in the QAROS tab (or the add-on's preferences); each entry's tooltip says what it is for.
- **Automatic** (default) uses the first of VisGL, VisRTX, OSPRay and Helide that starts on this PC: VisGL first, for its physically based materials without grain. A QAROS whose ANARI device does not know this order yet starts with VisRTX instead; choose **VisGL** to be sure.
- **A change applies at once:** while streaming, choosing another renderer restarts the stream on it (Stop, then Start, into the same app volume; users see the scene again after a moment). While QAROS still answers the first join, it applies at the next **Start**, and the **Renderer** panel says **Renderer: restart to apply** with a restart button. Stopped, it applies at the next **Start**.
- The **Renderer** panel names the backend rendering and its material model while streaming. A renderer that is not installed or does not start on this PC fails the start with the reason in the status line; choose another.
- There is no Vulkan ANARI renderer. VisGL renders with OpenGL and writes its frames straight into the stream's Vulkan images on the GPU.
- The CPU backends render at half the headset's resolution per side by default and are upscaled; see **Render scale** below.
- A stream that keeps every CPU core busy runs on OSPRay or Helide, not on VisGL: check the **Renderer** panel.
- **ANARI folder** takes effect only when Blender restarts; the **Renderer** panel says so when it was changed.

## Preferences

**Edit → Preferences → Add-ons → QAROS ANARI Streaming**. **Render rate**, **Render scale** and **VisRTX materials** are also in the QAROS tab's **Renderer** panel when Blender's preferences list the add-on (not in a Blender QAROS started with the add-on for that session only):

| Setting | Default | Meaning | Applies |
|---|---|---|---|
| **ANARI folder** | empty | folder with `anari.dll` and `anari_library_qaros.dll`; empty uses the ANARI device of the QAROS that started Blender, else the installed one on the system `PATH` | after a Blender restart |
| **Renderer** | Automatic | the backend, see [Backends](#backends); also in the QAROS tab | next start; the QAROS tab restarts a running stream |
| **Users** | 2 | how many headsets and visualizers can watch at once | next start |
| **Render rate** | 30 | frames per second each user's headset gets (1 to 120). Lower leaves the renderer time for more users and the CPU backends; changes to the scene then show later, while head motion stays smooth (the headset warps the newest frame). A QAROS older than this setting ignores it and renders at 30 | at once |
| **Render scale** | 0 | share of the headset's resolution each eye renders at, upscaled for the headset: 0 is automatic (half on OSPRay and Helide, full on VisGL), otherwise 0.25 to 1. Below full resolution the status ends with the share in use, for example "at 50 % resolution" | next start |
| **Scale** | 0.25 | room metres per Blender unit | when the app volume is created ([App volume](#app-volume)) |
| **Near**, **Far** | 0.1, 100 | depth range in Blender units; content outside it is not drawn | next start |
| **Ambient light** | 0.3 | constant light on faces that no lamp reaches | next start |
| **VisRTX materials** | Physically based (metal, grain) | on VisRTX: **Physically based** shows metal, highlights and emission, with grain on faces lit by the ambient light in a moving view; **Matte (smooth)** streams colour only, without grain. Also in the QAROS tab's **Renderer** panel | next start, or the panel's restart button |
| **Texture size** | 4096 | longest side, in pixels, an image texture is averaged down to before the renderer gets it: 1024, 2048 or 4096. Lower it when many large images fill the graphics card's memory (each 4096 × 4096 image takes 64 MB, 85 MB on VisGL) | at once, also while streaming |
| **Bake size** | 1024 | side, in pixels, of the image a material input is baked into with Cycles (**Bake Unsupported Inputs**, [Image textures](#image-textures)): 512, 1024 or 2048. Larger is sharper, but Blender waits longer for each bake | at once, also while streaming (every bake runs again) |
| **Compress textures** | off | sends image textures block-compressed (BC7; BC6H for emission images with values above 1): a quarter of the graphics memory (a 4096 × 4096 image 16 MB instead of 64, 85 on VisGL), a sixteenth for bright emission images. Slightly less sharp, and on VisGL textures far from the viewer shimmer. Needs VisGL or VisRTX from a QAROS that supports it; other renderers, and images whose sides are not multiples of 4, stay uncompressed | next start |
| **Tool** | Navigation | what hand gestures in the app volume do ([Pointing into the volume](#pointing-into-the-volume)); also chosen on the panel's **Tools** tab and in the QAROS tab's **Headset** panel | at once |
| **Controls panel in the headset** | every tab; Transform, Relations, Visibility | which tabs the [controls panel](#controls-panel-in-the-headset) shows, and the Blender panels on its **Panels** tab (**Default panels** restores them) | at once |

## Materials

The add-on streams each material's **Principled BSDF** that feeds **Surface** on the active **Material Output** (target **All**); reroutes in between are fine. The inputs' constant values are read, and images on them ([Image textures](#image-textures)).

| Principled input | Streamed as | When linked to another node |
|---|---|---|
| **Base Color** | surface colour | the material's viewport colour |
| **Metallic** | metalness | non-metallic |
| **Roughness** | roughness | 0.5 |
| **Alpha** | transparency (coverage) | opaque |
| **Emission Color** × **Emission Strength** | self-illumination | no emission |
| **IOR**, **Specular IOR Level** | how strongly a non-metal reflects (highlights) | IOR 1.5, level 0.5 |
| **Specular Tint** | colour of a non-metal's reflection | white |
| **Normal** | a normal map ([Image textures](#image-textures)) | the mesh's normals |
| **Coat Weight**, **Coat Roughness** | a clear glossy layer over the surface | no coat, roughness 0.03 |
| **Sheen Weight** × **Sheen Tint**, **Sheen Roughness** | a soft sheen at grazing angles (velvet, cloth) | no sheen (Weight), white, 0.5 |
| **Transmission Weight** | glass: what is behind shows through, tinted by Base Color and bent by **IOR** | no transmission |
| **Thin Film Thickness**, **Thin Film IOR** | soap-bubble and oil-film colours in the reflection | no film, 1.33 |

What each backend shows:

| | VisGL | OSPRay | Helide | VisRTX |
|---|---|---|---|---|
| Base Color | yes | yes | yes | yes |
| Metallic, Roughness, Emission | yes | no (matte) | yes | yes, or no with **VisRTX materials** Matte |
| Alpha | yes | yes | no (opaque) | yes |
| IOR, Specular IOR Level | yes | no (matte) | no | yes, or no with **VisRTX materials** Matte |
| Specular Tint, Coat, Sheen | yes¹ | no | no | yes, or no with **VisRTX materials** Matte |
| Transmission, Thin Film | yes¹ ² | no | no | yes, or no with **VisRTX materials** Matte |

¹ Needs QAROS 0.10.0 or newer; with an older QAROS **Diagnostics** says coat, sheen, transmission or thin film is not drawn.

² VisGL draws glass as a thin wall over what is opaque behind it: glass behind glass shows only the
opaque scene, a solid glass object bends the view once, and glass still casts a full shadow. Glass in
front of nothing stays see-through in the headset.

- **Material with nodes off,** or a shader other than a Principled BSDF (mix shaders, groups): the viewport display colour and alpha, with a note in **Diagnostics**.
- **Lights:** a sun stays a sun; point, spot and area lamps become point lights. A scene without lamps gets one sun. **Ambient light** lights the faces lamps miss.
- **World:** an **Environment Texture** (equirectangular image, for example an HDRI) on the World's **Background**, with its **Strength** and the rotation of a **Mapping** node, or the Background's plain colour, becomes an environment light that lights and reflects in the scene without being drawn behind it: metal reflects it as in EEVEE. In **Material Preview** (and **Rendered** with the viewport's **World** option off) Blender lights the viewport with its studio HDRI instead, and so does the stream, with the HDRI's intensity and rotation. Only **VisGL** of a QAROS that has its environment light gets it; on VisRTX, OSPRay and an older QAROS the World is left out without a message (the console says `world: not streamed`), and metal reflects only the lamps and the ambient light.
- **Coat** is drawn clear at IOR 1.5: **Coat Tint**, **Coat IOR** and **Coat Normal** are not streamed (**Diagnostics** says so for Tint and IOR).
- **Not streamed:** procedural textures and vertex colours (unless baked, [Image textures](#image-textures)), displaced geometry from the material (a **Displace** modifier streams; the material's displacement shows as bump, [Image textures](#image-textures)), **Vector Displacement**, subsurface, anisotropy and the other advanced Principled inputs, and images on them or on IOR, Specular and Thin Film.
- Shading follows the backend, so the picture does not match Blender's viewport, EEVEE or Cycles exactly.

### Image textures

An **Image Texture** node shows its image in QAROS on these inputs:

| Input | How to connect it | VisGL | VisRTX | Helide | OSPRay |
|---|---|---|---|---|---|
| **Base Color** | image **Color** | yes | yes | yes | yes |
| **Metallic**, **Roughness** | image **Color**, or one channel through **Separate Color** | yes | yes | no | no |
| **Alpha** | image **Alpha** (cut-outs, leaves) | yes | yes | no | yes |
| **Emission Color** | image **Color**; **Emission Strength** multiplies it | yes | yes | no | no |
| **Normal** | image **Color** (Non-Color) → **Normal Map** (Tangent Space); its **Strength** (a value, not linked) carries over | yes¹ | yes | no | no |
| **Normal** (relief from a height image) | image → **Bump** **Height**, optionally over a **Normal Map** on its **Normal**; or image → **Displacement** **Height** → **Material Output** **Displacement** | yes¹ | yes | no | no |
| **Coat Weight**, **Coat Roughness**, **Sheen Roughness** | image **Color** (Non-Color), or one channel through **Separate Color** | yes¹ | yes | no | no |
| **Sheen Tint** | image **Color**; **Sheen Weight** multiplies it | yes¹ | yes | no | no |
| **Transmission Weight** | image **Color** (Non-Color), or one channel through **Separate Color** | yes¹ | yes | no | no |

¹ Needs QAROS 0.10.0 or newer. With an older QAROS the surface shows without relief, coat, sheen
or transmission, and **Diagnostics** says so.

- **Between the image and the input,** these carry over:
  - reroutes, **Separate Color** (RGB), and **Mapping** on the image's **Vector** (tiling, offset, rotation);
  - a **Mix** (Mix, Multiply, Add, Subtract or Screen) with a constant factor and a constant other colour;
  - **Invert** and **Bright/Contrast** with constant settings;
  - **Math** Add, Subtract, Multiply, Divide or Multiply Add with constants, and **Clamp**.

- **Other nodes on images** are worked out pixel by pixel into an image of their own, which streams like any other: **Color Ramp**, **Hue/Saturation**, **Gamma**, **RGB Curves**, **Float Curve**, every **Math** operation but Smooth Min/Max, **Clamp**, **Map Range** (Float), **Mix** of two images in any mode but Hue, Saturation, Value and Color (also with a linked factor), **Separate**/**Combine Color** (RGB, HSV, HSL), **RGB to BW**, **Value** and **RGB**, and **node groups** made of these. All images in such a chain must read the same UV map through the same Mapping and extension. The result is worked out on the image's pixels, so a hard edge (a Constant ramp) looks soft when seen very close. It is worked out in the background on up to 8 cores: an edit shows after about 0.4 s for a 2048 × 2048 image and 2 s for 4096 × 4096, while Blender keeps working and the headset keeps the previous look.
- **Bump** and the material's **Displacement** become a normal map worked out from the height image's slopes, as Cycles bends the surface: **Strength**, **Distance** and **Invert** of the Bump, **Scale** and **Space** of the Displacement node, and a **Mapping** on the image carry over. The height may come through any of the nodes above. A Bump over a **Normal Map** bends that normal map; both must read the same UV map and Mapping. A material's displacement shows as Cycles' **Bump Only** does; with **Displacement** or **Both** the geometry is not displaced, with a note (use a **Displace** modifier for that). Where a **Normal Map** feeds the Principled **Normal**, the displacement does not show, as in Cycles. **Distance** and **Scale** are lengths, so the relief depends on how much surface one UV unit covers: the stream measures that on the meshes using the material (with their object scale) and works the image out again when it changes by about 10 %. A material on meshes with very different UV densities shows the bump at their average, with a note. **Filter Width** is not used.
- **Bake Unsupported Inputs** (**Material Properties → QAROS**, or the material in the QAROS tab's **Active Object** panel; off by default) bakes what the stream still cannot follow into an image with Cycles: procedural textures (Noise, Voronoi, Wave, ...), texture coordinates the stream does not work out (Normal, or Generated and Object through nodes other than those above), vertex colours (Color Attribute), geometry and attributes. Each bake makes Blender wait (about a second at the default **Bake size**, [preferences](#preferences)), and runs again a moment after you stop editing the material's nodes, or the object's mesh when the result depends on it. Until a bake is done the input shows its constant value. A bake needs a UV map. A material on several objects is baked once when its nodes read only UVs; when they depend on the object (Generated or Object coordinates, attributes, geometry) it is not baked, and **Diagnostics** says why. Nodes that depend on the view or the lights (Fresnel, Layer Weight, Light Path) are never baked. **Normal** is baked with Cycles' tangent-space Normal pass, together with the material's **Displacement**: a **Normal Map** in Object space, a **Bump** or **Displacement** whose height is procedural, a Bump stacked on another Bump, and Displacement under a Bump. A Normal bake always depends on the object, so it needs the material on one object; it runs again when the mesh changes, not when the object is only scaled. A **Normal Map** in **World** space is never baked: its result changes as the object turns.
- Anything else keeps the input's constant value, and **Diagnostics** names the node.
- **Texture coordinates:** the map a **UV Map** node names, else the mesh's active render UV map, as Blender does; also **Texture Coordinate** **Generated** and **Object** (of the object itself or a named one), through a **Mapping**, and the Image Texture projections **Sphere**, **Tube** and **Box**. These are worked out per vertex, not per pixel, so a texture on a coarse mesh can bend slightly between vertices; a seam or pole of Sphere and Tube is handled per face. **Box** gives each face the side its normal faces most (as **Blend** 0; a higher Blend is drawn as 0, with a note). **Generated** follows the surface after its modifiers (Blender keeps it on the undeformed mesh), and an object instanced several times reads the coordinates of the object itself. A material's images may read two different coordinates (two UV maps, or a UV map and Generated); images reading a third are drawn through the first, with a note. **Normal**, **Camera**, **Window** and **Reflection** coordinates keep the input's constant value, or are baked (below).
- **Closest** interpolation and the **Extend**, **Mirror** and **Clip** extensions carry over. **Cubic** and **Smart** are drawn as **Linear**: renderers offer no smoother filter. **Clip** draws transparent black outside the image, as Blender does; the image is sent once more for it, with a one-pixel border.
- **Image kinds:**

  | Kind | In QAROS |
  |---|---|
  | File, packed into the .blend, 16-bit PNG | streamed |
  | EXR and other float images | streamed; on **Emission Color** values above 1 glow as in Blender, on other inputs they are drawn at 1, with a note in **Diagnostics** |
  | UDIM (tiled) | first tile only, with a note |
  | Movie | first frame, as a still image, with a note |
  | Image sequence | not streamed: the input keeps its constant value, with a note |

- **glTF imports** (packed occlusion/roughness/metallic through **Separate Color**, normal map) stream without notes.
- Shown in **Material Preview** and **Rendered** shading, and in **Solid** with **Color: Texture** (Base Color only).
- In a scene with many images, the images appear one after another when the stream starts; until its image arrives, an input shows its constant value. Blender stays responsive meanwhile.
- **Painting** an image updates the stream within a moment (at most about three times a second for large images). While the brush moves, the stream shows the image at up to 1024 pixels a side; about a second after the last stroke it shows it at full size again.
- An image is averaged down to at most **Texture size** ([preferences](#preferences), 4096 by default) pixels a side; an emission image with values above 1 to at most 2048, since it takes four times the memory (64 MB at 2048 × 2048). **Compress textures** ([preferences](#preferences)) cuts that to a quarter, a sixteenth for those emission images. Where a renderer cannot draw an input's image it shows the image's average, with a note in **Diagnostics**; a matte renderer (Helide, OSPRay) draws only Base Color (and on OSPRay Alpha) and leaves the other inputs out, with a note.

## Troubleshooting

| What you see | Do this |
|---|---|
| Nothing happens after **Start Streaming** | Answer the **Allow Blender to join QAROS?** prompt (tray window, or the visualizer's **Source Applications** panel). An unanswered prompt expires after 120 s. |
| Start fails, no backend loads | Check that QAROS was installed with the **ANARI device** component and leave **ANARI folder** empty. Restart Blender after changing it. A **Renderer** that is not installed fails too: choose **Automatic**. |
| The stream is slow and all CPU cores are busy | The scene runs on OSPRay or Helide. Choose **VisGL** under **Renderer**. |
| The headsets show only grey or only lines | The 3D viewport is in **Solid** or **Wireframe** shading and the stream follows it ([Stream shading](#stream-shading)). Switch the viewport to **Material Preview** or **Rendered**, or choose **Rendered** in the QAROS tab's **View** panel. |
| An object is missing in the headset only | Its **Stream to QAROS** is off: the eye in **Active Object**, or **Properties → Object → QAROS**. |
| Metallic, roughness or emission have no effect | The stream is in **Solid** shading, or **Diagnostics** says **Backend uses a matte approximation** (OSPRay, or VisRTX with **VisRTX materials** Matte). Use Material Preview or Rendered shading, VisGL, or set **VisRTX materials** to Physically based. |
| Metal looks matte compared with Blender's viewport | Blender's **Material Preview** lights metal with a studio HDRI; the stream has no environment to reflect. Add lamps where the reflections should come from. |
| Grain on VisRTX | Physically based materials on VisRTX sample the ambient light at random. Set **VisRTX materials** to Matte, or use VisGL. |
| Editing a Principled node changes nothing | Make sure it feeds **Surface** of the active **Material Output** (target **All**); unconnected nodes are ignored. Set the value directly on the node instead of linking it. |
| A colour turns into the viewport colour | The input is linked through a node the stream does not follow ([Image textures](#image-textures)); **Diagnostics** names it. Turn on **Bake Unsupported Inputs** for a procedural texture, set a constant value, or link the Image Texture more directly. |
| Blender pauses for a moment after editing a material | That material has **Bake Unsupported Inputs** on: each bake makes Blender wait. Lower **Bake size**, or turn the option off. |
| A textured object shows one flat colour | Use **Material Preview** or **Rendered** shading (Solid shows images only with **Color: Texture**), check the image file is found, and that the mesh has a UV map. |
| A normal map shows no relief | Normal maps show on **VisGL** and **VisRTX**; on VisGL only with QAROS 0.10.0 or newer (**Diagnostics** says when QAROS is too old). Choose one under **Renderer**, and check the **Normal Map** node is in Tangent Space. |
| Alpha stays opaque | **Diagnostics** says **Backend lacks alpha blending** (Helide). Use VisGL or OSPRay. |
| Part of the scene is missing | It lies outside the app volume or beyond **Far**. Move or scale the volume, or change **Scale** or **Far**. |
| The scene is tiny or huge | The app volume kept the scale it had from earlier. Stream into a new **App volume** name after setting **Scale** (room metres per Blender unit). |
| A headset or Visualizer receiver shows nothing | **Streams to** in the QAROS tab: tick the device, or **All devices**. With more devices than **Users** (preferences), only that many get the stream. |
| **'…' is already shown by another Blender** | Another Blender streams into that volume. Choose another **App volume** name, or leave it empty. |

## Limitations

- **Whole objects:** an object partly outside the app volume is streamed whole; one large mesh around the viewer is never left out.
- **Large edits cost time in Blender:** a changed object is sent again in full, so editing a very large mesh is slower while streaming.
- **Moving many objects at once is slower:** objects in motion are drawn one by one until they rest for about 2 s.
- **Geometry:** meshes, and curves and volumes as far as they convert to a mesh.
- **Gaussian splats and point clouds are not streamed.** This covers point cloud and Gaussian splat objects (Blender 5.3 and later) and meshes with vertices but no faces, such as a 3DGS PLY imported as loose vertices in Blender 5.2 or earlier. **Diagnostics** and **Active Object** list each as **'name': Gaussian splats and point clouds are not streamed** (**'name': has no faces: not streamed** for other meshes without faces), and the same line is written once per object to Blender's console as `[qaros-anari] ...`. **Fit Scene to Volume** leaves them out, so it frames only what is streamed.
- **Image textures** stream as 8-bit images of at most 4096 pixels a side (**Texture size**; emission images with values above 1 as float images of at most 2048), or block-compressed with **Compress textures** (no smaller mip levels on VisGL, so distant textures shimmer), through UV maps, Generated and Object coordinates (two per material, worked out per vertex), on the inputs and nodes under [Image textures](#image-textures); nodes on images are worked out on the image's pixels, and baked inputs at **Bake size**, on one object's UV map. A bump is drawn at its material's average UV density, so it is stronger or weaker than in Blender on meshes whose UVs are much denser or sparser than the others', and a procedural one streams only when baked. A World-space Normal Map is not streamed. UDIM images show their first tile, movies their first frame; image sequences are not streamed. **Cubic** and **Smart** interpolation are drawn as **Linear**.
- **Mirrored objects on VisGL:** a smooth-shaded object with a negative scale on one axis that moves or is drawn alone shows unlit (dark) on VisGL. Still objects merged with others light correctly; VisRTX is not affected. Known gaps and untested cases: [Quaternar#826](https://github.com/Quaternar/Quaternar/issues/826).
- **One app volume per Blender,** placed at the scene's world origin; no camera, collection or origin object is used to place it.
- Windows only.
