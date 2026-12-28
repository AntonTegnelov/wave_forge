# Screen saver

Places a city block by block, showing how the solver works. The city is one the world generator
makes on the GPU, 4 by 4 chunks of the city module set (`examples/city.ron`). The generator's
batches are kept and each region is solved again step by step, so what appears on screen is the
generator's own work:

- blocks appear where the solver decides a cell, and small blue cubes mark the cells that
  propagation has narrowed to a few modules;
- blocks vanish again where the solver meets a contradiction and goes back;
- the cells around a chunk (its halo) are solved with it and then thrown away;
- a chunk that cannot be placed stays empty until a repair solves it again, rewriting cells of its
  neighbours.

Chunks that the generator solves in one dispatch are shown one after another. A finished city stays
for 12 seconds, then the next seed starts. Any key or click ends it, and so does moving the mouse
when it is full screen. It covers one monitor.

It needs a GPU with Vulkan, Metal or DirectX 12, as Wave Forge does.

## Running it

From the repository root:

```bash
cargo run --release -p wave_forge_screensaver              # full screen
cargo run --release -p wave_forge_screensaver -- --window  # in a window
```

## As a Windows screen saver

Build it on Windows with the command above, copy `target\release\wave_forge_screensaver.exe` to a
file ending in `.scr`, right-click it and choose *Install*. It takes the arguments Windows passes:
`/s` runs it, and the settings dialog's configure and preview do nothing. This has not been tried
on a Windows machine yet.
