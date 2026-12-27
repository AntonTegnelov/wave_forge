//! Renders a chunk's solve, round by round, as PNG frames and, when `ffmpeg` is on the machine, a
//! video (developer tool).
//!
//! The chunk is the one `wave-forge` generates from the same rule file, size and seed, solved on the
//! GPU. Each frame is the state after another `--stride` steps of work (`solve_frames`); undecided
//! cells are left out of the 3D views, so the chunk fills in as the solver decides it.

use anyhow::{Context, Result, ensure};
use clap::Parser;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;
use wave_forge::{BlockSolver, ChunkShape, Prior, Ruleset, SolverConfig, WgpuBackend};
use wfc_devtools::TileGrid;
use wfc_devtools::render::{self, Style};
use wfc_devtools::solve_frames::{FrameCell, solve_frames};

#[derive(Parser)]
#[command(about = "Render a chunk's solve as frames and a video (developer tool)")]
struct Args {
    /// RON rule file, a module set or a tile set, as `wave-forge` takes.
    #[arg(short, long, value_name = "FILE")]
    rule_file: PathBuf,
    /// Cells along x.
    #[arg(long, default_value_t = 8)]
    width: u32,
    /// Cells along y.
    #[arg(long, default_value_t = 8)]
    height: u32,
    /// Cells along z.
    #[arg(long, default_value_t = 8)]
    depth: u32,
    /// The solve's seed.
    #[arg(long, default_value_t = 0)]
    seed: u32,
    /// Steps of the solver's work between frames.
    #[arg(long, default_value_t = 1)]
    stride: u32,
    /// Directory for the frames, `frame_0000.png` on, and `solve.mp4`.
    #[arg(short, long, default_value = "solve")]
    out: PathBuf,
    /// Frames per second of the video.
    #[arg(long, default_value_t = 12)]
    fps: u32,
    /// Edge length of one cell in pixels.
    #[arg(long, default_value_t = 12)]
    cell_px: u32,
    /// Tile index that represents empty space (for example air) in 3D views. Repeatable.
    #[arg(long = "empty-tile")]
    empty_tiles: Vec<usize>,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let file = wfc_rules::loader::load_rule_file(&args.rule_file)
        .with_context(|| format!("loading {}", args.rule_file.display()))?;
    let ruleset = Ruleset::new(file.rules(), &file.tileset().weights)?;
    let tiles = ruleset.num_tiles();
    let shape = ChunkShape {
        x: args.width,
        y: args.height,
        z: args.depth,
    };
    let backend = WgpuBackend::from_env()?;
    let config = SolverConfig::default();
    let mut solver = BlockSolver::new(backend, Arc::new(ruleset.clone()), config)?;
    let frames = solve_frames(
        &mut solver,
        &ruleset,
        shape,
        &Prior::open(tiles),
        args.seed,
        args.stride,
        config.max_attempts,
    )?;

    // An undecided cell is drawn as a tile index past the rule set's, which the 3D views leave out.
    let undecided = tiles as usize;
    let mut empty_tiles = args.empty_tiles.clone();
    empty_tiles.push(undecided);
    let style = Style {
        palette: &[],
        empty_tiles: &empty_tiles,
        cell_px: args.cell_px,
    };
    std::fs::create_dir_all(&args.out)
        .with_context(|| format!("creating {}", args.out.display()))?;
    // A longer earlier run's frames would otherwise run on into this one's video.
    for entry in std::fs::read_dir(&args.out)? {
        let path = entry?.path();
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or_default();
        if name.starts_with("frame_") && path.extension().is_some_and(|ext| ext == "png") {
            std::fs::remove_file(&path).with_context(|| format!("removing {}", path.display()))?;
        }
    }
    for (index, frame) in frames.iter().enumerate() {
        let grid = TileGrid::new(
            args.width as usize,
            args.height as usize,
            args.depth as usize,
            frame
                .iter()
                .map(|cell| match cell {
                    FrameCell::Tile(tile) => *tile as usize,
                    FrameCell::Open(_) => undecided,
                })
                .collect(),
        )
        .map_err(anyhow::Error::msg)?;
        let path = args.out.join(format!("frame_{index:04}.png"));
        render::render_four_view(&grid, &style)
            .save(&path)
            .with_context(|| format!("writing {}", path.display()))?;
    }
    println!("wrote {} frames to {}", frames.len(), args.out.display());

    let video = args.out.join("solve.mp4");
    let encoded = Command::new("ffmpeg")
        .args(["-loglevel", "error", "-y", "-framerate"])
        .arg(args.fps.to_string())
        .arg("-i")
        .arg(args.out.join("frame_%04d.png"))
        // H.264 in yuv420p, which players take, needs even sides.
        .args([
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-pix_fmt",
            "yuv420p",
        ])
        .arg(&video)
        .output();
    let encoded = match encoded {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            println!("no ffmpeg on the PATH, so no video; the frames are the solve");
            return Ok(());
        }
        encoded => encoded.context("running ffmpeg")?,
    };
    ensure!(
        encoded.status.success(),
        "ffmpeg failed: {}",
        String::from_utf8_lossy(&encoded.stderr)
    );
    println!("wrote {}", video.display());
    Ok(())
}
