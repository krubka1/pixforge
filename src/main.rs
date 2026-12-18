#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use eframe::egui;

fn main() -> eframe::Result {
    // Hidden helper: regenerate the shipped brush packs in `./brushes`
    // (or `$PIXFORGE_BRUSHES`/an explicit path) from the procedural
    // generators in `brushes.rs`.
    let mut args = std::env::args();
    let _prog = args.next();
    while let Some(a) = args.next() {
        if a == "--gen-brush-packs" {
            // Not ./brushes: the files would load as a second copy of the
            // built-in tips.
            let dir = args.next().unwrap_or_else(|| "brush-tips".to_string());
            return match pixforge::generate_ship_pack(std::path::Path::new(&dir)) {
                Ok(files) => {
                    println!("wrote {} brush-tip files in {dir}:", files.len());
                    for f in &files {
                        println!("  {}", f.display());
                    }
                    Ok(())
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    Err(eframe::Error::AppCreation(e.to_string().into()))
                }
            };
        }
    }

    env_logger::init();

    let options = eframe::NativeOptions {
        renderer: eframe::Renderer::Wgpu,
        viewport: egui::ViewportBuilder::default()
            .with_title("PixForge — Stylized 3D Texture Painter")
            .with_inner_size([1400.0, 900.0])
            .with_min_inner_size([900.0, 600.0])
            .with_app_id("pixforge")
            .with_icon(window_icon()),
        ..Default::default()
    };

    eframe::run_native(
        "PixForge",
        options,
        Box::new(|cc| Ok(Box::new(pixforge::PixForgeApp::new(cc)))),
    )
}

/// The window / taskbar / dock icon (on Windows the exe also embeds
/// assets/icon.ico for Explorer and shortcuts).
fn window_icon() -> egui::IconData {
    let img = image::load_from_memory(include_bytes!("../assets/icon.png"))
        .expect("bundled icon decodes")
        .into_rgba8();
    egui::IconData {
        width: img.width(),
        height: img.height(),
        rgba: img.into_raw(),
    }
}
