mod app;
mod render;
mod theme;
mod worker;

use eframe::egui;

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Симулятор еволюції (CPU / SoA / Elman RNN)")
            .with_inner_size([1360.0, 820.0])
            .with_min_inner_size([960.0, 620.0]),
        ..Default::default()
    };

    eframe::run_native(
        "Симулятор еволюції",
        options,
        Box::new(|cc| {
            theme::configure_fonts_and_style(&cc.egui_ctx);
            Ok(Box::new(app::EvoApp::new()))
        }),
    )
}
